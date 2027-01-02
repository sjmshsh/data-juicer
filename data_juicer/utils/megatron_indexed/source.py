"""Ordered local documents, validated before narrowing to a Megatron token dtype."""

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PACKED_FIELDS = frozenset(
    {"attention_mask", "loss_mask", "position_ids", "cu_seqlens", "packed_lengths", "segment_ids", "doc_boundaries"}
)
DEFAULT_MAX_LENGTH = 1_048_576
DEFAULT_BATCH_SIZE = 256
DTYPES = {"uint16": np.dtype("<u2"), "int32": np.dtype("<i4")}


class MegatronInputValidationError(ValueError):
    """An input document or export option violates the single-sequence contract."""


class MegatronDependencyError(ImportError):
    """A dependency required for the selected input mode is unavailable."""


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_tokenizer(path):
    if path is None or not Path(path).is_file():
        raise MegatronInputValidationError("text mode requires a local tokenizer.json file")
    try:
        import tokenizers
    except ImportError as exc:
        raise MegatronDependencyError("Install tokenizers to export text") from exc

    path = Path(path)
    digest = _sha256(path)
    try:
        tokenizer = tokenizers.Tokenizer.from_file(str(path))
        if hasattr(tokenizer, "no_truncation"):
            tokenizer.no_truncation()
            tokenizer.no_padding()
        else:
            # tokenizers 1.x splits the editable configuration from the encoder.
            tokenizer.truncation = None
            tokenizer.padding = None
            tokenizer = tokenizer.compile()
    except Exception as exc:
        raise MegatronInputValidationError("Cannot load tokenizer.json") from exc
    if digest != _sha256(path):
        raise MegatronInputValidationError("Tokenizer changed while loading")
    return tokenizer, {
        "sha256": digest,
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizers_version": tokenizers.__version__,
    }


def _check_columns(names, column):
    packed = PACKED_FIELDS.intersection(names)
    if packed:
        raise MegatronInputValidationError(f"Unsupported packed metadata: {sorted(packed)}")
    if column not in names:
        raise MegatronInputValidationError(f"Missing column: {column}")


def _json_batches(path, column, batch_size):
    batch = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise MegatronInputValidationError(f"Invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise MegatronInputValidationError(f"Expected an object on line {line_number}")
            _check_columns(row.keys(), column)
            batch.append(row[column])
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _parquet_batches(path, column, batch_size):
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        _check_columns(names, column)
        if names.count(column) != 1:
            raise MegatronInputValidationError(f"Ambiguous column: {column}")
        for batch in parquet.iter_batches(columns=[column], batch_size=batch_size):
            yield batch.column(0)


def _arrow_ids(rows):
    # Check the original logical type and validity bitmaps before any casts.
    if not isinstance(rows, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)) or not pa.types.is_integer(
        rows.type.value_type
    ):
        raise MegatronInputValidationError("Expected lists of integer token IDs")
    if rows.null_count:
        raise MegatronInputValidationError("Null document")
    values = rows.flatten()
    if values.null_count:
        raise MegatronInputValidationError("Null token ID")
    return values.to_numpy(), rows.value_lengths().to_numpy()


class OrderedSource:
    """Stream (flat tokens, sequence lengths) batches in caller-specified order."""

    def __init__(
        self,
        paths,
        *,
        mode="input_ids",
        column=None,
        tokenizer_path=None,
        dtype="int32",
        vocab_size=None,
        eod_policy="none",
        eod_token_id=None,
        eod_token=None,
        max_sequence_length=DEFAULT_MAX_LENGTH,
        batch_size=DEFAULT_BATCH_SIZE,
    ):
        if not isinstance(paths, (list, tuple)) or not paths:
            raise MegatronInputValidationError("Provide an ordered list of local input files")
        if mode not in ("input_ids", "text"):
            raise MegatronInputValidationError("Invalid mode")
        if type(batch_size) is not int or batch_size <= 0:
            raise MegatronInputValidationError("batch_size must be a positive integer")
        if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= 2**31 - 1:
            raise MegatronInputValidationError("max_sequence_length must be in [1, 2147483647]")
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size <= 0):
            raise MegatronInputValidationError("vocab_size must be a positive integer")

        self.paths = [Path(path) for path in paths]
        self.column = mode if column is None else column
        self.batch_size = batch_size
        self.max_sequence_length = max_sequence_length
        self.tokenizer = tokenizer_info = None
        if mode == "text":
            self.tokenizer, tokenizer_info = _load_tokenizer(tokenizer_path)
            if vocab_size is not None and vocab_size != tokenizer_info["vocab_size"]:
                raise MegatronInputValidationError("vocab_size disagrees with the tokenizer")
            vocab_size = tokenizer_info["vocab_size"]
        elif tokenizer_path is not None:
            raise MegatronInputValidationError("tokenizer_path is only valid in text mode")

        if dtype == "auto":
            if vocab_size is None:
                raise MegatronInputValidationError("dtype=auto requires a known vocab_size")
            dtype = "uint16" if vocab_size < 65500 else "int32"
        if dtype not in DTYPES:
            raise MegatronInputValidationError("Invalid token dtype")
        self.dtype = DTYPES[dtype]
        self.limit = int(np.iinfo(self.dtype).max)
        if vocab_size is not None:
            self.limit = min(self.limit, vocab_size - 1)

        if eod_policy not in ("none", "append", "require_present"):
            raise MegatronInputValidationError("Invalid EOD policy")
        if eod_token is not None:
            if self.tokenizer is None or eod_token_id is not None or not isinstance(eod_token, str):
                raise MegatronInputValidationError("Use eod_token only in text mode without eod_token_id")
            eod_token_id = self.tokenizer.token_to_id(eod_token)
            if eod_token_id is None:
                raise MegatronInputValidationError("Unknown EOD token")
        if eod_policy != "none" or eod_token_id is not None:
            if type(eod_token_id) is not int or not 0 <= eod_token_id <= self.limit:
                raise MegatronInputValidationError("Missing or out-of-range EOD token ID")
        self.eod_policy = eod_policy
        self.eod_token_id = eod_token_id
        self.metadata = {
            "mode": mode,
            "column": self.column,
            "dtype": dtype,
            "vocab_size": vocab_size,
            "tokenizer": tokenizer_info,
            "eod_policy": eod_policy,
            "eod_token_id": eod_token_id,
            "max_sequence_length": max_sequence_length,
            "inputs": [],
        }

    def _tokens(self, rows):
        if self.tokenizer is None and isinstance(rows, pa.Array):
            return _arrow_ids(rows)
        if self.tokenizer is not None:
            if isinstance(rows, pa.Array):
                rows = rows.to_pylist()
            if not all(isinstance(row, str) and row for row in rows):
                raise MegatronInputValidationError("Expected non-empty UTF-8 text")
            try:
                encoded = self.tokenizer.encode_batch(rows, add_special_tokens=False)
            except Exception as exc:
                raise MegatronInputValidationError("Cannot tokenize text batch") from exc
            rows = [item.ids for item in encoded]
        else:
            # NumPy would otherwise silently coerce a bool mixed with ints.
            for row in rows:
                if not isinstance(row, list) or any(type(token) is not int for token in row):
                    raise MegatronInputValidationError("Expected a flat list of integer token IDs")
        lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
        try:
            tokens = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(lengths.sum()))
        except OverflowError as exc:
            raise MegatronInputValidationError("Token ID exceeds int64") from exc
        return tokens, lengths

    def _validate(self, rows):
        tokens, lengths = self._tokens(rows)
        append = self.eod_policy == "append"
        if lengths.min() <= 0 or lengths.max() > self.max_sequence_length - int(append):
            raise MegatronInputValidationError("Empty sequence or max_sequence_length exceeded after EOD policy")
        if tokens.min() < 0 or tokens.max() > self.limit:
            raise MegatronInputValidationError(f"Token IDs must be in [0, {self.limit}]")
        if append:
            lengths = lengths + 1
            ends = lengths.cumsum(dtype=np.int64) - 1
            data = np.empty(len(tokens) + len(rows), dtype=self.dtype)
            mask = np.ones(len(data), dtype=bool)
            mask[ends] = False
            data[mask] = tokens
            data[ends] = self.eod_token_id
            tokens = data
        elif self.eod_policy == "require_present":
            ends = lengths.cumsum(dtype=np.int64) - 1
            if np.any(tokens[ends] != self.eod_token_id):
                raise MegatronInputValidationError("Missing terminal EOD")
        return tokens.astype(self.dtype, copy=False), lengths.astype("<i4", copy=False)

    def __iter__(self):
        self.metadata["inputs"].clear()
        for ordinal, path in enumerate(self.paths):
            suffix = path.suffix.lower()
            if suffix not in (".jsonl", ".parquet") or not path.is_file():
                raise MegatronInputValidationError(f"Expected local .jsonl or .parquet file at ordinal {ordinal}")
            read = _json_batches if suffix == ".jsonl" else _parquet_batches
            before = path.stat()
            digest = _sha256(path)
            count = 0
            try:
                for rows in read(path, self.column, self.batch_size):
                    yield self._validate(rows)
                    count += len(rows)
            except (pa.ArrowException, UnicodeError, MegatronInputValidationError) as exc:
                raise MegatronInputValidationError(f"Input {ordinal}, batch starting at row {count}: {exc}") from exc
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise MegatronInputValidationError(f"Input {ordinal} changed during export")
            self.metadata["inputs"].append(
                {
                    "ordinal": ordinal,
                    "path": path.name,
                    "format": suffix[1:],
                    "size_bytes": before.st_size,
                    "sha256": digest,
                    "document_count": count,
                }
            )
