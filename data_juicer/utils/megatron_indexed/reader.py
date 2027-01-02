"""Independent reader and verifier for the text-only MMIDIDX v1 layout."""

import hashlib
import json
import mmap
import operator
import os
import random
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np

_HEADER = struct.Struct("<9sQBQQ")
_TOKEN_TYPES = {4: np.dtype("<i4"), 8: np.dtype("<u2")}
_INDEX_CHUNK = 65536


class MegatronFormatError(ValueError):
    """The prefix or its manifest fails verification."""


def _map(stream):
    return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


class MegatronIndexedReader:
    """Read verified sequence ranges. Returned arrays stay valid after close()."""

    def __init__(self, prefix):
        self.prefix = Path(prefix)
        self._resources = ExitStack()
        with ExitStack() as stack:
            with open(f"{prefix}.idx", "rb") as index:
                header = index.read(_HEADER.size)
                if len(header) != _HEADER.size:
                    raise MegatronFormatError("Truncated index header")
                magic, version, code, count, boundaries = _HEADER.unpack(header)
                if magic != b"MMIDIDX\x00\x00" or version != 1 or code not in _TOKEN_TYPES:
                    raise MegatronFormatError("Invalid magic, version or token dtype")
                if count < 1 or boundaries < 2:
                    raise MegatronFormatError("Invalid sequence or document count")
                if os.fstat(index.fileno()).st_size != _HEADER.size + 12 * count + 8 * boundaries:
                    raise MegatronFormatError("Invalid index size")
                self._index = stack.enter_context(_map(index))
            self.dtype = _TOKEN_TYPES[code]
            self.sequence_count = count
            self.document_count = boundaries - 1
            self._pointers = _HEADER.size + 4 * count
            self._documents = _HEADER.size + 12 * count
            with open(f"{prefix}.bin", "rb") as data:
                size = os.fstat(data.fileno()).st_size
                self._validate_index(size)
                self._data = stack.enter_context(_map(data))
            self.token_count = size // self.dtype.itemsize
            self._resources = stack.pop_all()

    def _validate_index(self, size):
        cursor = 0
        for start in range(0, len(self), _INDEX_CHUNK):
            stop = min(len(self), start + _INDEX_CHUNK)
            lengths = np.frombuffer(self._index[34 + 4 * start : 34 + 4 * stop], dtype="<i4")
            pointers = np.frombuffer(self._index[self._pointers + 8 * start : self._pointers + 8 * stop], dtype="<i8")
            if lengths.min() <= 0:
                raise MegatronFormatError("Non-positive sequence length")
            # A chunk sums to at most 2**16 * (2**31 - 1) * 4 bytes.
            # Check the Python integer total before adding the base to int64 offsets.
            ends = lengths.cumsum(dtype=np.int64) * self.dtype.itemsize
            end = cursor + int(ends[-1])
            if end > size or end > 2**63 - 1:
                raise MegatronFormatError("Sequence exceeds binary size or int64 range")
            if pointers[0] != cursor or not np.array_equal(pointers[1:], ends[:-1] + cursor):
                raise MegatronFormatError("Invalid sequence byte pointers")
            cursor = end
        if cursor != size:
            raise MegatronFormatError("Unexpected trailing binary data")
        if self._boundary(0) != 0 or self._boundary(self.document_count) != len(self):
            raise MegatronFormatError("Invalid document sentinels")
        self.one_seq_per_doc = True
        for start in range(0, self.document_count, _INDEX_CHUNK):
            # Overlap at a boundary to check ordering across chunks.
            begin = self._documents + start * 8
            docs = np.frombuffer(self._index[begin : begin + 8 * (_INDEX_CHUNK + 1)], dtype="<i8")
            if np.any(docs[1:] < docs[:-1]):
                raise MegatronFormatError("Decreasing document indices")
            if not np.array_equal(docs, np.arange(start, start + len(docs))):
                self.one_seq_per_doc = False

    def _boundary(self, index):
        return struct.unpack_from("<q", self._index, self._documents + index * 8)[0]

    def _length(self, index):
        return struct.unpack_from("<i", self._index, _HEADER.size + index * 4)[0]

    def _pointer(self, index):
        if index == len(self):
            return len(self._data)
        return struct.unpack_from("<q", self._index, self._pointers + index * 8)[0]

    def __len__(self):
        return self.sequence_count

    def get_sequence(self, seq_idx, offset=0, length=None):
        """Return a token slice within one sequence, without crossing its end."""
        seq_idx, offset = operator.index(seq_idx), operator.index(offset)
        if not 0 <= seq_idx < len(self):
            raise IndexError("Invalid sequence index")
        size = self._length(seq_idx)
        length = size - offset if length is None else operator.index(length)
        if offset < 0 or length < 0 or offset + length > size:
            raise IndexError("Invalid token slice")
        start = self._pointer(seq_idx) + offset * self.dtype.itemsize
        return np.frombuffer(self._data[start : start + length * self.dtype.itemsize], dtype=self.dtype)

    def get_document(self, doc_idx):
        """Return the concatenated tokens between adjacent document boundaries."""
        doc_idx = operator.index(doc_idx)
        if not 0 <= doc_idx < self.document_count:
            raise IndexError("Invalid document index")
        start = self._pointer(self._boundary(doc_idx))
        stop = self._pointer(self._boundary(doc_idx + 1))
        return np.frombuffer(self._data[start:stop], dtype=self.dtype)

    def close(self):
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _check_file(path, expected_digest, dtype=None, vocab_size=None):
    """Combine hashing and token validation in one bounded pass outside the mmap."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if expected_digest is not None:
                digest.update(chunk)
            if dtype is not None:
                tokens = np.frombuffer(chunk, dtype=dtype)
                if tokens.min() < 0 or (vocab_size is not None and tokens.max() >= vocab_size):
                    raise MegatronFormatError("Token outside allowed vocabulary")
    if expected_digest is not None and digest.hexdigest() != expected_digest:
        raise MegatronFormatError(f"SHA-256 mismatch for {path.suffix}")


def _check_slices(reader, sample_slices, seed):
    rng = random.Random(seed)
    with open(f"{reader.prefix}.bin", "rb", buffering=0) as data:

        def check(index, offset, length):
            data.seek(reader._pointer(index) + offset * reader.dtype.itemsize)
            if data.read(length * reader.dtype.itemsize) != reader.get_sequence(index, offset, length).tobytes():
                raise MegatronFormatError("Slice differs from binary data")

        check(0, 0, 1)
        check(len(reader) - 1, reader._length(len(reader) - 1) - 1, 1)
        for _ in range(sample_slices):
            index = rng.randrange(len(reader))
            size = reader._length(index)
            offset = rng.randrange(size)
            check(index, offset, rng.randint(1, min(size - offset, 128)))


def verify_megatron_indexed(
    prefix,
    *,
    manifest_path=None,
    sample_slices=1000,
    seed=41,
    check_digests=True,
    check_token_bounds=True,
    vocab_size=None,
    expected_one_seq_per_doc=False,
):
    """Validate a native prefix and optionally compare it to a generation manifest."""
    if type(sample_slices) is not int or sample_slices < 0:
        raise MegatronFormatError("sample_slices must be a non-negative integer")
    with MegatronIndexedReader(prefix) as reader:
        if expected_one_seq_per_doc and not reader.one_seq_per_doc:
            raise MegatronFormatError("Expected one sequence per document")
        summary = {
            "dtype": reader.dtype.name,
            "sequence_count": len(reader),
            "document_count": reader.document_count,
            "token_count": reader.token_count,
        }
        digests = {}
        if manifest_path is not None:
            try:
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise MegatronFormatError("Invalid manifest JSON") from exc
            if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in summary.items()):
                raise MegatronFormatError("Manifest metadata mismatch")
            if vocab_size is None:
                vocab_size = manifest.get("vocab_size")
            if check_digests:
                for ext in ("idx", "bin"):
                    try:
                        info = manifest["files"][ext]
                        if info["size_bytes"] != Path(f"{prefix}.{ext}").stat().st_size or not isinstance(
                            info["sha256"], str
                        ):
                            raise MegatronFormatError(f"Invalid {ext} file metadata")
                        digests[ext] = info["sha256"]
                    except (TypeError, KeyError) as exc:
                        raise MegatronFormatError(f"Missing {ext} file metadata") from exc
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size <= 0):
            raise MegatronFormatError("Invalid vocab_size")
        if digests:
            _check_file(Path(f"{prefix}.idx"), digests["idx"])
        if check_token_bounds or digests:
            _check_file(
                Path(f"{prefix}.bin"), digests.get("bin"), reader.dtype if check_token_bounds else None, vocab_size
            )
        _check_slices(reader, sample_slices, seed)
        return {**summary, "sample_slices": sample_slices, "digests_checked": bool(digests)}
