"""Stream one sequence per document and atomically publish a verified generation."""

import hashlib
import json
import os
import shutil
import struct
import tempfile
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import numpy as np

from .reader import verify_megatron_indexed
from .source import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_LENGTH,
    MegatronInputValidationError,
    OrderedSource,
)

_BUFFER_SIZE = 64 * 1024


def _sync(stream):
    stream.flush()
    os.fsync(stream.fileno())


def _write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        _sync(stream)


def _check_name(name):
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
        raise MegatronInputValidationError("Expected a single filename component")
    return name


def load_manifest(output_dir):
    """Read one snapshot of the published generation."""
    return json.loads((Path(output_dir) / "manifest.json").read_text(encoding="utf-8"))


def resolve_published_prefix(output_dir):
    """Resolve the current generation once, without a .bin or .idx extension."""
    manifest = load_manifest(output_dir)
    return Path(output_dir) / "generations" / _check_name(manifest["generation_id"]) / _check_name(manifest["prefix"])


class MegatronIndexedWriter:
    """Write an OrderedSource to a private prefix using bounded binary spools."""

    def __init__(self, prefix):
        self.prefix = Path(prefix)

    def write(self, source):
        count = cursor = 0
        data_hash = hashlib.sha256()
        index_hash = hashlib.sha256()
        with ExitStack() as stack:
            data = stack.enter_context(open(f"{self.prefix}.bin", "xb", buffering=_BUFFER_SIZE))
            spools = []
            for name in ("lengths", "pointers", "doc_indices"):
                path = self.prefix.parent / f"{name}.spool"
                stream = path.open("x+b", buffering=_BUFFER_SIZE)
                # Register only files we created. ExitStack closes each stream before unlinking it.
                stack.callback(path.unlink, missing_ok=True)
                spools.append(stack.enter_context(stream))
            lengths, pointers, documents = spools
            documents.write(bytes(8))
            for tokens, sizes in source:
                if cursor + tokens.nbytes > 2**63 - 1:
                    raise MegatronInputValidationError("Binary offsets exceed int64")
                data.write(tokens)
                data_hash.update(tokens)
                lengths.write(sizes)
                offsets = np.empty(len(sizes), dtype="<i8")
                offsets[0] = cursor
                offsets[1:] = sizes[:-1].cumsum(dtype=np.int64) * tokens.itemsize + cursor
                pointers.write(offsets)
                documents.write(np.arange(count + 1, count + len(sizes) + 1, dtype="<i8"))
                count += len(sizes)
                cursor += tokens.nbytes
            if not count:
                raise MegatronInputValidationError("Cannot export an empty corpus")
            _sync(data)

            code = {"uint16": 8, "int32": 4}[source.dtype.name]
            header = struct.pack("<9sQBQQ", b"MMIDIDX\x00\x00", 1, code, count, count + 1)
            with open(f"{self.prefix}.idx", "xb") as index:
                index.write(header)
                index_hash.update(header)
                for stream in spools:
                    stream.seek(0)
                    for chunk in iter(lambda: stream.read(_BUFFER_SIZE), b""):
                        index.write(chunk)
                        index_hash.update(chunk)
                index_size = index.tell()
                _sync(index)
        return {
            "sequence_count": count,
            "document_count": count,
            "token_count": cursor // source.dtype.itemsize,
            "files": {
                "bin": {"size_bytes": cursor, "sha256": data_hash.hexdigest()},
                "idx": {"size_bytes": index_size, "sha256": index_hash.hexdigest()},
            },
        }


def export_megatron_indexed(
    input_paths,
    output_dir,
    *,
    prefix="data",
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
    """Publish a local IndexedDataset and return its generation manifest."""
    _check_name(prefix)
    if "://" in str(output_dir):
        raise MegatronInputValidationError("output_dir must be local")
    source = OrderedSource(
        input_paths,
        mode=mode,
        column=column,
        tokenizer_path=tokenizer_path,
        dtype=dtype,
        vocab_size=vocab_size,
        eod_policy=eod_policy,
        eod_token_id=eod_token_id,
        eod_token=eod_token,
        max_sequence_length=max_sequence_length,
        batch_size=batch_size,
    )
    output = Path(output_dir)
    generation = uuid4().hex
    destination = output / "generations" / generation
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=f".staging-{generation}-") as directory:
        stage = Path(directory)
        stats = MegatronIndexedWriter(stage / prefix).write(source)
        manifest = {
            "format": "MMIDIDX",
            "version": 1,
            "generation_id": generation,
            "prefix": prefix,
            **source.metadata,
            **stats,
        }
        snapshot = stage / "generation_manifest.json"
        _write_json(snapshot, manifest)
        verify_megatron_indexed(stage / prefix, manifest_path=snapshot, expected_one_seq_per_doc=True)
        stage.rename(destination)

    # Only this final replacement changes the snapshot observed by readers.
    temporary = output / f"manifest.json.tmp.{uuid4().hex}"
    try:
        _write_json(temporary, manifest)
        os.replace(temporary, output / "manifest.json")
    except Exception:
        temporary.unlink(missing_ok=True)
        shutil.rmtree(destination)
        raise
    return manifest
