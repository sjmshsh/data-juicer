"""Isolated CPU benchmark against a streaming core_v0.12.0 builder equivalent."""

import argparse
import filecmp
import hashlib
import json
import math
import os
import platform
import resource
import struct
import subprocess
import sys
import tempfile
import time
from itertools import accumulate
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers

from data_juicer.utils.megatron_indexed import (
    export_megatron_indexed,
    resolve_published_prefix,
    verify_megatron_indexed,
)
from data_juicer.utils.megatron_indexed.source import OrderedSource

ROW_LENGTH = 128
VOCAB_SIZE = 256


def _fixtures(root, size, seed):
    words = [f"w{i}" for i in range(VOCAB_SIZE)]
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({word: i for i, word in enumerate(words)}))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(root / "tokenizer.json"))
    rng = np.random.default_rng(seed)
    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("text", pa.string())])
    with pq.ParquetWriter(root / "input.parquet", schema) as writer:
        while size:
            count = min(size, 2048 * ROW_LENGTH)
            ids = rng.integers(0, VOCAB_SIZE, count, dtype=np.int32)
            offsets = [*range(0, count, ROW_LENGTH), count]
            lists = pa.ListArray.from_arrays(offsets, ids)
            text = [" ".join(map(words.__getitem__, ids[i : i + ROW_LENGTH].tolist())) for i in offsets[:-1]]
            writer.write_table(pa.Table.from_arrays([lists, pa.array(text)], schema=schema))
            size -= count


def _reference(paths, output, options):
    """Match IndexedDatasetBuilder.add_document and _IndexWriter.write for text.

    Share source processing and verification. Stream tokens per document, retaining
    lengths and document boundaries until finalization as in core_v0.12.0.
    """
    source = OrderedSource(paths, **options)
    prefix = output / "data"
    lengths = []
    boundaries = [0]
    digest = hashlib.sha256()
    with prefix.with_suffix(".bin").open("wb") as stream:
        for tokens, sizes in source:
            start = 0
            for length in sizes.tolist():
                payload = np.array(tokens[start : start + length], dtype=source.dtype).tobytes()
                stream.write(payload)
                digest.update(payload)
                lengths.append(length)
                boundaries.append(len(lengths))
                start += length
        stream.flush()
        os.fsync(stream.fileno())
        data_size = stream.tell()
    pointers = list(accumulate((n * source.dtype.itemsize for n in lengths), initial=0))
    code = 8 if source.dtype.name == "uint16" else 4
    index_digest = hashlib.sha256()
    with prefix.with_suffix(".idx").open("wb") as stream:
        for part in (
            b"MMIDIDX\0\0",
            struct.pack("<Q", 1),
            struct.pack("<B", code),
            struct.pack("<QQ", len(lengths), len(boundaries)),
            np.array(lengths, dtype="<i4").tobytes(),
            np.array(pointers[:-1], dtype="<i8").tobytes(),
            np.array(boundaries, dtype="<i8").tobytes(),
        ):
            stream.write(part)
            index_digest.update(part)
        stream.flush()
        os.fsync(stream.fileno())
        index_size = stream.tell()
    manifest = {
        **source.metadata,
        "token_count": sum(lengths),
        "document_count": len(boundaries) - 1,
        "sequence_count": len(lengths),
        "files": {
            "bin": {"size_bytes": data_size, "sha256": digest.hexdigest()},
            "idx": {"size_bytes": index_size, "sha256": index_digest.hexdigest()},
        },
    }
    snapshot = output / "generation_manifest.json"
    snapshot.write_text(json.dumps(manifest), encoding="utf-8")
    verify_megatron_indexed(prefix, manifest_path=snapshot, expected_one_seq_per_doc=True)
    return manifest


def _measure(root, mode, writer):
    paths = [root / "input.parquet"]
    options = {"mode": mode, "dtype": "auto", "vocab_size": VOCAB_SIZE}
    if mode == "text":
        options["tokenizer_path"] = root / "tokenizer.json"
    output = root / writer
    output.mkdir()
    start = time.perf_counter()
    if writer == "reference":
        manifest = _reference(paths, output, options)
    else:
        manifest = export_megatron_indexed(paths, output, **options)
    seconds = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "wall_s": seconds,
        "tokens_s": manifest["token_count"] / seconds,
        "tokens": manifest["token_count"],
        "peak_rss_mib": rss / (1024**2 if sys.platform == "darwin" else 1024),
        "output_bytes": sum(entry["size_bytes"] for entry in manifest["files"].values()),
    }


def _summary(runs):
    times = sorted(run["wall_s"] for run in runs)
    return {
        "median_s": median(times),
        "p95_s": times[math.ceil(0.95 * len(times)) - 1],
        "median_tokens_s": median(run["tokens_s"] for run in runs),
        "peak_rss_mib": max(run["peak_rss_mib"] for run in runs),
        "output_bytes": runs[0]["output_bytes"],
        "runs": runs,
    }


def _compare(root, mode, size, args):
    measurements = {"export": [], "reference": []}
    warmups = []
    for i in range(args.warmup + args.runs):
        pair = {}
        with tempfile.TemporaryDirectory(dir=root) as directory:
            work = Path(directory)
            for name in ("input.parquet", "tokenizer.json"):
                (work / name).symlink_to(root / name)
            # Alternate order to avoid systematically favoring the second reader.
            for writer in list(measurements) if i % 2 else reversed(measurements):
                cmd = [sys.executable, __file__, "--worker", str(work), mode, writer]
                pair[writer] = json.loads(subprocess.check_output(cmd, text=True))
                if pair[writer]["tokens"] != size:
                    raise RuntimeError("Unexpected token count")
            prefix = resolve_published_prefix(work / "export")
            for ext in (".bin", ".idx"):
                if not filecmp.cmp(prefix.with_suffix(ext), work / "reference" / f"data{ext}", shallow=False):
                    raise RuntimeError(f"{mode} {size}: {ext} byte mismatch")
            if i < args.warmup:
                warmups.append(pair)
            else:
                for writer in measurements:
                    measurements[writer].append(pair[writer])
    result = {writer: _summary(runs) for writer, runs in measurements.items()}
    ratio = result["export"]["median_tokens_s"] / result["reference"]["median_tokens_s"]
    return {
        "mode": mode,
        "tokens": size,
        "byte_identical": True,
        "throughput_ratio": ratio,
        "throughput_pass": ratio >= 0.8,
        "warmups": warmups,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1_000_000, 10_000_000])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        root, mode, writer = args.worker
        print(json.dumps(_measure(Path(root), mode, writer)))
        return 0
    if args.warmup < 0 or args.runs < 1 or min(args.sizes) < 1:
        parser.error("Use positive sizes and runs and non-negative warmup")
    results = []
    modes = ("input_ids", "text")
    for size in sorted(args.sizes):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _fixtures(root, size, args.seed)
            for mode in modes:
                row = _compare(root, mode, size, args)
                results.append(row)
                print(f"{mode} {size}: byte-identical, {row['throughput_ratio']:.3f}x reference", flush=True)
    growth = {}
    for mode in modes:
        rss = [row["export"]["peak_rss_mib"] for row in results if row["mode"] == mode]
        growth[mode] = rss[-1] - rss[0]
    passed = max(growth.values()) <= 128 and all(row["throughput_pass"] for row in results)
    report = {
        "environment": {
            "system": platform.system(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "seed": args.seed,
        "warmup": args.warmup,
        "runs": args.runs,
        "results": results,
        "rss_growth_mib": growth,
        "passed": passed,
    }
    encoded = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    print(f"Peak RSS growth (MiB): {growth}, passed: {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
