"""CPU comparison of local rollout audit and projected KeyValueGrouper.

Run from the repository root. Inputs are generated once per workload and seed.
Each measurement starts a new interpreter. Only grouping through IPC output and
reopening the dataset are timed. The parent compares all fields of both outputs.
"""

import argparse
import gc
import json
import mmap
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import pyarrow as pa
from datasets import Dataset

from data_juicer.core.data import NestedDataset
from data_juicer.ops.grouper.key_value_grouper import KeyValueGrouper
from data_juicer.utils.rollout_audit.answers import ExactAnswerVerifier
from data_juicer.utils.rollout_audit.groups import (
    GroupPartial,
    make_row_partial,
    merge_partial_into,
)
from data_juicer.utils.rollout_audit.pipeline import (
    RolloutAuditConfig,
    write_group_stream,
)
from demos.rollout_audit.rollout_audit_pipeline import RolloutAuditPipeline

SIZE = 16
CONFIG = RolloutAuditConfig(SIZE)
IDENTITY = CONFIG.columns[:4]
METHODS = ("grouper", "audit")
DEV_SEED = 41
HELD_OUT_SEED = 20270102


def make_input(path, count, workload, seed):
    """Interleave slots in 16 rounds. The skewed half repeatedly occupies slot zero."""
    rng = random.Random(seed)
    skew = workload == "skew"
    groups = count // (2 * SIZE if skew else SIZE)
    order = list(range(groups))
    rng.shuffle(order)
    schema = pa.schema([(c, pa.int32() if c == "attempt_index" else pa.string()) for c in (*CONFIG.columns, "trace")])
    with pa.ipc.new_stream(str(path), schema) as writer:
        for start in range(0, count, CONFIG.input_batch_size):
            n = min(count - start, CONFIG.input_batch_size)
            prompts, indices, answers = [], [], []
            for row in range(start, start + n):
                if skew and row % 2 == 0:
                    prompt, index, answer = "hot", 0, "1/2"
                else:
                    index, position = divmod(row // 2 if skew else row, groups)
                    group = order[position]
                    prompt = f"prompt-{group:06d}"
                    answer = rng.choice([".5", "2/4", "0", "1"])
                    if skew and group % 10 == 0 and index == 0:
                        answer = "invalid"
                prompts.append(prompt)
                indices.append(index)
                answers.append(answer)
            columns = [
                ["task"] * n,
                prompts,
                ["revision"] * n,
                ["batch"] * n,
                indices,
                ["1/2"] * n,
                answers,
                ["x" * 1024] * n,
            ]
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array(values, type=field.type) for values, field in zip(columns, schema)], schema=schema
                )
            )
    return groups + int(skew)


class ProjectedRows:
    """Give the existing row grouper batched Arrow conversion and no trace column."""

    def __init__(self, dataset):
        self.table = dataset.data.table.select(CONFIG.columns)

    def __len__(self):
        return self.table.num_rows

    def __iter__(self):
        for batch in self.table.to_batches(max_chunksize=CONFIG.input_batch_size):
            yield from batch.to_pylist()


def grouped_partials(dataset):
    grouper = KeyValueGrouper(group_by_keys=list(IDENTITY))
    groups = grouper.process(ProjectedRows(dataset))
    verifier = ExactAnswerVerifier(CONFIG.verifier_config())

    def key(group):
        return tuple(group[name][0] for name in IDENTITY)

    groups.sort(key=key)
    for group in groups:
        partial = GroupPartial()
        for row in zip(*(group[name] for name in CONFIG.columns[4:])):
            merge_partial_into(partial, make_row_partial(*row, SIZE, verifier))
        yield key(group), partial


def trial(method, directory):
    path = str(directory / f"{method}.arrow")
    gc.collect()
    idle = psutil.Process().memory_info().rss
    # On macOS Arrow's file reader can fault in the entire trace before projection.
    # Map the same physical IPC bytes lazily and avoid hashing all columns in HF.
    fixture = directory / "input.arrow"
    with fixture.open("rb") as source:
        mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
    table = pa.ipc.open_stream(pa.py_buffer(mapping)).read_all()
    dataset = NestedDataset(Dataset(table, fingerprint=f"fixture-{fixture.stat().st_mtime_ns}"))
    start = time.perf_counter()
    if method == "audit":
        result = RolloutAuditPipeline(group_size=SIZE, output_arrow_path=path, spill_dir=str(directory)).run(dataset)
    else:
        write_group_stream(grouped_partials(dataset), path, CONFIG)
        result = NestedDataset(Dataset.from_file(path))
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    print(
        json.dumps(
            dict(
                method=method,
                seconds=seconds,
                attempts_sec=len(dataset) / seconds,
                idle_bytes=idle,
                peak_bytes=peak,
                delta_bytes=peak - idle,
                output_bytes=Path(path).stat().st_size,
                groups=len(result),
            )
        )
    )


def compare(directory, expected):
    tables = [pa.ipc.open_stream(str(directory / f"{method}.arrow")).read_all() for method in METHODS]
    if any(len(table) != expected for table in tables) or not tables[0].equals(tables[1], check_metadata=True):
        raise AssertionError("group count, schema or row values differ")


def benchmark(directory, count, workload, warmups, runs):
    measurements = {m: [] for m in METHODS}
    previous_seed = None
    for index in range(-warmups, runs):
        seed = DEV_SEED if index < 0 else HELD_OUT_SEED
        if seed != previous_seed:
            expected = make_input(directory / "input.arrow", count, workload, seed)
            previous_seed = seed
        for method in METHODS if index % 2 == 0 else reversed(METHODS):
            command = [sys.executable, str(Path(__file__).resolve()), "--child", method, "--directory", str(directory)]
            record = json.loads(subprocess.check_output(command, text=True).splitlines()[-1])
            print(json.dumps(dict(attempts=count, workload=workload, seed=seed, trial=index, **record)), flush=True)
            if index >= 0:
                measurements[method].append(record)
        compare(directory, expected)

    medians = {
        method: {
            field: statistics.median(r[field] for r in records)
            for field in ("seconds", "attempts_sec", "delta_bytes", "output_bytes")
        }
        for method, records in measurements.items()
    }
    baseline, audit = (medians[m] for m in METHODS)
    print(
        json.dumps(
            dict(
                summary=workload,
                attempts=count,
                groups=expected,
                mismatches=0,
                medians=medians,
                throughput_ratio=audit["attempts_sec"] / baseline["attempts_sec"],
                rss_reduction=1 - audit["delta_bytes"] / baseline["delta_bytes"],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, nargs="+", default=[100_000, 1_000_000])
    parser.add_argument("--workloads", nargs="+", choices=["skew", "balanced"], default=["skew", "balanced"])
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--child", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        trial(args.child, args.directory)
        return
    if args.runs < 1 or args.warmups < 0 or any(n <= 0 or n % (2 * SIZE) for n in args.attempts):
        parser.error("require positive runs, nonnegative warmups and positive multiples of 32 attempts")
    with tempfile.TemporaryDirectory(prefix="rollout-benchmark-") as directory:
        for count in args.attempts:
            for workload in args.workloads:
                benchmark(Path(directory), count, workload, args.warmups, args.runs)


if __name__ == "__main__":
    main()
