"""Local rollout audit using projected Arrow batches and a bounded external merge."""

import heapq
import struct
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from sys import getsizeof
from typing import Optional, Sequence

import pyarrow as pa
from datasets import Dataset

from data_juicer.core.data import NestedDataset

from .answers import (
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_SIGNIFICANT_DIGITS,
    AnswerVerifierConfig,
    ExactAnswerVerifier,
)
from .groups import (
    GroupKey,
    GroupPartial,
    finalize_group,
    make_row_partial,
    mask_byte_width,
    merge_partial_into,
)


class RolloutSchemaError(ValueError):
    """The audit policy or input cannot define unambiguous groups."""


@dataclass(frozen=True)
class RolloutAuditConfig:
    group_size: int
    answer_mode: str = "rational"
    choices: Optional[Sequence[str]] = None
    choice_case_sensitive: bool = True
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    max_significant_digits: int = DEFAULT_MAX_SIGNIFICANT_DIGITS
    mask_encoding: str = "hex"
    task_id_key: str = "task_id"
    prompt_id_key: str = "prompt_id"
    policy_revision_key: str = "policy_revision"
    rollout_batch_key: str = "rollout_batch"
    attempt_index_key: str = "attempt_index"
    gold_key: str = "gold"
    final_answer_key: str = "final_answer"
    input_batch_size: int = 8192
    output_batch_size: int = 4096
    spill_max_bytes: int = 32 * 1024 * 1024
    max_merge_fan_in: int = 32
    spill_dir: Optional[str] = None
    output_arrow_path: Optional[str] = None

    @property
    def columns(self):
        return (
            self.task_id_key,
            self.prompt_id_key,
            self.policy_revision_key,
            self.rollout_batch_key,
            self.attempt_index_key,
            self.gold_key,
            self.final_answer_key,
        )

    def verifier_config(self):
        return AnswerVerifierConfig(
            self.answer_mode,
            () if self.choices is None else self.choices,
            self.choice_case_sensitive,
            self.max_input_length,
            self.max_significant_digits,
        )

    def __post_init__(self):
        try:
            mask_byte_width(self.group_size)
            verifier = self.verifier_config()
        except ValueError as exc:
            raise RolloutSchemaError(str(exc)) from exc
        if self.choices is not None:
            object.__setattr__(self, "choices", verifier.choices)
        if self.mask_encoding not in ("hex", "bytes"):
            raise RolloutSchemaError("mask_encoding must be hex or bytes")
        if any(type(k) is not str or not k.strip() for k in self.columns) or len(set(self.columns)) != 7:
            raise RolloutSchemaError("expected seven distinct, nonempty column names")
        for name in ("input_batch_size", "output_batch_size", "spill_max_bytes", "max_merge_fan_in"):
            value = getattr(self, name)
            minimum = 2 if name == "max_merge_fan_in" else 1
            if type(value) is not int or value < minimum:
                raise RolloutSchemaError(f"{name} must be an integer >= {minimum}")
        for path in (self.spill_dir, self.output_arrow_path):
            if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
                raise RolloutSchemaError("expected a nonempty local path")


def build_output_schema(group_size: int, mask_encoding: str = "hex") -> pa.Schema:
    width = mask_byte_width(group_size)
    if mask_encoding not in ("hex", "bytes"):
        raise RolloutSchemaError("mask_encoding must be hex or bytes")
    mask_type = pa.string() if mask_encoding == "hex" else pa.binary(width)
    return pa.schema(
        [
            pa.field("task_id", pa.string(), nullable=False),
            pa.field("prompt_id", pa.string(), nullable=False),
            pa.field("policy_revision", pa.string(), nullable=False),
            pa.field("rollout_batch", pa.string(), nullable=False),
            pa.field("group_size", pa.int32(), nullable=False),
            pa.field("attempt_count", pa.int64(), nullable=False),
            pa.field("seen_count", pa.int32(), nullable=False),
            pa.field("correct_count", pa.int32(), nullable=False),
            pa.field("invalid_count", pa.int32(), nullable=False),
            pa.field("seen_mask", mask_type, nullable=False),
            pa.field("correct_mask", mask_type, nullable=False),
            pa.field("invalid_mask", mask_type, nullable=False),
            pa.field("reason_flags", pa.uint32(), nullable=False),
            pa.field("reason_codes", pa.list_(pa.string()), nullable=False),
            pa.field("canonical_gold", pa.string()),
            pa.field("status", pa.string(), nullable=False),
            pa.field("reward_variance_num", pa.int64()),
            pa.field("reward_variance_den", pa.int64()),
            pa.field("policy_version", pa.string(), nullable=False),
            pa.field("schema_version", pa.string(), nullable=False),
        ]
    )


def _batches(dataset, config):
    if not isinstance(dataset, Dataset):
        raise RolloutSchemaError("rollout audit requires a local Hugging Face Dataset")
    table = dataset.data.table
    for i, name in enumerate(config.columns):
        if table.schema.get_field_index(name) < 0:
            raise RolloutSchemaError(f"missing or ambiguous column {name}")
        dtype = table.schema.field(name).type
        if i < 4:
            valid = pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
        elif i == 4:
            valid = pa.types.is_integer(dtype) or pa.types.is_null(dtype)
        else:
            # Scalar non-strings fail the typed verifier for each affected row.
            valid = not pa.types.is_nested(dtype)
        if not valid:
            raise RolloutSchemaError(f"incompatible type for {name}: {dtype}")
    table = table.select(config.columns)
    size = config.input_batch_size
    if dataset._indices is None:
        yield from table.to_batches(max_chunksize=size)
    else:
        # A filtered or shuffled HF view can reference rows in any order, including repeats.
        for indices in dataset._indices.table.to_batches(max_chunksize=size):
            yield from table.take(indices.column(0)).to_batches(max_chunksize=size)


def _merge(streams):
    key, partial = None, None
    for next_key, item in heapq.merge(*streams, key=lambda pair: pair[0]):
        if next_key == key:
            merge_partial_into(partial, item)
        else:
            if partial is not None:
                yield key, partial
            key, partial = next_key, item
    if partial is not None:
        yield key, partial


class _Runs:
    """Private run files. Numbered passes bound even the number of paths held in memory."""

    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.fan_in = config.max_merge_fan_in
        self.width = mask_byte_width(config.group_size)
        # Signed count, flags, three masks and six byte lengths (four key fields and two golds).
        self.header = struct.Struct("<qI" + f"{self.width}s" * 3 + "6I")
        self.count = 0

    def path(self, level, index):
        return self.directory / f"{level}-{index}"

    def write(self, path, items):
        with path.open("wb") as file:
            for key, p in items:
                masks = (p.seen_mask, p.correct_mask, p.invalid_mask)
                fields = [s.encode() for s in (*key, p.min_canonical_gold or "", p.max_canonical_gold or "")]
                file.write(
                    self.header.pack(
                        p.attempt_count,
                        p.reason_flags,
                        *(m.to_bytes(self.width, "little") for m in masks),
                        *map(len, fields),
                    )
                )
                file.write(b"".join(fields))

    def read(self, file):
        while header := file.read(self.header.size):
            count, flags, seen, correct, invalid, *sizes = self.header.unpack(header)
            fields = []
            for size in sizes:
                raw = file.read(size)
                if len(raw) != size:
                    raise IOError("truncated rollout audit spill")
                fields.append(raw.decode())
            yield tuple(fields[:4]), GroupPartial(
                int.from_bytes(seen, "little"),
                int.from_bytes(correct, "little"),
                int.from_bytes(invalid, "little"),
                count,
                flags,
                fields[4] or None,
                fields[5] or None,
            )

    def spill(self, groups):
        self.write(self.path(0, self.count), ((k, groups[k]) for k in sorted(groups)))
        self.count += 1
        groups.clear()

    def finish(self, groups):
        level, count = 0, self.count
        while count + bool(groups) > self.fan_in:
            for out, start in enumerate(range(0, count, self.fan_in)):
                paths = [self.path(level, i) for i in range(start, min(start + self.fan_in, count))]
                with ExitStack() as stack:
                    streams = [self.read(stack.enter_context(path.open("rb"))) for path in paths]
                    self.write(self.path(level + 1, out), _merge(streams))
                for path in paths:
                    path.unlink()
            level += 1
            count = (count + self.fan_in - 1) // self.fan_in
        with ExitStack() as stack:
            streams = [self.read(stack.enter_context(self.path(level, i).open("rb"))) for i in range(count)]
            if groups:
                streams.append((k, groups[k]) for k in sorted(groups))
            yield from _merge(streams)


def _gold_bytes(partial):
    low, high = partial.min_canonical_gold, partial.max_canonical_gold
    return getsizeof(low) + (0 if high is low else getsizeof(high))


def write_group_stream(items, path, cfg: RolloutAuditConfig):
    """Finalize a sorted iterable of (key, partial) pairs into batched Arrow IPC."""
    schema = build_output_schema(cfg.group_size, cfg.mask_encoding)
    with pa.ipc.new_stream(path, schema) as writer:
        rows = []
        wrote_batch = False
        for key, partial in items:
            rows.append(finalize_group(key, partial, cfg.group_size, mask_encoding=cfg.mask_encoding))
            if len(rows) == cfg.output_batch_size:
                writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=schema))
                rows.clear()
                wrote_batch = True
        # datasets needs at least one batch even for a typed empty dataset.
        if rows or not wrote_batch:
            writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=schema))


class RolloutAuditEngine:
    def __init__(self, config: RolloutAuditConfig):
        self.config = config
        self.verifier = ExactAnswerVerifier(config.verifier_config())

    def _reduce(self, dataset, runs):
        cfg = self.config
        groups: dict[GroupKey, GroupPartial] = {}
        # Reserve the widest masks and count. Measure the variable-length strings separately.
        integers = 3 * getsizeof((1 << cfg.group_size) - 1) + getsizeof(2**63 - 1) + getsizeof(0)
        used = 0
        previous = None
        for batch in _batches(dataset, cfg):
            for task, prompt, revision, rollout, index, gold, answer in zip(*(c.to_pylist() for c in batch.columns)):
                key = (task, prompt, revision, rollout)
                if not all(v and v.strip() for v in key):
                    raise RolloutSchemaError("null or blank group identity")
                item = make_row_partial(index, gold, answer, cfg.group_size, self.verifier)
                current = groups.get(key)
                if current is None:
                    # Consecutive prompts often share task, policy and batch. Reuse
                    # their immutable strings without a second, unbounded interning map.
                    if previous is None:
                        used += sum(map(getsizeof, key))
                    else:
                        key = tuple(old if old == new else new for old, new in zip(previous, key))
                        used += sum(getsizeof(new) for old, new in zip(previous, key) if new is not old)
                    previous = key
                    groups[key] = item
                    used += getsizeof(key) + getsizeof(item) + integers + _gold_bytes(item)
                else:
                    before = _gold_bytes(current)
                    merge_partial_into(current, item)
                    used += _gold_bytes(current) - before
                if used + getsizeof(groups) > cfg.spill_max_bytes:
                    runs.spill(groups)
                    previous = None
                    used = 0
        return runs.finish(groups)

    def run(self, dataset: Dataset) -> NestedDataset:
        cfg = self.config
        output = Path(cfg.output_arrow_path) if cfg.output_arrow_path else None
        if (
            output
            and isinstance(dataset, Dataset)
            and any(output.resolve() == Path(f["filename"]).resolve() for f in dataset.cache_files)
        ):
            raise RolloutSchemaError("output_arrow_path must differ from input cache files")
        with tempfile.TemporaryDirectory(dir=cfg.spill_dir, prefix="rollout-spill-") as directory:
            items = self._reduce(dataset, _Runs(directory, cfg))
            # Publish an explicit output only after the complete IPC stream is closed.
            with tempfile.NamedTemporaryFile(
                dir=output.parent if output else None, prefix="rollout-", suffix=".arrow", delete=False
            ) as temp:
                path = Path(temp.name)
            try:
                write_group_stream(items, str(path), cfg)
                if output:
                    path.replace(output)
                return NestedDataset(Dataset.from_file(str(output or path)))
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            finally:
                items.close()


def audit_rollout_dataset(dataset: Dataset, config: RolloutAuditConfig) -> NestedDataset:
    """Return one disk-backed audit row per observed group in lexicographic key order."""
    return RolloutAuditEngine(config).run(dataset)
