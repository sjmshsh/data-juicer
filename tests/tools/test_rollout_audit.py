"""Independent list oracle, reduction properties, local Arrow and recipe integration."""

import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from datasets import Dataset

from data_juicer.core.data import NestedDataset
from data_juicer.utils.rollout_audit import pipeline
from data_juicer.utils.rollout_audit.answers import (
    AnswerVerifierConfig,
    ExactAnswerVerifier,
)
from data_juicer.utils.rollout_audit.groups import (
    GroupPartial,
    decode_mask_bytes,
    decode_mask_hex,
    encode_mask_bytes,
    encode_mask_hex,
    finalize_group,
    make_row_partial,
    mask_byte_width,
    merge_partial_into,
    merge_partials,
)
from data_juicer.utils.rollout_audit.pipeline import (
    RolloutAuditConfig,
    RolloutSchemaError,
    audit_rollout_dataset,
    build_output_schema,
)

KEY = ("task", "prompt", "revision", "batch")
IDENTITY = ("task_id", "prompt_id", "policy_revision", "rollout_batch")
COLUMNS = (*IDENTITY, "attempt_index", "gold", "final_answer")
VERIFIER = ExactAnswerVerifier(AnswerVerifierConfig())


def oracle(attempts, size, key=KEY):
    """Values in the fixture have hand-labelled numerator/denominator pairs."""
    labels = {"1/2": (1, 2), "2/4": (2, 4), ".5": (5, 10), "1": (1, 1), "0": (0, 1)}
    slots = [[] for _ in range(size)]
    golds = set()
    errors = set()
    for i, gold, answer in attempts:
        g, a = labels.get(gold), labels.get(answer)
        if g is None:
            errors.add("invalid_gold")
        else:
            divisor = math.gcd(*g)
            golds.add(f"{g[0] // divisor}/{g[1] // divisor}")
        if a is None:
            errors.add("invalid_answer")
        if type(i) is int and 0 <= i < size:
            slots[i].append((g, a))
        else:
            errors.add("index_out_of_range")
    if len(golds) > 1:
        errors.add("gold_conflict")
    if not all(slots):
        errors.add("missing_attempt")
    if any(len(slot) > 1 for slot in slots):
        errors.add("duplicate_slot")

    order = [
        "missing_attempt",
        "duplicate_slot",
        "index_out_of_range",
        "invalid_gold",
        "gold_conflict",
        "invalid_answer",
    ]
    codes = [name for name in order if name in errors]
    result = dict(zip(IDENTITY, key))
    result.update(
        group_size=size,
        attempt_count=len(attempts),
        reason_flags=sum(2 ** order.index(c) for c in codes),
        reason_codes=codes,
        canonical_gold=next(iter(golds)) if len(golds) == 1 and "invalid_gold" not in errors else None,
        policy_version="rollout_audit.v1",
        schema_version="1.0.0",
    )
    for name, bits in [
        ("seen", [bool(slot) for slot in slots]),
        ("invalid", [any(a is None for _, a in slot) for slot in slots]),
        ("correct", [any(g and a and g[0] * a[1] == a[0] * g[1] for g, a in slot) for slot in slots]),
    ]:
        result[name + "_count"] = sum(bits)
        packed = bytearray((size + 7) // 8)
        for i, bit in enumerate(bits):
            if bit:
                packed[i // 8] += 2 ** (i % 8)
        result[name + "_mask"] = packed.hex()
    k = result["correct_count"]
    status = {size: "all_pass", 0: "all_fail"}.get(k, "mixed")
    # Sum squared deviations from mean k / size, then divide by size.
    numerator = k * (size - k) ** 2 + (size - k) * k**2
    denominator = size**3
    divisor = math.gcd(numerator, denominator)
    result.update(
        status="quarantine" if errors else status,
        reward_variance_num=None if errors else numerator // divisor,
        reward_variance_den=None if errors else denominator // divisor,
    )
    return result


def reduce_attempts(attempts, size):
    partial = GroupPartial()
    for row in attempts:
        partial = merge_partials(partial, make_row_partial(*row, size, VERIFIER))
    return finalize_group(KEY, partial, size)


class TestGroupReduction(unittest.TestCase):
    def test_every_binary_group(self):
        rng = random.Random(41)
        count = 0
        for size in range(2, 9):
            for answers in itertools.product([".5", "0"], repeat=size):
                rows = [(i, "2/4", a) for i, a in enumerate(answers)]
                rng.shuffle(rows)
                self.assertEqual(reduce_attempts(rows, size), oracle(rows, size))
                count += 1
        self.assertEqual(count, 508)

    def test_corrupt_groups(self):
        valid = [(0, "2/4", "1/2"), (1, ".5", "0")]
        cases = [valid[:1], valid[1:], valid + valid, [(0, "bad", "1"), valid[1]], [valid[0], (1, "1", "1")]]
        for answer in ("0", "1/2", "bad"):
            duplicate = (0, "2/4", answer)
            cases.extend([valid + [duplicate], [duplicate] + valid])
        for index in (-1, 2, None, True, 0.0, "0"):
            cases.append(valid + [(index, "2/4", "0")])
        for bad in (
            "The answer is 1",
            r"\boxed{42}",
            "1/0",
            "NaN",
            "Inf",
            "1e2",
            "1_000",
            "1,000",
            "１",
            "0" * 1025,
            None,
        ):
            cases.append([valid[0], (1, ".5", bad)])
        for attempts in cases:
            with self.subTest(attempts=attempts):
                actual = reduce_attempts(attempts, 2)
                self.assertEqual(actual, oracle(attempts, 2))
                self.assertEqual(actual["status"], "quarantine")

    def test_shuffled_reduction_trees(self):
        rng = random.Random(20270102)
        valid = [(i, "1/2", rng.choice(["2/4", ".5", "1"])) for i in range(16)]
        corrupt = valid[:-1] + [(0, "0", "0"), (1, None, "bad"), (-1, "1", None), (16, "bad", "0")]
        self.assertEqual(oracle(corrupt, 16)["reason_flags"], 63)
        for rows in (valid, corrupt):
            expected = oracle(rows, 16)
            for _ in range(100):
                nodes = [make_row_partial(*row, 16, VERIFIER) for row in rows]
                rng.shuffle(nodes)
                while len(nodes) > 1:
                    left = nodes.pop(rng.randrange(len(nodes)))
                    right = nodes.pop(rng.randrange(len(nodes)))
                    nodes.append(merge_partials(left, right))
                self.assertEqual(finalize_group(KEY, nodes[0], 16), expected)

    def test_merge_overflow_and_immutability(self):
        partial = make_row_partial(0, "1", "0", 2, VERIFIER)
        self.assertEqual(merge_partials(partial, partial).attempt_count, 2)
        self.assertEqual(partial.attempt_count, 1)
        full = GroupPartial(attempt_count=2**63 - 1)
        with self.assertRaises(OverflowError):
            merge_partial_into(full, partial)
        self.assertEqual(full, GroupPartial(attempt_count=2**63 - 1))

    def test_mask_bounds(self):
        for size in (2, 7, 8, 9, 256):
            mask = 1 | (1 << (size - 1))
            width = (size + 7) // 8
            self.assertEqual(mask_byte_width(size), width)
            data = encode_mask_bytes(mask, size)
            self.assertEqual(len(data), width)
            self.assertEqual(decode_mask_bytes(data, size), mask)
            self.assertEqual(encode_mask_hex(mask, size), data.hex())
            self.assertEqual(decode_mask_hex(data.hex(), size), mask)
            with self.assertRaises(ValueError):
                encode_mask_bytes(1 << size, size)
        self.assertEqual(data, b"\x01" + bytes(30) + b"\x80")
        for bad in ("f", "ff", "0000", "0A", " z"):
            with self.assertRaises(ValueError):
                decode_mask_hex(bad, 2)
        with self.assertRaises(ValueError):
            decode_mask_bytes(b"\x00\x00", 2)


class TestExactAnswers(unittest.TestCase):
    def test_rational(self):
        for canonical, tokens in {
            "1/2": ["0.5", "2/4", "+0.50", ".5", "000.500", "0" * 510 + ".5", ".5" + "0" * 510, "0" * 505 + "2/00004"],
            "0/1": ["-0", "0.0", "0/5", "-.0000", "+0000"],
            "-1/2": ["-2/4", "-.5", "\n\t -000.50 \r"],
            "42/1": ["+042", "42.00", "84/2"],
        }.items():
            for token in tokens:
                self.assertEqual(VERIFIER.parse(token).canonical, canonical)
        self.assertTrue(VERIFIER.parse("0" * 1024).ok)
        self.assertTrue(VERIFIER.parse("9" * 128).ok)
        for token in (
            "",
            ".",
            "+.",
            "1.",
            "1/-2",
            "1/+2",
            "1/000",
            "1 2",
            "1 /2",
            "1\v",
            "2\f",
            "١",
            "A",
            "0" * 1025,
            "1" * 129,
            "1/" + "2" * 129,
            "." + "0" * 128 + "1",
            "1." + "1" * 128,
            "3 kg",
            "(4)",
            "1+1",
            1,
            0.5,
            True,
            [],
            {},
            None,
        ):
            result = VERIFIER.parse(token)
            self.assertFalse(result.ok)
            self.assertIsNone(result.canonical)
            self.assertTrue(result.error)

    def test_custom_limits_and_strict_type(self):
        class Token(str):
            pass

        verifier = ExactAnswerVerifier(AnswerVerifierConfig(max_input_length=8, max_significant_digits=2))
        self.assertEqual(verifier.parse("000.5000").canonical, "1/2")
        for token in (Token("1"), " 000.5000", "123", "123/123", "0.001", "1/123"):
            self.assertFalse(verifier.parse(token).ok)

    def test_choice(self):
        for sensitive in (True, False):
            verifier = ExactAnswerVerifier(AnswerVerifierConfig("choice", ("A", "B", "1"), sensitive))
            self.assertEqual(verifier.parse(" \nA\t").canonical, "A")
            self.assertEqual(verifier.parse("a").canonical, None if sensitive else "A")
            self.assertEqual(verifier.parse("1").canonical, "1")
            for token in (1, True, 1.0, ".5", "1/2", "A B", "Ａ", "A.", None, ["A"]):
                self.assertFalse(verifier.parse(token).ok)


def sample(attempt, key=KEY):
    return dict(zip(COLUMNS, (*key, *attempt)), trace="x" * 1024)


class TestLocalAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.spills = self.dir / "spills"
        self.spills.mkdir()
        self.path = self.dir / "audit.arrow"

    def audit(self, data, size=2, **options):
        cfg = RolloutAuditConfig(size, output_arrow_path=str(self.path), spill_dir=str(self.spills), **options)
        return audit_rollout_dataset(data, cfg)

    def test_multipass_merge(self):
        rng = random.Random(41)
        records, expected = [], []
        for index in range(40):
            key = ("数学", f"p{index:02d}", "revision", "batch")
            attempts = [(i, "2/4", rng.choice(["1", ".5"])) for i in range(4)]
            if index % 3 == 0:
                attempts = attempts[:-1] + [(0, "1", "0"), (9, "bad", "bad"), (0, ".5", "?")]
            records.extend(sample(row, key) for row in attempts)
            expected.append(oracle(attempts, 4, key))
        rng.shuffle(records)
        data = NestedDataset(Dataset.from_list(records))
        self.assertEqual(self.audit(data, 4).to_list(), expected)
        with patch.object(pipeline._Runs, "write", autospec=True, side_effect=pipeline._Runs.write) as write:
            result = self.audit(
                data, 4, spill_max_bytes=1024, max_merge_fan_in=2, input_batch_size=3, output_batch_size=7
            )
            levels = {call.args[1].name.split("-")[0] for call in write.call_args_list}
            self.assertTrue({"0", "1", "2"}.issubset(levels))
        self.assertIsInstance(result, NestedDataset)
        self.assertTrue(result.cache_files)
        self.assertEqual(result.to_list(), expected)
        self.assertEqual([len(b) for b in pa.ipc.open_stream(str(self.path))], [7, 7, 7, 7, 7, 5])
        self.assertEqual(list(self.spills.iterdir()), [])

    def test_masks_and_empty_stream(self):
        rows = [(i, "1/2", ".5" if i in (0, 255) else "0") for i in range(256)]
        data = Dataset.from_list([sample(row) for row in rows])
        for encoding in ("hex", "bytes"):
            out = self.audit(data, 256, mask_encoding=encoding)
            expected = oracle(rows, 256)
            if encoding == "bytes":
                for name in ("seen_mask", "correct_mask", "invalid_mask"):
                    expected[name] = bytes.fromhex(expected[name])
            self.assertEqual(out.to_list(), [expected])
            empty = self.audit(data.select([]), 256, mask_encoding=encoding)
            self.assertEqual(len(empty), 0)
            self.assertEqual(len(empty.column_names), 20)
            reader = pa.ipc.open_stream(str(self.path))
            self.assertEqual(reader.schema, build_output_schema(256, encoding))
            self.assertEqual([len(b) for b in reader], [0])
            self.assertEqual(
                reader.schema.field("seen_mask").type, pa.binary(32) if encoding == "bytes" else pa.string()
            )
            self.assertEqual(
                [f.name for f in reader.schema if f.nullable],
                ["canonical_gold", "reward_variance_num", "reward_variance_den"],
            )

    def test_hf_projection_and_logical_selection(self):
        rows = [(0, "1", "0"), (1, "1", "1"), (2, "bad", "bad")]
        data = Dataset.from_list([sample(row) for row in rows]).select([1, 0, 1])
        # A custom HF transform would fail if the audit tried to fetch formatted rows.
        data.set_transform(lambda _: self.fail("unexpected row materialization"))
        for batch in pipeline._batches(data, RolloutAuditConfig(2, input_batch_size=1)):
            self.assertEqual(batch.schema.names, list(COLUMNS))
            self.assertEqual(len(batch), 1)
        out = self.audit(data, input_batch_size=1)
        self.assertEqual(out.to_list(), [oracle([rows[1], rows[0], rows[1]], 2)])

    def test_hot_key_and_automatic_output(self):
        data = Dataset.from_list([sample((0, "1", "1"))] * 4096)
        config = RolloutAuditConfig(2, spill_max_bytes=1024, input_batch_size=17)
        with patch.object(pipeline._Runs, "spill", side_effect=AssertionError("unexpected spill")):
            out = audit_rollout_dataset(data, config)
        path = Path(out.cache_files[0]["filename"])
        self.addCleanup(path.unlink, missing_ok=True)
        self.assertTrue(path.exists())
        self.assertEqual(out[0]["attempt_count"], 4096)
        self.assertEqual(out[0]["reason_codes"], ["missing_attempt", "duplicate_slot"])
        with self.assertRaisesRegex(RolloutSchemaError, "input cache"):
            audit_rollout_dataset(out, RolloutAuditConfig(2, output_arrow_path=str(path)))

    def test_independent_group_identities(self):
        keys = [KEY] + [(*KEY[:i], "different", *KEY[i + 1 :]) for i in range(4)]
        attempts = [(0, "1", "1"), (1, "1", "0")]
        data = Dataset.from_list([sample(row, key) for row in attempts for key in keys])
        self.assertEqual(self.audit(data).to_list(), [oracle(attempts, 2, key) for key in sorted(keys)])

    def test_configurable_keys_and_choice(self):
        data = Dataset.from_list([sample((0, "A", "a")), sample((1, "a", "B"))])
        data = data.rename_columns({name: "custom_" + name for name in COLUMNS})
        out = self.audit(
            data,
            answer_mode="choice",
            choices=["A", "B"],
            choice_case_sensitive=False,
            **{name + "_key": "custom_" + name for name in COLUMNS},
        )
        self.assertEqual((out[0]["canonical_gold"], out[0]["correct_mask"], out[0]["status"]), ("A", "01", "mixed"))

    def test_bad_config(self):
        for size in (1, 257, True, 2.0, "2"):
            with self.assertRaises(RolloutSchemaError):
                RolloutAuditConfig(size)
        for options in (
            dict(answer_mode="fuzzy"),
            dict(answer_mode="choice"),
            dict(mask_encoding="int"),
            dict(max_input_length=65537),
            dict(max_input_length=0),
            dict(max_significant_digits=False),
            dict(choice_case_sensitive=1),
            dict(input_batch_size=True),
            dict(output_batch_size=0),
            dict(spill_max_bytes=-1),
            dict(max_merge_fan_in=1),
            dict(gold_key="task_id"),
            dict(gold_key=""),
        ):
            with self.subTest(options=options), self.assertRaises(RolloutSchemaError):
                RolloutAuditConfig(2, **options)
        for choices in ([], "AB", ["A", "A"], ["a", "A"], [" "], ["A B"], [""], ["Ａ"], ["A", True]):
            with self.assertRaises(RolloutSchemaError):
                RolloutAuditConfig(2, answer_mode="choice", choices=choices, choice_case_sensitive=False)

    def test_bad_schema(self):
        record = sample((0, "1", "1"))
        for name in COLUMNS:
            with self.assertRaises(RolloutSchemaError):
                self.audit(Dataset.from_list([{k: v for k, v in record.items() if k != name}]))
        for name in COLUMNS:
            for value in ([1], {"a": "b"}, True):
                if name in ("gold", "final_answer") and value is True:
                    continue
                with self.subTest(name=name, value=value), self.assertRaises(RolloutSchemaError):
                    self.audit(Dataset.from_list([{**record, name: value}]))
        for name in IDENTITY:
            for value in (None, "", " \n", "\u2003"):
                with self.assertRaises(RolloutSchemaError):
                    self.audit(Dataset.from_list([record, {**record, name: value}]))
        self.assertFalse(self.path.exists())

    def test_quarantine_null_and_numeric(self):
        attempts = [(0, "1", None), (1, None, "1"), (None, "1", "0")]
        out = self.audit(Dataset.from_list([sample(row) for row in attempts]))
        self.assertEqual(out.to_list(), [oracle(attempts, 2)])
        data = Dataset.from_list([sample((0, "1", 1)), sample((1, "1", 0))])
        self.assertEqual(self.audit(data)[0]["reason_codes"], ["invalid_answer"])

    def test_clean_up_after_error(self):
        records = [sample((0, "1", "1"), ("t", str(i), "p", "b")) for i in range(10)]
        records.append({**records[0], "task_id": None})
        self.path.write_bytes(b"prior result")
        with self.assertRaises(RolloutSchemaError):
            self.audit(Dataset.from_list(records), spill_max_bytes=1024)
        with patch.object(pipeline, "finalize_group", side_effect=RuntimeError("sink failed")):
            with self.assertRaises(RuntimeError):
                self.audit(Dataset.from_list(records[:-1]), spill_max_bytes=1024, max_merge_fan_in=2)
        self.assertEqual(self.path.read_bytes(), b"prior result")
        self.assertEqual(list(self.spills.iterdir()), [])
        self.assertEqual(set(self.dir.iterdir()), {self.spills, self.path})


def run_recipe():
    """Run the real loader in a fresh process to isolate the plugin registry."""
    from data_juicer.config.config import init_configs
    from data_juicer.core.executor import DefaultExecutor
    from data_juicer.core.preflight import PipelineConfigError, pre_instantiation_check
    from data_juicer.ops.base_op import OPERATORS

    config = init_configs(["--config", sys.argv[1]], load_configs_only=True)
    case = sys.argv[2]
    executor = DefaultExecutor(config)
    if case == "invalid":
        with unittest.TestCase().assertRaisesRegex(RolloutSchemaError, "group_size"):
            executor.run()
        return
    if case == "empty":
        # The HF JSON file loader cannot infer a schema from a zero-byte file.
        data = NestedDataset(Dataset.from_list([sample((0, "1", "1"))]).select([]))
        result = executor.run(dataset=data)
    else:
        result = executor.run()
    if case == "jsonl":
        for mode in ("ray", "ray_partitioned"):
            with unittest.TestCase().assertRaisesRegex(PipelineConfigError, "does not support executor mode"):
                pre_instantiation_check(config.process, executor_type=mode)
        op = OPERATORS.get("rollout_audit_pipeline")(group_size=8)
        with unittest.TestCase().assertRaisesRegex(RolloutSchemaError, "local"):
            op.run(type("RayDataset", (), {})())
    if not isinstance(result, NestedDataset) or not result.cache_files:
        raise AssertionError("executor did not return a disk-backed NestedDataset")


class TestRecipe(unittest.TestCase):
    def check_recipe(self, case):
        rows = [(i, "2/4", ".5" if i % 2 else "1") for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            source.write_text("".join(json.dumps(sample(row)) + "\n" for row in rows), encoding="utf-8")
            output = root / ("output.jsonl" if case == "jsonl" else "output.parquet")
            arrow = root / "result.arrow"
            config = {
                "dataset_path": str(source),
                "text_keys": [],
                "work_dir": str(root / "work"),
                "ds_cache_dir": str(root / "cache"),
                "export_path": str(output),
                "np": 1,
                "open_monitor": False,
                "executor_type": "default",
                "custom_operator_paths": ["demos/rollout_audit/rollout_audit_pipeline.py"],
                "process": [
                    {
                        "rollout_audit_pipeline": {
                            "group_size": 1 if case == "invalid" else 8,
                            "output_arrow_path": str(arrow),
                        }
                    }
                ],
            }
            recipe = root / "recipe.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from tests.tools.test_rollout_audit import run_recipe; run_recipe()",
                    str(recipe),
                    case,
                ],
                cwd=Path(__file__).resolve().parents[2],
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:] + proc.stdout[-1000:])
            if case == "invalid":
                self.assertFalse(output.exists())
                self.assertFalse(arrow.exists())
                return
            expected = [] if case == "empty" else [oracle(rows, 8)]
            with pa.ipc.open_stream(str(arrow)) as stream:
                self.assertEqual(stream.schema, build_output_schema(8))
                self.assertEqual(stream.read_all().to_pylist(), expected)
            if case == "jsonl":
                self.assertEqual([json.loads(line) for line in output.read_text().splitlines()], expected)
            else:
                table = pq.read_table(output)
                self.assertEqual(table.num_columns, 20)
                self.assertEqual(table.to_pylist(), expected)

    def test_parquet(self):
        self.check_recipe("parquet")

    def test_jsonl_and_ray_rejection(self):
        self.check_recipe("jsonl")

    def test_empty(self):
        self.check_recipe("empty")

    def test_invalid_group_size(self):
        self.check_recipe("invalid")
