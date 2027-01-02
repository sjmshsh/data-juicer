import hashlib
import importlib.util
import io
import json
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.megatron_indexed import (
    MegatronDependencyError,
    MegatronFormatError,
    MegatronIndexedReader,
    MegatronInputValidationError,
    export_megatron_indexed,
    load_manifest,
    resolve_published_prefix,
    verify_megatron_indexed,
)
from data_juicer.utils.megatron_indexed.source import OrderedSource
from data_juicer.utils.megatron_indexed.writer import MegatronIndexedWriter
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

# NVIDIA/Megatron-LM core_v0.12.0, IndexedDatasetBuilder.add_document(ids, [len(ids)]).
DOCUMENTS = [[7, 8], [9]]
ORACLES = {
    "uint16": (
        "070008000900",
        "4d4d49444944580000010000000000000008020000000000000003000000000000000200000001000000"
        "00000000000000000400000000000000000000000000000001000000000000000200000000000000",
    ),
    "int32": (
        "070000000800000009000000",
        "4d4d49444944580000010000000000000004020000000000000003000000000000000200000001000000"
        "00000000000000000800000000000000000000000000000001000000000000000200000000000000",
    ),
}


class MegatronIndexedTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "output"
        self.path = self.root / "source.jsonl"
        self.parquet = self.root / "source.parquet"
        self.tokenizer = self.root / "tokenizer.json"

    def _json(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return self.path

    def _ids(self, docs=DOCUMENTS):
        return self._json({"input_ids": ids} for ids in docs)

    def _export(self, docs=DOCUMENTS, **options):
        export_megatron_indexed([self._ids(docs)], self.out, **options)
        return resolve_published_prefix(self.out)

    def _check_docs(self, prefix, docs):
        with MegatronIndexedReader(prefix) as reader:
            self.assertEqual(len(reader), len(docs))
            self.assertEqual(reader.document_count, len(docs))
            for i, doc in enumerate(docs):
                self.assertEqual(reader.get_document(i).tolist(), doc)
                self.assertEqual(reader.get_sequence(i).tolist(), doc)

    def test_pinned_oracle(self):
        for dtype, (binary, index) in ORACLES.items():
            with self.subTest(dtype=dtype):
                prefix = self._export(dtype=dtype)
                self.assertEqual(prefix.with_suffix(".bin").read_bytes(), bytes.fromhex(binary))
                self.assertEqual(prefix.with_suffix(".idx").read_bytes(), bytes.fromhex(index))
                self._check_docs(prefix, DOCUMENTS)
                manifest = load_manifest(self.out)
                self.assertEqual(manifest, json.loads((prefix.parent / "generation_manifest.json").read_bytes()))
                for ext in ("bin", "idx"):
                    raw = prefix.with_suffix("." + ext).read_bytes()
                    self.assertEqual(
                        manifest["files"][ext], {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                    )
                self.assertEqual(
                    set(p.name for p in prefix.parent.iterdir()), {"data.bin", "data.idx", "generation_manifest.json"}
                )

    def test_random_slices_and_all_boundaries(self):
        rng = random.Random(41)
        docs = [[rng.randrange(65536) for _ in range(rng.randint(1, 256))] for _ in range(517)]
        prefix = self._export(docs, dtype="uint16", batch_size=17)
        self._check_docs(prefix, docs)
        with MegatronIndexedReader(prefix) as reader:
            for _ in range(10_000):
                i = rng.randrange(len(docs))
                start = rng.randrange(len(docs[i]) + 1)
                stop = rng.randint(start, len(docs[i]))
                self.assertEqual(reader.get_sequence(i, start, stop - start).tolist(), docs[i][start:stop])
            for args in [(-1,), (len(docs),), (0, -1), (0, 0, -1), (0, len(docs[0]), 1)]:
                with self.assertRaises(IndexError):
                    reader.get_sequence(*args)
            for i in (-1, len(docs)):
                with self.assertRaises(IndexError):
                    reader.get_document(i)
            saved = reader.get_sequence(1, offset=1)
        reader.close()
        self.assertEqual(saved.tolist(), docs[1][1:])
        summary = verify_megatron_indexed(prefix, sample_slices=10_000, expected_one_seq_per_doc=True)
        self.assertEqual(summary["sample_slices"], 10_000)

    def test_sparse_offsets_across_four_gib(self):
        prefix = self.root / "sparse"
        boundary = 2**32
        prefix.with_suffix(".idx").write_bytes(
            struct.pack("<9sQBQQ", b"MMIDIDX\0\0", 1, 4, 3, 4)
            + struct.pack("<3i", 2**30 - 1, 2, 2)
            + struct.pack("<3q", 0, boundary - 4, boundary + 4)
            + struct.pack("<4q", 0, 1, 2, 3)
        )
        with prefix.with_suffix(".bin").open("wb") as stream:
            stream.seek(boundary - 8)
            stream.write(struct.pack("<5i", 11, 12, 13, 14, 15))
        verify_megatron_indexed(prefix, sample_slices=8, check_token_bounds=False, expected_one_seq_per_doc=True)
        with MegatronIndexedReader(prefix) as reader:
            self.assertEqual(reader.get_sequence(0, 2**30 - 2).tolist(), [11])
            self.assertEqual(reader.get_sequence(1).tolist(), [12, 13])
            self.assertEqual(reader.get_document(2).tolist(), [14, 15])

    def test_corruption_across_index_chunks(self):
        boundary = 65536
        count = boundary + 2
        pq.write_table(pa.table({"input_ids": [[7]] * count}), self.parquet)
        export_megatron_indexed([self.parquet], self.out, dtype="uint16")
        prefix = resolve_published_prefix(self.out)
        index = prefix.with_suffix(".idx")
        original = index.read_bytes()
        # The first pointer in the second chunk must continue from the first.
        # The last boundary in the first chunk must also precede the next one.
        for position, value in [(34 + 4 * count + 8 * boundary, 0), (34 + 12 * count + 8 * boundary, count)]:
            with self.subTest(position=position), self.assertRaises(MegatronFormatError):
                changed = bytearray(original)
                struct.pack_into("<q", changed, position, value)
                index.write_bytes(changed)
                verify_megatron_indexed(prefix)

    def test_projected_parquet_and_file_order(self):
        first = self.root / "z.parquet"
        for path, kind, rows in [
            (first, pa.large_list(pa.uint64()), [[8, 5], [1], [2]]),
            (self.parquet, pa.list_(pa.int16()), [[6, 7], [4]]),
        ]:
            table = pa.table({"ids": pa.array(rows, kind), "ignored": ["x" * 65536] * len(rows)})
            pq.write_table(table, path, row_group_size=2)
        paths = [first, self._json([{"ids": [3]}]), self.parquet, first]
        calls = []
        iterate = pq.ParquetFile.iter_batches

        def capture(file, **kwargs):
            calls.append(kwargs)
            return iterate(file, **kwargs)

        with patch.object(pq.ParquetFile, "iter_batches", capture):
            manifest = export_megatron_indexed(paths, self.out, column="ids", batch_size=2)
        self.assertEqual(calls, [{"columns": ["ids"], "batch_size": 2}] * 3)
        self._check_docs(resolve_published_prefix(self.out), [[8, 5], [1], [2], [3], [6, 7], [4], [8, 5], [1], [2]])
        for i, (path, count) in enumerate(zip(paths, [3, 1, 2, 3])):
            self.assertEqual(
                manifest["inputs"][i],
                {
                    "ordinal": i,
                    "path": path.name,
                    "format": path.suffix[1:],
                    "document_count": count,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "size_bytes": path.stat().st_size,
                },
            )

    def test_dtype_and_eod_policy(self):
        for size, dtype in [(65499, "uint16"), (65500, "int32")]:
            self._export(dtype="auto", vocab_size=size)
            self.assertEqual(load_manifest(self.out)["dtype"], dtype)
        for dtype, maximum in (("uint16", 65535), ("int32", 2**31 - 1)):
            prefix = self._export([[0], [maximum]], dtype=dtype, eod_policy="append", eod_token_id=maximum)
            expected = [[0, maximum], [maximum, maximum]]
            self._check_docs(prefix, expected)
            self._check_docs(
                self._export(expected, dtype=dtype, eod_policy="require_present", eod_token_id=maximum), expected
            )
        docs = [[1, 9], [9], [2, 3, 9]]
        pq.write_table(pa.table({"input_ids": pa.array(docs, pa.list_(pa.int32()))}), self.parquet)
        export_megatron_indexed([self.parquet], self.out, eod_policy="require_present", eod_token_id=9)
        self._check_docs(resolve_published_prefix(self.out), docs)

    def test_invalid_options_and_empty_inputs(self):
        for options in [
            {"dtype": "auto"},
            {"dtype": "float32"},
            {"vocab_size": 9},
            {"vocab_size": True},
            {"tokenizer_path": self.tokenizer},
            {"mode": "text"},
            {"mode": "text", "tokenizer_path": "missing/tokenizer.json"},
            {"mode": "mixed"},
            {"column": "absent"},
            {"batch_size": 0},
            {"max_sequence_length": 0},
            {"max_sequence_length": 2**31},
            {"max_sequence_length": 1},
            {"prefix": "../outside"},
            {"eod_policy": "unknown"},
            {"eod_policy": "append"},
            {"eod_policy": "append", "eod_token_id": True},
            {"eod_policy": "append", "eod_token_id": -1},
            {"eod_policy": "append", "eod_token_id": 65536, "dtype": "uint16"},
            {"eod_policy": "append", "eod_token_id": 1, "max_sequence_length": 2},
            {"eod_policy": "require_present", "eod_token_id": 8},
            {"eod_policy": "require_present", "eod_token": "eos"},
        ]:
            with self.subTest(options=options), self.assertRaises(MegatronInputValidationError):
                self._export(**options)
        for paths in ([], [self._ids([])], [self.root / "missing.jsonl"]):
            with self.assertRaises(MegatronInputValidationError):
                export_megatron_indexed(paths, self.out)
        for raw in (b"\xff", b"{}", b"[]", b"{"):
            self.path.write_bytes(raw)
            with self.assertRaises(MegatronInputValidationError):
                export_megatron_indexed([self.path], self.out)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_invalid_json_and_arrow_documents(self):
        for doc in ([], [True], [1.0], ["7"], [[7]], [None], None, [0, None], [-1], [2**31], [65536], "7", 1):
            self._ids([doc])
            pq.write_table(pa.table({"input_ids": [doc]}), self.parquet)
            for path in (self.path, self.parquet):
                with self.subTest(doc=doc, source=path.name), self.assertRaises(MegatronInputValidationError):
                    export_megatron_indexed([path], self.out, dtype="uint16" if doc == [65536] else "int32")
        for doc in ([1, True], [2**100], [False, 2]):
            with self.assertRaises(MegatronInputValidationError):
                self._export([doc])
        pq.write_table(pa.table({"input_ids": pa.array([[2**64 - 1]], pa.list_(pa.uint64()))}), self.parquet)
        with self.assertRaises(MegatronInputValidationError):
            export_megatron_indexed([self.parquet], self.out)
        for table in (
            pa.table({"other": [[1]]}),
            pa.table({"input_ids": pa.array([], type=pa.list_(pa.int32()))}),
            pa.table({"input_ids": pa.array([None], type=pa.list_(pa.int32()))}),
            pa.table({"input_ids": [[1, 2, 3]]}),
        ):
            pq.write_table(table, self.parquet)
            with self.assertRaises(MegatronInputValidationError):
                export_megatron_indexed([self.parquet], self.out, max_sequence_length=2)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_packed_metadata_rejected_before_projection(self):
        for key in (
            "attention_mask",
            "loss_mask",
            "position_ids",
            "cu_seqlens",
            "packed_lengths",
            "segment_ids",
            "doc_boundaries",
        ):
            row = {"input_ids": [2], key: None}
            self._json([{"input_ids": [1]}, row])
            pq.write_table(pa.Table.from_pylist([row]), self.parquet)
            with patch.object(pq.ParquetFile, "iter_batches", side_effect=AssertionError("projected too soon")):
                for path in (self.path, self.parquet):
                    with (
                        self.subTest(key=key, source=path.name),
                        self.assertRaisesRegex(MegatronInputValidationError, key),
                    ):
                        export_megatron_indexed([path], self.out, batch_size=1)

    def test_tokenizers_lazy_import(self):
        script = """
import sys
class BlockTokenizer:
    def find_spec(self, fullname, *args):
        if fullname == 'tokenizers':
            raise AssertionError('unexpected tokenizers import')
sys.meta_path.insert(0, BlockTokenizer())
from data_juicer.utils.megatron_indexed import export_megatron_indexed
export_megatron_indexed([sys.argv[1]], sys.argv[2])
assert 'tokenizers' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script, self._ids(), self.out], check=True)

    def test_missing_tokenizers(self):
        self.tokenizer.write_text("{}", encoding="utf-8")
        with patch.dict(sys.modules, {"tokenizers": None}), self.assertRaises(MegatronDependencyError):
            export_megatron_indexed(
                [self._json([{"text": "word"}])], self.out, mode="text", tokenizer_path=self.tokenizer
            )

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "optional tokenizers dependency")
    def test_frozen_text_tokenizer(self):
        import tokenizers

        vocab = {"bos": 0, "eos": 1, "hello": 2, "世界": 3}
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab))
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
        if hasattr(tokenizer, "compile"):
            tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
                single=[{"ids": [0]}, {"seq": "A"}, {"ids": [1]}]
            )
            self.assertEqual(tokenizer.compile().encode("hello").ids, [0, 2, 1])
            tokenizer.truncation = tokenizers.Truncation(max_length=3)
            tokenizer.padding = tokenizers.Padding(length=5)
        else:
            tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
                single="bos $A eos", special_tokens=[("bos", 0), ("eos", 1)]
            )
            self.assertEqual(tokenizer.encode("hello").ids, [0, 2, 1])
            tokenizer.enable_truncation(max_length=3)
            tokenizer.enable_padding(length=5)
        tokenizer.save(str(self.tokenizer))
        options = {"mode": "text", "tokenizer_path": self.tokenizer, "dtype": "auto"}
        self._json([{"text": "hello 世界 hello 世界"}])
        pq.write_table(pa.table({"text": ["世界"]}), self.parquet)
        for policy, extra in [("none", []), ("append", [1])]:
            eod = {"eod_token": "eos"} if extra else {}
            manifest = export_megatron_indexed([self.path, self.parquet], self.out, **options, eod_policy=policy, **eod)
            self.assertEqual(manifest["dtype"], "uint16")
            self.assertEqual(
                manifest["tokenizer"],
                {
                    "vocab_size": 4,
                    "tokenizers_version": tokenizers.__version__,
                    "sha256": hashlib.sha256(self.tokenizer.read_bytes()).hexdigest(),
                },
            )
            self._check_docs(resolve_published_prefix(self.out), [[2, 3, 2, 3] + extra, [3] + extra])
        self._json([{"text": "hello eos"}])
        export_megatron_indexed([self.path], self.out, **options, eod_policy="require_present", eod_token_id=1)
        self._check_docs(resolve_published_prefix(self.out), [[2, 1]])
        for extra in (
            {"eod_policy": "append", "eod_token": "unknown"},
            {"eod_policy": "require_present", "eod_token_id": 3},
        ):
            with self.assertRaises(MegatronInputValidationError):
                export_megatron_indexed([self.path], self.out, **options, **extra)
        for text in ("", "  ", None, 3, ["hello"]):
            with self.subTest(text=text), self.assertRaises(MegatronInputValidationError):
                export_megatron_indexed(
                    [self._json([{"text": text}])], self.out, **options, eod_policy="append", eod_token_id=1
                )

    def test_index_and_binary_corruption(self):
        prefix = self._export()
        idx, binary = prefix.with_suffix(".idx"), prefix.with_suffix(".bin")
        original = idx.read_bytes()
        for offset, fmt, value in [
            (0, "B", 0),
            (9, "Q", 2),
            (17, "B", 7),
            (18, "Q", 0),
            (18, "Q", 2**64 - 1),
            (26, "Q", 1),
            (34, "i", 0),
            (38, "i", -1),
            (42, "q", 1),
            (50, "q", -1),
            (50, "q", 2**63 - 1),
            (58, "q", 1),
            (66, "q", 3),
            (74, "q", 1),
        ]:
            with self.subTest(offset=offset, value=value), self.assertRaises(MegatronFormatError):
                damaged = bytearray(original)
                struct.pack_into("<" + fmt, damaged, offset, value)
                idx.write_bytes(damaged)
                verify_megatron_indexed(prefix)
        for path, raw in ((idx, original), (binary, binary.read_bytes())):
            for damaged in (b"", raw[:10], raw[:-1], raw + b"\x00"):
                with self.subTest(ext=path.suffix, length=len(damaged)), self.assertRaises(MegatronFormatError):
                    path.write_bytes(damaged)
                    verify_megatron_indexed(prefix)
            path.write_bytes(raw)

    def test_invalid_manifest_json(self):
        prefix = self._export()
        manifest = self.root / "invalid.json"
        for raw, cause in [(b'{"dtype":', json.JSONDecodeError), (b'{"dtype":"\xff"}', UnicodeDecodeError)]:
            with self.subTest(raw=raw):
                manifest.write_bytes(raw)
                with self.assertRaisesRegex(MegatronFormatError, "^Invalid manifest JSON$") as error:
                    verify_megatron_indexed(prefix, manifest_path=manifest)
                self.assertIsInstance(error.exception.__cause__, cause)

    def test_manifest_digests_and_token_bounds(self):
        prefix = self._export(vocab_size=10)
        manifest = self.out / "manifest.json"
        binary = prefix.with_suffix(".bin")
        binary.write_bytes(struct.pack("<3i", 8, 8, 9))
        with self.assertRaisesRegex(MegatronFormatError, "SHA-256"):
            verify_megatron_indexed(prefix, manifest_path=manifest)
        verify_megatron_indexed(prefix, manifest_path=manifest, check_digests=False)
        for invalid in (-1, 10):
            binary.write_bytes(struct.pack("<3i", 7, 8, invalid))
            with self.assertRaisesRegex(MegatronFormatError, "vocabulary"):
                verify_megatron_indexed(prefix, manifest_path=manifest, check_digests=False)
        binary.write_bytes(bytes.fromhex(ORACLES["int32"][0]))
        with self.assertRaises(MegatronFormatError):
            verify_megatron_indexed(prefix, vocab_size=9)
        index = prefix.with_suffix(".idx")
        index.write_bytes(index.read_bytes()[:-24] + struct.pack("<3q", 0, 0, 2))
        with self.assertRaisesRegex(MegatronFormatError, "SHA-256"):
            verify_megatron_indexed(prefix, manifest_path=manifest)
        with self.assertRaisesRegex(MegatronFormatError, "one sequence"):
            verify_megatron_indexed(prefix, expected_one_seq_per_doc=True)
        with MegatronIndexedReader(prefix) as reader:
            self.assertEqual(reader.get_document(0).tolist(), [])
            self.assertEqual(reader.get_document(1).tolist(), [7, 8, 9])

    def test_direct_writer_cleans_up_failed_spools(self):
        for name, docs in [("empty", []), ("invalid", [[7, 8], [-1]])]:
            with self.subTest(name=name):
                source = OrderedSource([self._ids(docs)], batch_size=1)
                with self.assertRaises(MegatronInputValidationError):
                    MegatronIndexedWriter(self.root / name).write(source)
                self.assertEqual(list(self.root.glob("*.spool")), [])

        # A failed exclusive open must not remove another caller's spool.
        existing = self.root / "pointers.spool"
        existing.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            MegatronIndexedWriter(self.root / "collision").write(OrderedSource([self._ids()]))
        self.assertEqual(list(self.root.glob("*.spool")), [existing])
        self.assertEqual(existing.read_bytes(), b"existing")

    def test_atomic_publication_and_rollback(self):
        first = self._export()
        snapshot = (self.out / "manifest.json").read_bytes()

        def unchanged():
            self.assertEqual((self.out / "manifest.json").read_bytes(), snapshot)
            self.assertEqual(list((self.out / "generations").iterdir()), [first.parent])
            self.assertEqual({p.name for p in self.out.iterdir()}, {"manifest.json", "generations"})
            self._check_docs(first, DOCUMENTS)

        with self.assertRaises(MegatronInputValidationError):
            self._export([[1], [2], [-1]], batch_size=1)
        unchanged()
        for point in ("verify_megatron_indexed", "os.replace"):
            with patch(f"data_juicer.utils.megatron_indexed.writer.{point}", side_effect=OSError("injected")) as fail:
                with self.assertRaisesRegex(OSError, "injected"):
                    self._export([[3]])
                fail.assert_called_once()
            unchanged()
        second = self._export([[4]])
        self.assertNotEqual(first, second)
        self._check_docs(first, DOCUMENTS)
        self._check_docs(second, [[4]])

    def test_cli_export_and_verify(self):
        # tests/run.py exposes tests/tools as "tools" during discovery.
        script = Path(__file__).resolve().parents[2] / "tools/postprocess/megatron_indexed.py"
        spec = importlib.util.spec_from_file_location("megatron_indexed_cli", script)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)

        def run(*args):
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli.main(list(map(str, args))), 0)
            return json.loads(stdout.getvalue())

        result = run(
            "export", "--input", self._ids(), "--output-dir", self.out, "--prefix", "train", "--dtype", "uint16"
        )
        self.assertEqual(result, load_manifest(self.out))
        self.assertEqual(result["prefix"], "train")
        summary = run("verify", "--output-dir", self.out, "--sample-slices", "10")
        self.assertEqual(summary["token_count"], 3)
        self.assertTrue(summary["digests_checked"])
        prefix = resolve_published_prefix(self.out)
        self.assertEqual(run("verify", "--prefix", prefix)["dtype"], "uint16")
        with redirect_stderr(io.StringIO()) as stderr:
            self.assertNotEqual(
                cli.main(["export", "--input", str(self.path), "--output-dir", str(self.out), "--dtype", "auto"]), 0
            )
        self.assertEqual(json.loads(stderr.getvalue())["error"], "MegatronInputValidationError")
        prefix.with_suffix(".idx").write_bytes(b"")
        with redirect_stderr(io.StringIO()) as stderr:
            self.assertNotEqual(cli.main(["verify", "--output-dir", str(self.out)]), 0)
        self.assertEqual(json.loads(stderr.getvalue())["error"], "MegatronFormatError")
