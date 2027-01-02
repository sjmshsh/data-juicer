import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr
from dataclasses import replace
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.visual_segments import (
    STEP_US,
    VideoDescriptorTrack,
    VideoSlotSpec,
    VisualSegmentsConfig,
    VisualSegmentsDependencyError,
    VisualSegmentsInputError,
    align_pair,
    compute_frame_descriptor,
    decode_video_slot,
    exhaustive_align_pair,
    load_descriptor_fixtures,
    load_video_slots_from_export,
    locate_segments,
    retrieve_candidates,
    save_descriptor_fixtures,
)
from data_juicer.utils.visual_segments.frames import active_frames

_HAS_AV = importlib.util.find_spec("av") is not None
_ROOT = Path(__file__).resolve().parents[2]


def _script(folder):
    # tests/run.py exposes tests/tools as "tools" during discovery.
    path = _ROOT / "tools" / folder / "visual_segments.py"
    spec = importlib.util.spec_from_file_location(f"visual_segments_{folder}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _track(name, states, speed=1):
    rng = np.random.default_rng(182)
    hashes = rng.integers(0, 2**64, 512, dtype=np.uint64)
    luma = rng.standard_normal((512, 64)).astype(np.float32)
    luma -= luma.mean(axis=1, keepdims=True)
    luma /= np.linalg.norm(luma, axis=1, keepdims=True)
    active = np.ones(len(states), bool)
    times = np.rint(np.arange(len(states) + 1) * STEP_US / speed).astype(np.int64)
    return VideoDescriptorTrack(
        name, 0, int(times[-1]), times[:-1], hashes[list(states)], luma[list(states)], active, active.copy()
    )


class VisualSegmentsTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cli = _script("postprocess")
        self.bench = _script("benchmark")
        self.rng = np.random.default_rng(41)

    def test_export_keys_types_and_fallback(self):
        first, second = self.root / "first.jsonl", self.root / "second.parquet"
        first.write_text('{"key": 1, "v": ["a","b"]}\n{"v":"c"}\n')
        pq.write_table(pa.table({"v": [["d", "e"]]}), second)
        slots = load_video_slots_from_export([first, second], video_key="v", sample_id_key="key")
        self.assertEqual(
            [(s.sample_id, s.video_slot) for s in slots],
            [(1, 0), (1, 1), ("file0:row1", 0), ("file1:row0", 0), ("file1:row0", 1)],
        )
        self.assertEqual(Path(slots[0].path), self.root / "a")
        for row in (
            {"videos": None},
            {"videos": []},
            {"videos": [3]},
            {"videos": " "},
            {"videos": "a", "id": True},
            {"videos": "a", "id": {}},
            [],
            {},
        ):
            first.write_text(json.dumps(row))
            with self.assertRaises(VisualSegmentsInputError):
                load_video_slots_from_export([first])
        first.write_text('{"id":"x", "videos":"v"}\n')
        with self.assertRaises(VisualSegmentsInputError):
            load_video_slots_from_export([first, first])

    def test_lazy_import_and_missing_dependency(self):
        code = "import sys; import data_juicer.utils.visual_segments; assert 'av' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True, cwd=_ROOT)
        with patch.dict(sys.modules, {"av": None}), self.assertRaises(VisualSegmentsDependencyError):
            decode_video_slot(VideoSlotSpec("x", 0, __file__))

    def test_fixture_round_trip_and_rejections(self):
        track = _track("a", range(32))
        fixture = self.root / "tracks.jsonl"
        save_descriptor_fixtures(fixture, [track])
        (loaded,) = load_descriptor_fixtures(fixture)
        for key, value in vars(track).items():
            np.testing.assert_equal(getattr(loaded, key), value)
        with self.assertRaises(VisualSegmentsInputError):
            retrieve_candidates([track, loaded])
        data = json.loads(fixture.read_text())
        for key, invalid in (
            ("pts_us", [0] * 32),
            ("hashes", [-1] * 32),
            ("seed_mask", [1] * 32),
            ("luma", [[0.0]] * 32),
            ("video_slot", -1),
        ):
            fixture.write_text(json.dumps({**data, key: invalid}))
            with self.assertRaises(VisualSegmentsInputError):
                load_descriptor_fixtures(fixture)

    def test_descriptor_normalization_and_static_runs(self):
        config = VisualSegmentsConfig()
        still, other = self.rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
        blank = np.full_like(still, 100)
        descriptors = [compute_frame_descriptor(f) for f in [blank, other, still, still, still, other]]
        hashes, luma, flags = map(np.asarray, zip(*descriptors))
        self.assertEqual(hashes.dtype, np.uint64)
        self.assertEqual(luma.dtype, np.float32)
        self.assertEqual(luma.shape, (6, 64))
        self.assertEqual(np.linalg.norm(luma[0]), 0)
        self.assertAlmostEqual(float(np.linalg.norm(luma[1])), 1, places=6)
        self.assertAlmostEqual(float(np.mean(luma[1])), 0, places=6)
        self.assertEqual(active_frames(hashes, luma, flags, config).tolist(), [False, True, False, False, False, True])
        for frame in (blank, still):
            track = _track("x", [0] * 24)
            h, v, flag = compute_frame_descriptor(frame)
            mask = active_frames(np.repeat(h, 24), np.tile(v, (24, 1)), [flag] * 24, config)
            frozen = replace(track, seed_mask=mask, diverse_mask=mask)
            result, matches = locate_segments([frozen, replace(frozen, sample_id="y")])
            self.assertFalse(matches)
            self.assertEqual(result.slots[0]["reason_code"], "no_active_seeds")
            self.assertFalse(exhaustive_align_pair(track, replace(track, sample_id="y")))

    def test_spill_df_and_repetition(self):
        tracks = [_track(i, range(24)) for i in range(3)]
        single = retrieve_candidates(tracks)
        spilled = retrieve_candidates(tracks, VisualSegmentsConfig(max_memory_postings=3))
        self.assertEqual(single, spilled)
        self.assertEqual(len(single.candidates), 3)
        self.assertEqual(single.ledger.total_postings, 288)
        self.assertEqual(single.ledger.total_keys, 96)
        for config in (
            VisualSegmentsConfig(max_band_df=2),
            VisualSegmentsConfig(df_suppression_min_corpus=3, min_df_floor=2, max_band_df_ratio=0.1),
        ):
            suppressed = retrieve_candidates(tracks, config)
            self.assertEqual(suppressed.ledger.suppressed_postings, 288)
            self.assertEqual(suppressed.ledger.suppressed_seed_counts, [24] * 3)
            self.assertEqual(suppressed.ledger.suppression_ratio, 1)
            self.assertFalse(suppressed.candidates)
            for slot in suppressed.slots:
                self.assertEqual(
                    (slot["status"], slot["reason_code"]), ("insufficient_evidence", "all_seeds_suppressed")
                )
        tracks[2] = _track(2, [*range(10), *range(100, 114)])
        partial = retrieve_candidates(tracks, VisualSegmentsConfig(max_band_df=2))
        self.assertEqual(partial.ledger.suppressed_seed_counts, [10] * 3)
        self.assertEqual(len(partial.candidates), 1)
        repeat = retrieve_candidates(
            [_track(1, [0] * 24), _track(2, [0] * 24)], VisualSegmentsConfig(max_postings_per_slot_per_key=2)
        )
        self.assertEqual(repeat.ledger.repetition_drops, 2 * 22 * 4)
        self.assertFalse(repeat.candidates)

    def test_distinct_anchors_on_both_clocks_and_partial_bands(self):
        a, b = _track(0, range(24)), _track(1, range(24))
        hashes = b.hashes ^ np.uint64(1)
        r = retrieve_candidates([a, replace(b, hashes=hashes)], VisualSegmentsConfig(max_band_df=1))
        self.assertEqual(r.ledger.suppressed_postings, 24 * 2 * 3)
        self.assertEqual(r.ledger.suppressed_seed_counts, [0, 0])
        repeated = replace(a, hashes=np.repeat(a.hashes[0], 24))
        self.assertFalse(retrieve_candidates([repeated, b]).candidates)

    def test_caps_and_tie_breaking(self):
        tracks = [_track(i, range(24)) for i in range(3)]
        for config in (VisualSegmentsConfig(max_total_candidates=1), VisualSegmentsConfig(max_candidates_per_slot=1)):
            retrieval, matches = locate_segments(tracks, config)
            self.assertEqual(retrieval.truncated_pairs, 2)
            self.assertEqual([(s["slot_a"], s["slot_b"]) for s in matches], [(0, 1)])
            self.assertTrue(
                all(
                    (s["status"], s["reason_code"]) == ("incomplete", "candidate_limit_exceeded")
                    for s in retrieval.slots
                )
            )
            self.assertEqual(matches, locate_segments(tracks, config)[1])
            self.assertTrue(all(t.status == "indexed" for t in tracks))

    def test_shift_and_drift_on_actual_clocks(self):
        for speed in (0.95, 1, 1.05):
            a, b = _track("a", range(140)), _track("b", range(12, 132), speed)
            retrieval, segments = locate_segments([a, b])
            self.assertEqual(len(retrieval.candidates), 1)
            self.assertEqual(segments, [dict(slot_a=0, slot_b=1, **s) for s in exhaustive_align_pair(a, b)])
            (segment,) = segments
            self.assertEqual((segment["start_a_us"], segment["start_b_us"]), (3_000_000, 0))
            self.assertEqual(segment["support_frames"], 120)
            self.assertAlmostEqual(segment["estimated_speed_ratio"], 1 / speed, delta=0.001)

    def test_full_path_outranks_cleaner_suffix(self):
        a, b = _track("a", range(40)), _track("b", range(40))
        b.hashes[:20] ^= np.uint64(0xFF)
        # The shifted band's lower edge reaches the true diagonal after five seconds.
        full, clipped = (0, 0), (0, 1_400_000)
        (suffix,) = align_pair(a, b, [clipped])
        self.assertEqual((suffix["start_a_us"], suffix["support_frames"]), (5_000_000, 20))
        for clusters in ([clipped, full], [full, clipped]):
            (winner,) = align_pair(a, b, clusters)
            self.assertEqual(tuple(winner[k] for k in self.bench.KEYS), (0, 10_000_000, 0, 10_000_000))
            self.assertEqual(winner["support_frames"], 40)
            self.assertLess(winner["score"], suffix["score"])
            self.assertAlmostEqual(winner["score"], 0.96875, places=6)
            self.assertNotIn("dp_score", winner)

    def test_montage_disjoint_and_no_transitivity(self):
        a = _track("a", range(80))
        b = _track("b", [*range(48, 72), *range(200, 208), *range(4, 28)])
        matches = locate_segments([a, b])[1]
        self.assertEqual(
            sorted((s["start_a_us"], s["start_b_us"]) for s in matches), [(1_000_000, 8_000_000), (12_000_000, 0)]
        )
        tracks = [_track("left", range(4, 28)), b, _track("right", range(48, 72))]
        self.assertEqual({(s["slot_a"], s["slot_b"]) for s in locate_segments(tracks)[1]}, {(0, 1), (1, 2)})
        self.assertFalse(exhaustive_align_pair(tracks[0], tracks[2]))

    def test_gap_limit_loop_and_reordered_rejection(self):
        a = _track("a", range(24))
        reordered = _track("b", [i for start in (18, 12, 6, 0) for i in range(start, start + 6)])
        self.assertTrue(retrieve_candidates([a, reordered]).candidates)
        self.assertFalse(locate_segments([a, reordered])[1])
        self.assertFalse(exhaustive_align_pair(a, reordered))
        loop = _track("loop", [1, 2, 3] * 8)
        self.assertFalse(exhaustive_align_pair(loop, loop))
        broken = _track("b", [*range(10), *range(80, 84), *range(14, 24)])
        self.assertFalse(exhaustive_align_pair(a, broken))
        self.assertTrue(exhaustive_align_pair(a, _track("b", [*range(10), *range(11, 24)])))
        self.assertFalse(exhaustive_align_pair(a, _track("b", range(24), speed=1.25)))
        self.assertFalse(exhaustive_align_pair(a, replace(a, diverse_mask=np.zeros(24, bool))))

    def test_exact_duration_and_disjoint_same_offset(self):
        a, b = _track(1, range(16)), _track(2, range(16))
        (segment,) = locate_segments([a, b])[1]
        self.assertEqual(segment["support_duration_us"], 4_000_000)
        short = replace(b, duration_us=3_999_999)
        retrieval, results = locate_segments([a, short])
        self.assertEqual(retrieval.slots[1]["reason_code"], "too_short")
        self.assertFalse(results)
        a, b = _track(1, range(60)), _track(2, [*range(24), *range(100, 112), *range(36, 60)])
        found = locate_segments([a, b])[1]
        self.assertEqual(
            sorted((s["start_a_us"], s["end_a_us"]) for s in found), [(0, 6_000_000), (9_000_000, 15_000_000)]
        )

    def test_invalid_configuration(self):
        for override in (
            dict(offset_bin_us=0),
            dict(max_memory_postings=-1),
            dict(min_distinct_visual_states=0),
            dict(verify_frame_sim=1.1),
            dict(min_speed_ratio=1.5),
            dict(min_spatial_std=float("nan")),
        ):
            with self.assertRaises(VisualSegmentsInputError):
                VisualSegmentsConfig(**override)

    def test_abstentions_without_libav(self):
        path = self.root / "clock.mp4"
        spec = VideoSlotSpec(1, 0, str(path))
        self.assertEqual(decode_video_slot(spec).reason_code, "missing_file")
        path.touch()
        stream = SimpleNamespace(metadata={}, time_base=Fraction(1, 8), duration=None)

        def frame(pts):
            return SimpleNamespace(pts=pts, to_ndarray=lambda format: np.zeros((32, 32), np.uint8))

        for reason, times in (
            ("no_video_stream", []),
            ("missing_time_base", []),
            ("missing_pts", [0, None]),
            ("non_monotonic_pts", [0, 1, 1]),
            ("discontinuous_pts", [0, 17]),
            ("too_short", [2, 3]),
            ("decode_error", []),
        ):
            stream.time_base = None if reason == "missing_time_base" else Fraction(1, 8)
            streams = SimpleNamespace(video=[] if reason == "no_video_stream" else [stream])
            container = SimpleNamespace(streams=streams, decode=lambda s: map(frame, times))
            with patch("data_juicer.utils.visual_segments.frames._import_av") as decoder:
                decoder.return_value.open.return_value = nullcontext(container)
                track = decode_video_slot(spec)
            self.assertEqual((track.status, track.reason_code), ("abstained", reason))

    def test_fixture_cli_schema_and_atomic_publication(self):
        path, output = self.root / "input.jsonl", self.root / "evidence"
        save_descriptor_fixtures(path, [_track(i, range(25)) for i in range(2)])
        argv = ["locate", "--descriptor-fixtures", str(path), "--output-dir", str(output)]
        with patch.dict(sys.modules, {"av": None}):
            self.cli.main(argv)
            self.cli.main(["verify-sidecar", "--output-dir", str(output)])
        self.assertEqual(
            {p.name for p in output.iterdir()},
            {"manifest.json", "slots.jsonl", "segments.jsonl", "suppression_ledger.json"},
        )
        manifest = self.cli.verify_sidecar(output)
        self.assertEqual(manifest["schema_version"], "1.0.0")
        self.assertEqual(manifest["summary"]["segments"], 1)
        self.assertEqual(manifest["decoder"]["backend"], "descriptor_fixtures")
        before = (output / "manifest.json").read_bytes()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.cli.main(argv)
        self.assertEqual(before, (output / "manifest.json").read_bytes())
        segment_file = output / "segments.jsonl"
        segment = json.loads(segment_file.read_text())
        segment_file.write_text(json.dumps({**segment, "end_b_us": 0}))
        with self.assertRaises(VisualSegmentsInputError):
            self.cli.verify_sidecar(output)
        manifest["sha256"]["segments.jsonl"] = hashlib.sha256(segment_file.read_bytes()).hexdigest()
        (output / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(VisualSegmentsInputError):
            self.cli.verify_sidecar(output)
        with patch.object(self.cli, "verify_sidecar", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.cli.main(argv[:-1] + [str(self.root / "failed")])
        self.assertEqual(set(self.root.iterdir()), {path, output})

    def test_sidecar_reports_truncation_and_suppression(self):
        path = self.root / "tracks.jsonl"
        save_descriptor_fixtures(path, [_track(i, range(24)) for i in range(3)])
        for flag, status in (("--max-total-candidates", "incomplete"), ("--max-band-df", "insufficient_evidence")):
            output = self.root / status
            self.cli.main(["locate", "--descriptor-fixtures", str(path), "--output-dir", str(output), flag, "1"])
            manifest = self.cli.verify_sidecar(output)
            self.assertEqual(manifest["summary"]["slot_status_counts"], {status: 3})
            self.assertEqual(manifest["summary"]["truncated"], status == "incomplete")
            self.assertEqual(manifest["summary"]["segments"], int(status == "incomplete"))

    def test_benchmark_one_to_one_dual_clock_and_misses(self):
        truth = {(0, 1): [("resize_transcode", (0, 10, 10, 20))], (2, 3): [("speed_1.05x", (0, 10, 10, 20))]}
        guesses = {(0, 1): [(0, 10, 13, 20), (0, 10, 10, 20)], (2, 3): [(0, 10, 14, 20)], (4, 5): [(0, 10, 10, 20)]}
        metrics = self.bench.evaluate(guesses, truth, {(4, 5): "shared_title"})
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 3, 1))
        self.assertEqual(metrics["p95_boundary_error_s"], 0)
        self.assertEqual(metrics["hard_negatives"]["shared_title"]["fp_pairs"], 1)
        self.assertEqual(self.bench.evaluate({}, truth, {})["fn"], 2)

    def _video(self, name, frames, **kwargs):
        path = self.root / f"{name}.mp4"
        self.bench.encode(path, frames, **kwargs)
        return decode_video_slot(VideoSlotSpec(name, 0, str(path)))

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_fractional_pts_and_origin(self):
        import av

        for rate in (Fraction(24000, 1001), Fraction(30000, 1001)):
            frames = self.bench.motion(self.rng, 160)
            track = self._video("clock", frames, rate=rate, origin=48)
            with av.open(str(self.root / "clock.mp4")) as container:
                stream = container.streams.video[0]
                raw = [round(f.pts * Fraction(stream.time_base) * 1_000_000) for f in container.decode(stream)]
            self.assertGreater(track.origin_pts_us, 0)
            self.assertEqual(track.origin_pts_us, raw[0])
            expected = [
                min((v - raw[0] for v in raw), key=lambda v: abs(v - i * STEP_US)) for i in range(len(track.pts_us))
            ]
            self.assertEqual(track.pts_us.tolist(), expected)
            self.assertEqual(track.pts_us[0], 0)
            self.assertNotEqual(track.pts_us[1], STEP_US)
            self.assertLessEqual(abs(len(track.pts_us) - track.duration_us / STEP_US), 1)

    def test_clockwise_rotation_metadata_and_stream_matrix(self):
        frames = self.bench.motion(self.rng, 24)
        hashes, luma, _ = zip(*(compute_frame_descriptor(frame) for frame in frames))

        def decode(stream):
            for pts, gray in enumerate(frames):
                stored = np.rot90(gray, turns)
                yield SimpleNamespace(pts=pts, to_ndarray=lambda format, pixels=stored: pixels)

        for turns in (1, 2, 3):
            degrees = turns * 90
            for metadata, side_data in (({"rotate": str(degrees)}, {}), ({}, {"DISPLAYMATRIX": -float(degrees)})):
                with self.subTest(metadata=metadata, side_data=side_data):
                    stream = SimpleNamespace(
                        metadata=metadata, side_data=side_data, time_base=Fraction(1, 4), duration=24
                    )
                    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=decode)
                    with patch("data_juicer.utils.visual_segments.frames._import_av") as decoder:
                        decoder.return_value.open.return_value = nullcontext(container)
                        track = decode_video_slot(VideoSlotSpec("rotated", 0, __file__))
                    self.assertEqual(track.rotation_deg, degrees)
                    np.testing.assert_array_equal(track.hashes, hashes)
                    np.testing.assert_array_equal(track.luma, luma)

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_display_matrix(self):
        frames = self.bench.motion(self.rng, 56)
        upright = self._video("upright", frames)
        for turns, (x, y) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            path = self.root / "rotated.mp4"
            self.bench.encode(path, [np.rot90(f, turns).copy() for f in frames])
            # Set a real ISO BMFF v0 track header display matrix. PyAV 13's
            # MP4 muxer ignores stream.metadata["rotate"] on encode.
            data = bytearray(path.read_bytes())
            header = data.index(b"tkhd")
            self.assertEqual(data[header + 4], 0)
            struct.pack_into(">9i", data, header + 44, x << 16, y << 16, 0, -y << 16, x << 16, 0, 0, 0, 1 << 30)
            path.write_bytes(data)
            rotated = decode_video_slot(VideoSlotSpec("rotated", 0, str(path)))
            self.assertEqual(rotated.rotation_deg, turns * 90)
            self.assertGreater(np.mean(np.sum(upright.luma * rotated.luma, axis=1)), 0.99)
            self.assertEqual(len(locate_segments([upright, rotated])[1]), 1)

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_lossy_resize_and_speed(self):
        frames = self.bench.motion(self.rng, 96)
        source = self._video("source", frames)
        for rate in (8, Fraction(38, 5), Fraction(42, 5)):
            copy = self._video("copy", frames[16:80], rate=rate, resize=rate == 8)
            (segment,) = locate_segments([source, copy])[1]
            for key, expected in zip(self.bench.KEYS, (2e6, 10e6, 0, 64e6 / rate)):
                self.assertLessEqual(abs(segment[key] - expected), 375_000)
            if rate == 8:
                self.assertIn("visual_reencode", segment["transforms"])
            self.assertAlmostEqual(segment["estimated_speed_ratio"], float(8 / rate), delta=0.05)

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_spliced_montage(self):
        frames = self.bench.motion(self.rng, 128)
        source = self._video("source", frames)
        target = self._video("target", frames[72:120] + self.bench.motion(self.rng, 12) + frames[8:56])
        matches = sorted(locate_segments([source, target])[1], key=lambda s: s["start_a_us"])
        self.assertEqual(len(matches), 2)
        for segment, bounds in zip(matches, ((1, 7, 7.5, 13.5), (9, 15, 0, 6))):
            for key, expected in zip(self.bench.KEYS, bounds):
                self.assertLessEqual(abs(segment[key] - expected * 1e6), STEP_US)

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_blank_frozen_short_and_corrupt(self):
        for image in (np.zeros((120, 160), np.uint8), self.bench.motion(self.rng, 1)[0]):
            frozen = self._video("frozen", [image] * 48)
            self.assertEqual((frozen.status, frozen.reason_code), ("insufficient_evidence", "no_active_seeds"))
            self.assertFalse(np.any(frozen.seed_mask | frozen.diverse_mask))
        self.assertEqual(self._video("short", self.bench.motion(self.rng, 31)).reason_code, "too_short")
        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"invalid mp4")
        self.assertEqual(decode_video_slot(VideoSlotSpec(0, 0, str(corrupt))).reason_code, "decode_error")

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_real_cli_jsonl_and_parquet_read_only(self):
        frames = self.bench.motion(self.rng, 64)
        self._video("source", frames)
        self._video("target", frames[8:], resize=True)
        row = {"id": "source", "videos": ["source.mp4", "target.mp4", "missing.mp4"]}
        first, second = self.root / "rows.jsonl", self.root / "rows.parquet"
        first.write_text(json.dumps(row) + "\n")
        pq.write_table(pa.Table.from_pylist([row]), second)
        originals = {p: p.read_bytes() for p in self.root.iterdir()}
        for export in (first, second):
            output = self.root / ("out" + export.suffix)
            self.cli.main(["locate", "--input-paths", str(export), "--output-dir", str(output)])
            self.cli.main(["verify-sidecar", "--output-dir", str(output)])
            manifest = self.cli.verify_sidecar(output)
            self.assertEqual(manifest["decoder"]["backend"], "pyav")
            self.assertIn("libavcodec", manifest["decoder"]["ffmpeg_versions"])
            self.assertEqual(manifest["summary"]["slot_status_counts"], {"indexed": 2, "abstained": 1})
            self.assertEqual(manifest["summary"]["segments"], 1)
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)

    @unittest.skipUnless(_HAS_AV, "Real MP4 decoding requires PyAV")
    def test_repository_git_blob_smoke(self):
        result = self.bench.smoke()
        self.assertEqual((result["paths"], result["unique_blobs"]), (17, 13))
        self.assertEqual(result["all_pairs"], 78)
        self.assertGreater(result["statuses"]["indexed"], 0)


if __name__ == "__main__":
    unittest.main()
