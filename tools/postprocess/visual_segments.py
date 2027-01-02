"""Locate cross-video visual copies and publish evidence without rewriting exports."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_juicer.utils.visual_segments import (
    STEP_US,
    VisualSegmentsConfig,
    VisualSegmentsDependencyError,
    VisualSegmentsInputError,
    decode_video_slot,
    decoder_provenance,
    load_descriptor_fixtures,
    load_video_slots_from_export,
    locate_segments,
)
from data_juicer.utils.visual_segments.frames import ABSTENTIONS, check_slot

SCHEMA_VERSION = "1.0.0"
_FILES = ("slots.jsonl", "segments.jsonl", "suppression_ledger.json")
_REASONS = {
    "abstained": ABSTENTIONS,
    "indexed": {None},
    "incomplete": {"candidate_limit_exceeded"},
    "insufficient_evidence": {"no_active_seeds", "all_seeds_suppressed"},
}


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _summary(slots, segments, pairs, truncated, ledger):
    total = len(slots) * (len(slots) - 1) // 2
    return dict(
        slots=len(slots),
        slot_status_counts=dict(Counter(slot["status"] for slot in slots)),
        segments=len(segments),
        all_pairs=total,
        verified_pairs=pairs,
        pair_reduction_ratio=1 - pairs / total if total else 0.0,
        truncated=bool(truncated),
        truncated_pairs=truncated,
        suppression={
            key: ledger[key]
            for key in ("effective_max_df", "suppressed_keys", "suppressed_postings", "suppression_ratio")
        },
    )


def write_sidecar(output_dir, retrieval, segments, config, provenance):
    """Publish to a new or empty directory with one same-filesystem rename."""
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise VisualSegmentsInputError("Choose a new or empty output directory")
    ledger = asdict(retrieval.ledger)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".visual-segments-") as directory:
        stage = Path(directory)
        _write(stage / "slots.jsonl", retrieval.slots)
        _write(stage / "segments.jsonl", segments)
        _write(stage / "suppression_ledger.json", [ledger])
        summary = _summary(retrieval.slots, segments, len(retrieval.candidates), retrieval.truncated_pairs, ledger)
        manifest = dict(
            schema_version=SCHEMA_VERSION,
            config=asdict(config),
            decoder=provenance,
            summary=summary,
            sha256={name: _digest(stage / name) for name in _FILES},
        )
        _write(stage / "manifest.tmp", [manifest])
        os.replace(stage / "manifest.tmp", stage / "manifest.json")
        verify_sidecar(stage)
        os.replace(stage, output)
    return manifest


def _require(condition):
    if not condition:
        raise VisualSegmentsInputError("Inconsistent visual segments sidecar")


def _verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    _require(manifest["schema_version"] == SCHEMA_VERSION)
    _require(manifest["sha256"] == {name: _digest(root / name) for name in _FILES})
    config = VisualSegmentsConfig(**manifest["config"])
    _require(asdict(config) == manifest["config"])
    decoder = manifest["decoder"]
    _require(decoder["backend"] in ("pyav", "descriptor_fixtures"))
    _require(decoder["step_us"] == STEP_US and decoder["sample_rate_hz"] == 4)
    if decoder["backend"] == "pyav":
        _require(all(decoder[key] for key in ("av_version", "ffmpeg_versions", "pixel_format", "resize_policy")))
    slots, segments = (
        [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()] for name in _FILES[:2]
    )
    ledger = json.loads((root / _FILES[2]).read_text(encoding="utf-8"))
    summary = manifest["summary"]
    pairs, truncated = summary["verified_pairs"], summary["truncated_pairs"]
    _require(summary == _summary(slots, segments, pairs, truncated, ledger))
    _require(type(pairs) is int and type(truncated) is int)
    _require(0 <= pairs <= pairs + truncated <= summary["all_pairs"] and pairs <= config.max_total_candidates)
    _require(bool(truncated) == any(t["status"] == "incomplete" for t in slots))
    seen = set()
    for slot in slots:
        check_slot(slot["sample_id"], slot["video_slot"], seen)
        _require(slot["reason_code"] in _REASONS[slot["status"]])
        active, suppressed = slot["active_seed_frames"], slot["suppressed_seed_count"]
        _require(
            all(
                type(slot[key]) is int
                for key in (
                    "active_seed_frames",
                    "suppressed_seed_count",
                    "sampled_frames",
                    "duration_us",
                    "origin_pts_us",
                    "rotation_deg",
                )
            )
        )
        _require(0 <= suppressed <= active <= slot["sampled_frames"])
        if slot["status"] != "abstained":
            _require(slot["duration_us"] >= config.min_segment_duration_us)
            _require((active == 0) == (slot["reason_code"] == "no_active_seeds"))
            _require((0 < active == suppressed) == (slot["reason_code"] == "all_seeds_suppressed"))
        _require(slot["suppressed_seed_ratio"] == suppressed / max(1, active))
        _require(slot["duration_us"] >= 0 and slot["rotation_deg"] in (0, 90, 180, 270))
    _require(0 <= ledger["suppressed_keys"] <= ledger["total_keys"])
    _require(0 <= ledger["suppressed_postings"] <= ledger["total_postings"])
    _require(0 <= ledger["repetition_drops"] <= ledger["total_postings"] - ledger["suppressed_postings"])
    _require(len(ledger["top_suppressed_keys"]) == min(10, ledger["suppressed_keys"]))
    for key in ledger["top_suppressed_keys"]:
        _require(0 <= key["band_id"] < 4 and 0 <= key["band_val"] < 65536)
        _require(ledger["effective_max_df"] < key["df"] <= key["postings"])
    _require(ledger["emitted_seed_counts"] == [t["active_seed_frames"] for t in slots])
    _require(ledger["suppressed_seed_counts"] == [t["suppressed_seed_count"] for t in slots])
    _require(ledger["total_postings"] == 4 * sum(ledger["emitted_seed_counts"]))
    _require(ledger["suppression_ratio"] == ledger["suppressed_postings"] / max(1, ledger["total_postings"]))
    intervals = {}
    for segment in segments:
        a, b = segment["slot_a"], segment["slot_b"]
        _require(type(a) is int and type(b) is int and 0 <= a < b < len(slots) and segment["status"] == "verified")
        spans = []
        for side, idx in (("a", a), ("b", b)):
            start, end = segment[f"start_{side}_us"], segment[f"end_{side}_us"]
            _require(slots[idx]["status"] in ("indexed", "incomplete"))
            _require(type(start) is int and type(end) is int and 0 <= start < end <= slots[idx]["duration_us"])
            prior = intervals.setdefault((a, b, side), [])
            _require(all(end <= x or start >= y for x, y in prior))
            prior.append((start, end))
            spans.append(end - start)
        _require(min(spans) == segment["support_duration_us"] >= config.min_segment_duration_us)
        _require(
            config.min_speed_ratio <= segment["estimated_speed_ratio"] == spans[1] / spans[0] <= config.max_speed_ratio
        )
        _require(
            config.min_segment_score <= segment["score"] <= 1 and segment["support_frames"] >= config.min_support_frames
        )
        _require(isinstance(segment["transforms"], list))
        _require(set(segment["transforms"]) <= {"temporal_shift", "speed_change", "visual_reencode"})
    _require(len(intervals) <= 2 * pairs)
    return manifest


def verify_sidecar(output_dir):
    """Check version, file integrity, slot references and dual-clock invariants."""
    try:
        return _verify(Path(output_dir))
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise VisualSegmentsInputError(f"Invalid visual segments sidecar: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    locate = commands.add_parser("locate")
    inputs = locate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-paths", nargs="+")
    inputs.add_argument("--descriptor-fixtures")
    locate.add_argument("--video-key", default="videos")
    locate.add_argument("--sample-id-key", default="id")
    locate.add_argument("--output-dir", required=True)
    for field in fields(VisualSegmentsConfig):
        locate.add_argument("--" + field.name.replace("_", "-"), type=field.type, default=field.default)
    commands.add_parser("verify-sidecar").add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-sidecar":
            manifest = verify_sidecar(args.output_dir)
        else:
            config = VisualSegmentsConfig(**{f.name: getattr(args, f.name) for f in fields(VisualSegmentsConfig)})
            if args.descriptor_fixtures:
                tracks = load_descriptor_fixtures(args.descriptor_fixtures)
                provenance = dict(backend="descriptor_fixtures", sample_rate_hz=4.0, step_us=STEP_US)
            else:
                specs = load_video_slots_from_export(
                    args.input_paths, video_key=args.video_key, sample_id_key=args.sample_id_key
                )
                provenance = decoder_provenance()
                tracks = [decode_video_slot(spec, config) for spec in specs]
            retrieval, segments = locate_segments(tracks, config)
            manifest = write_sidecar(args.output_dir, retrieval, segments, config, provenance)
    except (VisualSegmentsInputError, VisualSegmentsDependencyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
