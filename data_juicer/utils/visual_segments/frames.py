"""Ordered export loading, exact video clocks and offline descriptor tracks."""

import json
import math
from dataclasses import dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

STEP_US = 250_000
CLOCK_ERRORS = {"missing_pts", "missing_time_base", "non_monotonic_pts", "discontinuous_pts"}
ABSTENTIONS = CLOCK_ERRORS | {"missing_file", "decode_error", "no_video_stream", "too_short"}


class VisualSegmentsInputError(ValueError):
    """An export, fixture or configuration violates the input contract."""


class VisualSegmentsDependencyError(ImportError):
    """The optional decoder is unavailable."""


@dataclass(frozen=True)
class VisualSegmentsConfig:
    max_pts_gap_us: int = 2_000_000
    min_segment_duration_us: int = 4_000_000
    min_spatial_std: float = 6.0
    min_temporal_luma_delta: float = 0.07
    static_hamming_threshold: int = 6
    static_run_frames: int = 3
    max_memory_postings: int = 500_000
    max_band_df: int = 32
    max_band_df_ratio: float = 0.04
    min_df_floor: int = 4
    df_suppression_min_corpus: int = 20
    max_postings_per_slot_per_key: int = 8
    offset_bin_us: int = 750_000
    min_anchor_count: int = 3
    min_anchor_span_us: int = 1_000_000
    max_candidates_per_slot: int = 100
    max_total_candidates: int = 100_000
    band_base_half_width_us: int = 1_000_000
    max_slope_dev: float = 0.08
    max_band_frames: int = 48
    max_gap_us: int = 750_000
    gap_penalty_per_sec: float = 0.55
    dp_match_threshold: float = 0.75
    verify_frame_sim: float = 0.80
    min_segment_score: float = 0.85
    min_speed_ratio: float = 0.90
    max_speed_ratio: float = 1.11
    min_support_frames: int = 12
    min_distinct_visual_states: int = 8

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, field.type) or not math.isfinite(value) or value < 0:
                raise VisualSegmentsInputError(f"Invalid value for {field.name}")
        if (
            min(
                self.offset_bin_us,
                self.max_memory_postings,
                self.max_postings_per_slot_per_key,
                self.min_segment_duration_us,
                self.min_anchor_count,
                self.min_support_frames,
                self.min_distinct_visual_states,
                self.max_band_frames,
            )
            == 0
        ):
            raise VisualSegmentsInputError("Durations, buffer sizes and minimum counts must be positive")
        if self.static_run_frames < 2 or self.min_speed_ratio <= 0 or self.min_speed_ratio > self.max_speed_ratio:
            raise VisualSegmentsInputError("Invalid static run length or speed bounds")
        if max(self.max_band_df_ratio, self.dp_match_threshold, self.verify_frame_sim, self.min_segment_score) > 1:
            raise VisualSegmentsInputError("DF ratio and similarity thresholds cannot exceed 1")


@dataclass(frozen=True)
class VideoSlotSpec:
    sample_id: str | int
    video_slot: int
    path: str


@dataclass(frozen=True)
class VideoDescriptorTrack:
    sample_id: str | int
    video_slot: int
    duration_us: int
    pts_us: np.ndarray
    hashes: np.ndarray
    luma: np.ndarray
    seed_mask: np.ndarray
    diverse_mask: np.ndarray
    origin_pts_us: int = 0
    rotation_deg: int = 0
    status: str = "indexed"
    reason_code: str | None = None


class DecoderProvenance(TypedDict):
    backend: str
    av_version: str
    ffmpeg_versions: dict[str, str]
    pixel_format: str
    resize_policy: str
    sample_rate_hz: float
    step_us: int


def _import_av():
    try:
        import av
    except ImportError as exc:
        raise VisualSegmentsDependencyError("Install av==13.1.0 for video decoding or use descriptor fixtures") from exc
    return av


def decoder_provenance() -> DecoderProvenance:
    av = _import_av()
    return DecoderProvenance(
        backend="pyav",
        av_version=av.__version__,
        ffmpeg_versions={name: ".".join(map(str, version)) for name, version in av.library_versions.items()},
        pixel_format="gray8",
        resize_policy="pil_bilinear_32x32_box_8x8",
        sample_rate_hz=4.0,
        step_us=STEP_US,
    )


def _rows(path):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise VisualSegmentsInputError("Invalid JSONL record") from exc
                if not isinstance(row, dict):
                    raise VisualSegmentsInputError("Expected a JSON object per row")
                yield row
    else:
        raise VisualSegmentsInputError("Expected a JSONL or Parquet file")


def check_slot(sample_id, video_slot, seen):
    if type(sample_id) not in (int, str) or (isinstance(sample_id, str) and not sample_id.strip()):
        raise VisualSegmentsInputError("Expected a non-empty string or integer sample ID")
    if type(video_slot) is not int or video_slot < 0:
        raise VisualSegmentsInputError("Expected a non-negative integer video slot")
    key = sample_id, video_slot
    if key in seen:
        raise VisualSegmentsInputError("Duplicate (sample_id, video_slot)")
    seen.add(key)


def load_video_slots_from_export(input_paths, *, video_key="videos", sample_id_key="id"):
    """Resolve relative video paths against each export, preserving row and slot order."""
    slots, seen = [], set()
    for file_idx, filename in enumerate(input_paths):
        path = Path(filename)
        for row_idx, row in enumerate(_rows(path)):
            sample_id = row.get(sample_id_key, f"file{file_idx}:row{row_idx}")
            videos = row.get(video_key)
            if isinstance(videos, str):
                videos = [videos]
            if not isinstance(videos, list) or not videos:
                raise VisualSegmentsInputError("Expected a video path or a non-empty list of paths")
            for slot, video in enumerate(videos):
                check_slot(sample_id, slot, seen)
                if not isinstance(video, str) or not video.strip() or "\0" in video:
                    raise VisualSegmentsInputError("Invalid video path")
                slots.append(VideoSlotSpec(sample_id, slot, str(path.parent / video)))
    return slots


def validate_tracks(tracks):
    """Validate direct and deserialized tracks before generating any postings."""
    seen = set()
    for t in tracks:
        if not isinstance(t, VideoDescriptorTrack) or not all(
            isinstance(v, np.ndarray) for v in (t.pts_us, t.hashes, t.luma, t.seed_mask, t.diverse_mask)
        ):
            raise VisualSegmentsInputError("Expected a descriptor track with NumPy arrays")
        check_slot(t.sample_id, t.video_slot, seen)
        n = t.pts_us.size
        if (
            type(t.duration_us) is not int
            or t.duration_us < 0
            or type(t.origin_pts_us) is not int
            or type(t.rotation_deg) is not int
            or t.rotation_deg not in (0, 90, 180, 270)
            or t.pts_us.shape != (n,)
            or t.pts_us.dtype != np.int64
            or t.hashes.shape != (n,)
            or t.hashes.dtype != np.uint64
            or t.luma.shape != (n, 64)
            or t.luma.dtype != np.float32
            or not np.isfinite(t.luma).all()
            or any(mask.shape != (n,) or mask.dtype != bool for mask in (t.seed_mask, t.diverse_mask))
        ):
            raise VisualSegmentsInputError("Invalid descriptor dimensions, values or metadata")
        if n and (t.pts_us[0] != 0 or np.any(np.diff(t.pts_us) <= 0) or t.pts_us[-1] >= t.duration_us):
            raise VisualSegmentsInputError("Invalid normalized descriptor clock")
        if not isinstance(t.status, str) or not (t.reason_code is None or isinstance(t.reason_code, str)):
            raise VisualSegmentsInputError("Invalid descriptor status type")
        if (t.status, t.reason_code) not in {("indexed", None), ("insufficient_evidence", "no_active_seeds")} and not (
            t.status == "abstained" and t.reason_code in ABSTENTIONS
        ):
            raise VisualSegmentsInputError("Invalid descriptor status")
        if t.status == "insufficient_evidence" and t.seed_mask.any():
            raise VisualSegmentsInputError("Inconsistent seed mask")


def save_descriptor_fixtures(path, tracks):
    """Write portable JSONL with integer hashes and no source video paths."""
    tracks = list(tracks)
    validate_tracks(tracks)
    with Path(path).open("w", encoding="utf-8") as handle:
        for track in tracks:
            record = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(track).items()}
            handle.write(json.dumps(record, allow_nan=False) + "\n")


def load_descriptor_fixtures(path):
    tracks = []
    for record in _rows(Path(path)):
        try:
            for key, dtype in (
                ("pts_us", np.int64),
                ("hashes", np.uint64),
                ("seed_mask", bool),
                ("diverse_mask", bool),
            ):
                if not isinstance(record[key], list) or any(
                    type(x) is not (bool if dtype is bool else int) for x in record[key]
                ):
                    raise ValueError(key)
                record[key] = np.asarray(record[key], dtype=dtype)
            record["luma"] = np.asarray(record["luma"], dtype=np.float32)
            if record["luma"].shape == (0,):
                record["luma"] = np.empty((0, 64), np.float32)
            tracks.append(VideoDescriptorTrack(**record))
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise VisualSegmentsInputError("Invalid descriptor fixture") from exc
    validate_tracks(tracks)
    return tracks


def compute_frame_descriptor(gray, config=VisualSegmentsConfig()):
    """Return spatially interleaved gradient bits, normalized luma and a blank flag."""
    image = Image.fromarray(gray).resize((32, 32), Image.Resampling.BILINEAR)
    blocks = np.asarray(image, dtype=np.float32).reshape(8, 4, 8, 4).mean(axis=(1, 3)).ravel()
    blocks -= blocks.mean()
    norm = float(np.linalg.norm(blocks))
    if not norm or norm < 8 * config.min_spatial_std:
        return np.uint64(0), np.zeros(64, np.float32), True

    horizontal = np.asarray(image.resize((9, 4), Image.Resampling.BILINEAR))
    vertical = np.asarray(image.resize((4, 9), Image.Resampling.BILINEAR)).T
    # Each band has two gradients in every row and column of the pooled grids.
    bits = np.stack((horizontal[:, 1:] > horizontal[:, :-1], vertical[:, 1:] > vertical[:, :-1]))
    packed = np.packbits(bits.reshape(16, 4).T, bitorder="little")
    return packed.view("<u8")[0], blocks / norm, False


def active_frames(hashes, luma, blank, config):
    """Remove entire frozen runs, including the first frame of each plateau."""
    active = ~np.asarray(blank, dtype=bool)
    start = 0
    for i in range(1, len(active) + 1):
        if (
            i < len(active)
            and active[i]
            and active[i - 1]
            and int(hashes[i] ^ hashes[i - 1]).bit_count() <= config.static_hamming_threshold
            and np.linalg.norm(luma[i] - luma[i - 1]) < config.min_temporal_luma_delta
        ):
            continue
        if i - start >= config.static_run_frames:
            active[start:i] = False
        start = i
    return active


def _rotation(stream, frame):
    """Return clockwise display degrees, giving the frame matrix precedence."""
    cw_angle = float(stream.metadata.get("rotate", 0))
    for obj in (stream, frame):
        data = getattr(obj, "side_data", ())
        if isinstance(data, dict):
            # PyAV reports the stream matrix angle counterclockwise.
            if "DISPLAYMATRIX" in data:
                cw_angle = -float(data["DISPLAYMATRIX"])
        else:
            for entry in data:
                if entry.type.name == "DISPLAYMATRIX":
                    a, b = np.frombuffer(entry, dtype=np.int32, count=2)
                    cw_angle = math.degrees(math.atan2(float(b), float(a)))
    degrees = round(cw_angle) % 360
    if degrees % 90:
        raise ValueError("Unsupported display rotation")
    return degrees


def decode_video_slot(slot, config=VisualSegmentsConfig()):
    """Sample the nearest actual frame in each 250 ms cell, checking *all* decoded PTS."""
    times, descriptors = [], []
    origin = rotation = duration = 0

    def finish(reason=None):
        hashes = np.asarray([d[0] for d in descriptors], dtype=np.uint64)
        luma = np.asarray([d[1] for d in descriptors], dtype=np.float32).reshape(-1, 64)
        active = active_frames(hashes, luma, [d[2] for d in descriptors], config)
        status = "abstained" if reason else "indexed"
        if not reason and not active.any():
            status, reason = "insufficient_evidence", "no_active_seeds"
        return VideoDescriptorTrack(
            slot.sample_id,
            slot.video_slot,
            duration,
            np.asarray(times, dtype=np.int64),
            hashes,
            luma,
            active,
            active.copy(),
            origin,
            rotation,
            status,
            reason,
        )

    if not Path(slot.path).is_file():
        return finish("missing_file")
    av = _import_av()
    try:
        with av.open(slot.path, mode="r") as container:
            if not container.streams.video:
                return finish("no_video_stream")
            stream = container.streams.video[0]
            if not stream.time_base or stream.time_base < 0:
                return finish("missing_time_base")
            tick = Fraction(stream.time_base) * 1_000_000
            previous = pending = None
            cell = -1

            def sample():
                pts, frame = pending
                gray = frame.to_ndarray(format="gray")
                descriptors.append(compute_frame_descriptor(np.rot90(gray, -(rotation // 90)), config))
                times.append(pts)

            for frame in container.decode(stream):
                if frame.pts is None:
                    return finish("missing_pts")
                raw = round(frame.pts * tick)
                if previous is None:
                    origin, rotation = raw, _rotation(stream, frame)
                    delta = 1
                else:
                    delta = raw - previous
                    if delta <= 0:
                        return finish("non_monotonic_pts")
                    if delta > config.max_pts_gap_us:
                        return finish("discontinuous_pts")
                previous = raw
                pts = raw - origin
                duration = pts + delta
                target = (pts + STEP_US // 2) // STEP_US
                if target != cell:
                    if pending is not None:
                        sample()
                    cell, pending = target, (pts, frame)
                elif abs(pts - cell * STEP_US) < abs(pending[0] - cell * STEP_US):
                    pending = pts, frame
            if pending is None:
                return finish("decode_error")
            if stream.duration:
                declared = round(stream.duration * tick)
                if 0 < declared - (previous - origin) <= config.max_pts_gap_us:
                    duration = declared
            # The last cell may round up to the exclusive video end or beyond.
            if cell * STEP_US < duration:
                sample()
    except (OSError, ValueError, RuntimeError, OverflowError, av.error.FFmpegError):
        return finish("decode_error")
    return finish("too_short" if duration < config.min_segment_duration_us else None)
