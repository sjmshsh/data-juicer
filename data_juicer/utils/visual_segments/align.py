"""Local monotone alignment and direct, dual-clock visual evidence."""

from dataclasses import dataclass

import numpy as np

from .frames import STEP_US, VideoDescriptorTrack, VisualSegmentsConfig
from .postings import retrieve_candidates


def _similarities(a, b, i, lo, hi):
    xor = b.hashes[lo:hi] ^ a.hashes[i]
    hamming = np.fromiter((int(x).bit_count() for x in xor), dtype=float, count=hi - lo)
    cosine = np.clip(np.einsum("ij,j->i", b.luma[lo:hi], a.luma[i], dtype=np.float64), 0.0, 1.0)
    return (1.0 - hamming / 64 + cosine) * 0.5


@dataclass(slots=True)
class _Path:
    score: float
    start: tuple[int, int]
    gap_us: int
    # Linked diagonal steps avoid copying the entire traceback for every cell.
    tail: tuple


def _bounds(a, b, cluster, config):
    if cluster is None:
        return [(0, len(b.pts_us))] * len(a.pts_us)
    reference, offset = cluster
    expected = a.pts_us + offset
    width = config.band_base_half_width_us + np.abs(a.pts_us - reference) * config.max_slope_dev
    middle = b.pts_us.searchsorted(expected)
    first = np.maximum(b.pts_us.searchsorted(expected - width), middle - config.max_band_frames)
    last = np.minimum(b.pts_us.searchsorted(expected + width, side="right"), middle + config.max_band_frames + 1)
    return zip(first.tolist(), last.tolist())


def _peaks(a, b, cluster, config):
    """Smith-Waterman with rolling rows and bounded runs of unsupported time."""
    previous, peaks = {}, {}
    left, right = a.pts_us.tolist(), b.pts_us.tolist()
    for i, (lo, hi) in enumerate(_bounds(a, b, cluster, config)):
        current = {}
        scores = _similarities(a, b, i, lo, hi)
        for j, sim in enumerate(scores.tolist(), lo):
            diverse = a.diverse_mask[i] and b.diverse_mask[j]
            verified = diverse and sim >= config.verify_frame_sim
            dt_a = left[i] - left[i - 1] if i else 0
            dt_b = right[j] - right[j - 1] if j else 0
            diagonal = previous.get(j - 1)
            # Also charge time missing from the sampling grid on a diagonal step.
            missing = max(0, max(dt_a, dt_b) - STEP_US)
            if diagonal and diagonal.gap_us + missing > config.max_gap_us:
                diagonal = None
            gain = (sim if diverse else 0.0) - config.dp_match_threshold
            best = None
            if diagonal:
                score = diagonal.score + gain - missing * config.gap_penalty_per_sec / 1e6
                gap = 0 if verified else diagonal.gap_us + max(dt_a, dt_b)
                if score > 0 and gap <= config.max_gap_us:
                    best = _Path(score, diagonal.start, gap, (i, j, sim, verified, diagonal.tail))
            # Stable ties prefer diagonal, up, left, then a fresh start.
            for parent, dt in ((previous.get(j), dt_a), (current.get(j - 1), dt_b)):
                if parent and parent.gap_us + dt <= config.max_gap_us:
                    score = parent.score - config.gap_penalty_per_sec * dt / 1e6
                    if score > (best.score if best else 0) + 1e-9:
                        best = _Path(score, parent.start, parent.gap_us + dt, parent.tail)
            if verified and gain > (best.score if best else 0) + 1e-9:
                best = _Path(gain, (i, j), 0, (i, j, sim, True, None))
            if best is None:
                continue
            current[j] = best
            if verified and not best.gap_us:
                peak = peaks.get(best.start)
                if (
                    peak is None
                    or best.score > peak.score + 1e-9
                    or (abs(best.score - peak.score) <= 1e-9 and i + j > peak.tail[0] + peak.tail[1])
                ):
                    peaks[best.start] = best
        previous = current
    return peaks.values()


def _diverse(track, indices, minimum):
    """Reject loops of a few visual states, including slightly noisy repeats."""
    states = []
    for idx in indices:
        if all(
            int(track.hashes[idx] ^ track.hashes[other]).bit_count() > 5
            or np.dot(track.luma[idx], track.luma[other]) < 0.985
            for other in states
        ):
            states.append(idx)
            if len(states) >= minimum:
                return True
    return False


def _verify(a, b, path, config):
    i, j = path.start
    start_a, start_b = int(a.pts_us[i]), int(b.pts_us[j])
    end_a = min(a.duration_us, int(a.pts_us[path.tail[0]]) + STEP_US)
    end_b = min(b.duration_us, int(b.pts_us[path.tail[1]]) + STEP_US)
    span = min(end_a - start_a, end_b - start_b)
    if span < config.min_segment_duration_us:
        return None
    speed = (end_b - start_b) / (end_a - start_a)
    if not config.min_speed_ratio <= speed <= config.max_speed_ratio:
        return None
    left, right, scores = [], [], []
    step = path.tail
    while step:
        i, j, sim, verified, step = step
        scores.append(sim)
        if verified:
            left.append(i)
            right.append(j)
    score = sum(scores) / len(scores)
    if len(left) < config.min_support_frames or score < config.min_segment_score:
        return None
    if not all(_diverse(t, indices, config.min_distinct_visual_states) for t, indices in ((a, left), (b, right))):
        return None
    transforms = []
    if abs(start_b - start_a) >= STEP_US:
        transforms.append("temporal_shift")
    if abs(speed - 1) >= 0.025:
        transforms.append("speed_change")
    if any(a.hashes[i] != b.hashes[j] for i, j in zip(left, right)):
        transforms.append("visual_reencode")
    return dict(
        start_a_us=start_a,
        end_a_us=end_a,
        start_b_us=start_b,
        end_b_us=end_b,
        score=score,
        support_frames=len(left),
        support_duration_us=span,
        estimated_speed_ratio=speed,
        transforms=transforms,
        status="verified",
    )


def _overlap(x, y):
    return any(
        x[f"start_{side}_us"] < y[f"end_{side}_us"] and y[f"start_{side}_us"] < x[f"end_{side}_us"]
        for side in ("a", "b")
    )


def align_pair(a: VideoDescriptorTrack, b: VideoDescriptorTrack, clusters, config=VisualSegmentsConfig()):
    """Find disjoint segments, with a strict exclusion interval on each clock."""
    if a.status != "indexed" or b.status != "indexed":
        return []
    intervals = []
    for cluster in clusters:
        for path in _peaks(a, b, cluster, config):
            segment = _verify(a, b, path, config)
            if segment:
                # Keep cumulative evidence internal. A cleaner suffix can have a higher mean.
                rank = (
                    -path.score,
                    -segment["support_frames"],
                    -segment["score"],
                    segment["start_a_us"],
                    segment["start_b_us"],
                )
                intervals.append((rank, segment))
    selected = []
    for _, segment in sorted(intervals, key=lambda item: item[0]):
        if not any(_overlap(segment, previous) for previous in selected):
            selected.append(segment)
    return selected


def exhaustive_align_pair(track_a, track_b, config=VisualSegmentsConfig()):
    """Small-corpus reference using the entire DP grid without retrieving anchors."""
    return align_pair(track_a, track_b, [None], config)


def locate_segments(tracks, config=VisualSegmentsConfig()):
    """Return retrieval diagnostics and direct evidence, without modifying tracks."""
    tracks = list(tracks)
    retrieval = retrieve_candidates(tracks, config)
    segments = []
    for pair in retrieval.candidates:
        a, b = pair.slot_a, pair.slot_b
        for segment in align_pair(tracks[a], tracks[b], pair.clusters, config):
            segments.append(dict(slot_a=a, slot_b=b, **segment))
    return retrieval, segments
