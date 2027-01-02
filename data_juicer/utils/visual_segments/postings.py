"""External sorts for band postings and temporal votes, with auditable retrieval limits."""

import heapq
import json
import sqlite3
import tempfile
from dataclasses import dataclass
from itertools import combinations, count, groupby, product
from operator import itemgetter
from pathlib import Path
from struct import Struct

import numpy as np

from .frames import VisualSegmentsConfig, validate_tracks

_POSTING = Struct("<BHIIq")
_VOTE = Struct("<IIqII")
_FAN_IN = 32


@dataclass(frozen=True)
class Candidate:
    slot_a: int
    slot_b: int
    # Each cluster supplies a reference time on A and an expected B minus A offset.
    clusters: list[tuple[int, int]]


@dataclass
class SuppressionLedger:
    effective_max_df: int
    emitted_seed_counts: list[int]
    suppressed_seed_counts: list[int]
    top_suppressed_keys: list[dict]
    total_keys: int = 0
    suppressed_keys: int = 0
    total_postings: int = 0
    suppressed_postings: int = 0
    suppression_ratio: float = 0.0
    repetition_drops: int = 0


@dataclass
class Retrieval:
    candidates: list[Candidate]
    slots: list[dict]
    ledger: SuppressionLedger
    truncated_pairs: int


def _read(path, record):
    with path.open("rb") as handle:
        while chunk := handle.read(record.size * 512):
            yield from record.iter_unpack(chunk)


def _external_sort(records, record, directory, limit):
    """Merge in bounded fan-in passes even for a one-record run budget."""
    directory.mkdir()

    def spill(rows):
        path = directory / str(next(serial))
        with path.open("wb") as handle:
            for row in rows:
                handle.write(record.pack(*row))
        return path

    def merge(paths):
        return heapq.merge(*(_read(path, record) for path in paths))

    serial = count()
    paths, buffer = [], []
    for row in records:
        buffer.append(row)
        if len(buffer) == limit:
            buffer.sort()
            paths.append(spill(buffer))
            buffer.clear()
    if buffer:
        buffer.sort()
        paths.append(spill(buffer))
        buffer.clear()
    while len(paths) > _FAN_IN:
        merged = []
        for i in range(0, len(paths), _FAN_IN):
            batch = paths[i : i + _FAN_IN]
            merged.append(spill(merge(batch)))
            for path in batch:
                path.unlink()
        paths = merged
    yield from merge(paths)


def _bands(value):
    for band in range(4):
        yield band, (int(value) >> (16 * band)) & 0xFFFF


def _postings(tracks, active):
    for slot in active:
        track = tracks[slot]
        for frame in np.flatnonzero(track.seed_mask):
            for band, value in _bands(track.hashes[frame]):
                yield band, value, slot, int(frame), int(track.pts_us[frame])


def _votes(postings, ledger, suppressed, config):
    """Count every posting, but keep only bounded lists for possible expansion."""
    for key, rows in groupby(postings, itemgetter(0, 1)):
        ledger.total_keys += 1
        groups = []
        count = df = 0
        for slot, frames in groupby(rows, itemgetter(2)):
            df += 1
            samples = []
            for _, _, _, frame, pts in frames:
                count += 1
                if df <= ledger.effective_max_df and len(samples) < config.max_postings_per_slot_per_key:
                    samples.append((frame, pts))
            if samples:
                groups.append((slot, samples))
        ledger.total_postings += count
        if df > ledger.effective_max_df:
            suppressed.add(key)
            ledger.suppressed_keys += 1
            ledger.suppressed_postings += count
            top = ledger.top_suppressed_keys
            top.append(dict(band_id=key[0], band_val=key[1], df=df, postings=count))
            top.sort(key=lambda k: (-k["df"], -k["postings"], k["band_id"], k["band_val"]))
            del top[10:]
            continue
        ledger.repetition_drops += count - sum(len(samples) for _, samples in groups)
        for (a, left), (b, right) in combinations(groups, 2):
            for (i, ta), (j, tb) in product(left, right):
                yield a, b, round((tb - ta) / config.offset_bin_us), i, j


def _windows(rows, left, right):
    """Merge sorted votes in a sliding three-bin window on a single pair."""
    bins = {}
    for offset, group in groupby(rows, itemgetter(2)):
        # No later vote can touch a center more than one bin behind us.
        for center in list(bins):
            if center < offset - 1:
                yield center, bins.pop(center)
        for _, _, _, i, j in group:
            for center in range(offset - 1, offset + 2):
                if center not in bins:
                    bins[center] = [set(), set(), 0, 0]
                bucket = bins[center]
                bucket[0].add(i)
                bucket[1].add(j)
                bucket[2] += int(right[j] - left[i])
                bucket[3] += 1
    yield from bins.items()


def _clusters(rows, left, right, config):
    """Repeated band hits cannot inflate the distinct support on either clock."""
    viable = []
    for center, (a, b, total, hits) in _windows(rows, left, right):
        support = min(len(a), len(b))
        if support < config.min_anchor_count:
            continue
        start, end = int(left[min(a)]), int(left[max(a)])
        span = min(end - start, int(right[max(b)] - right[min(b)]))
        if span >= config.min_anchor_span_us:
            viable.append((-support, -span, center, (start + end) // 2, round(total / hits)))
    if not viable:
        return None
    viable.sort()
    clusters, covered = [], set()
    for _, _, _, reference, offset in viable:
        center = round(offset / config.offset_bin_us)
        if center not in covered:
            clusters.append((reference, offset))
            covered.update(range(center - 1, center + 2))
    return viable[0][0], viable[0][1], clusters


def _ranked_candidates(votes, tracks, config, directory):
    # Rank on disk so a global cap still selects the strongest pairs when
    # higher-ranked neighbors have exhausted their individual budgets.
    db = sqlite3.connect(directory / "pairs.db")
    try:
        db.execute("CREATE TABLE pairs (support INTEGER, span INTEGER, a INTEGER, b INTEGER, clusters TEXT)")
        for (a, b), rows in groupby(votes, itemgetter(0, 1)):
            result = _clusters(rows, tracks[a].pts_us, tracks[b].pts_us, config)
            if result:
                support, span, clusters = result
                db.execute("INSERT INTO pairs VALUES (?, ?, ?, ?, ?)", (support, span, a, b, json.dumps(clusters)))
        for a, b, clusters in db.execute("SELECT a,b,clusters FROM pairs ORDER BY support,span,a,b"):
            yield Candidate(a, b, [tuple(cluster) for cluster in json.loads(clusters)])
    finally:
        db.close()


def retrieve_candidates(tracks, config=VisualSegmentsConfig()):
    """Produce canonical candidate pairs plus one coverage record per input slot."""
    tracks = list(tracks)
    validate_tracks(tracks)
    active = {
        i: int(t.seed_mask.sum())
        for i, t in enumerate(tracks)
        if t.status == "indexed" and t.duration_us >= config.min_segment_duration_us and t.seed_mask.any()
    }
    threshold = config.max_band_df
    if len(active) >= config.df_suppression_min_corpus:
        threshold = min(threshold, max(config.min_df_floor, int(config.max_band_df_ratio * len(active))))
    emitted = [active.get(i, 0) for i in range(len(tracks))]
    ledger = SuppressionLedger(threshold, emitted, [0] * len(tracks), [])
    suppressed, incomplete = set(), set()
    counts, candidates, dropped = [0] * len(tracks), [], 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        postings = _external_sort(_postings(tracks, active), _POSTING, root / "postings", config.max_memory_postings)
        votes = _external_sort(
            _votes(postings, ledger, suppressed, config), _VOTE, root / "votes", config.max_memory_postings
        )
        for candidate in _ranked_candidates(votes, tracks, config, root):
            a, b = candidate.slot_a, candidate.slot_b
            if (
                len(candidates) >= config.max_total_candidates
                or max(counts[a], counts[b]) >= config.max_candidates_per_slot
            ):
                incomplete.update((a, b))
                dropped += 1
                continue
            candidates.append(candidate)
            counts[a] += 1
            counts[b] += 1

    ledger.suppression_ratio = ledger.suppressed_postings / max(1, ledger.total_postings)
    slots = []
    for i, track in enumerate(tracks):
        status, reason = track.status, track.reason_code
        if status == "indexed" and track.duration_us < config.min_segment_duration_us:
            status, reason = "abstained", "too_short"
        elif status == "indexed" and not emitted[i]:
            status, reason = "insufficient_evidence", "no_active_seeds"
        if emitted[i]:
            # Count a frame only when all four keys were suppressed, independently of repetition caps.
            ledger.suppressed_seed_counts[i] = sum(
                all(k in suppressed for k in _bands(h)) for h in track.hashes[track.seed_mask]
            )
            if ledger.suppressed_seed_counts[i] == emitted[i]:
                status, reason = "insufficient_evidence", "all_seeds_suppressed"
            elif i in incomplete:
                status, reason = "incomplete", "candidate_limit_exceeded"
        slots.append(
            dict(
                sample_id=track.sample_id,
                video_slot=track.video_slot,
                status=status,
                reason_code=reason,
                duration_us=track.duration_us,
                sampled_frames=len(track.pts_us),
                active_seed_frames=emitted[i],
                suppressed_seed_count=ledger.suppressed_seed_counts[i],
                suppressed_seed_ratio=ledger.suppressed_seed_counts[i] / max(1, emitted[i]),
                rotation_deg=track.rotation_deg,
                origin_pts_us=track.origin_pts_us,
            )
        )
    return Retrieval(candidates, slots, ledger, dropped)
