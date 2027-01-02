"""Reproducible CPU benchmark for visual copy localization on real MP4 files."""

import argparse
import hashlib
import json
import math
import platform
import resource
import sys
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_juicer.utils.visual_segments import (
    STEP_US,
    VideoSlotSpec,
    decode_video_slot,
    decoder_provenance,
    exhaustive_align_pair,
    locate_segments,
)
from data_juicer.utils.visual_segments.frames import _import_av

TRANSFORMS = ("temporal_crop_shift", "resize_transcode", "speed_0.95x", "speed_1.05x", "spliced_montage")
FPS = 8
CLIP = 52
KEYS = ("start_a_us", "end_a_us", "start_b_us", "end_b_us")


def motion(rng, length, shot=16):
    """Translate a coarse mosaic, finer texture and independently moving foreground."""
    frames = []
    while len(frames) < length:
        base = rng.integers(30, 220, (10, 10)).repeat(12, axis=0).repeat(16, axis=1)
        texture = rng.integers(-25, 25, (30, 40)).repeat(4, axis=0).repeat(4, axis=1)
        image = (base + texture).astype(np.uint8)
        dx, dy = rng.choice([-2, -1, 1, 2], 2)
        x, y = rng.integers(0, 100, 2)
        for i in range(min(shot, length - len(frames))):
            frame = np.roll(image, (int(dy * i), int(dx * i)), (0, 1))
            col, row = (x + 3 * i) % 120, (y - 2 * i) % 100
            frame[row : row + 20, col : col + 40] = 240
            frame[row + 3 : row + 17, col + 3 : col + 37 : 4] = 12
            frames.append(frame)
    return frames


def encode(path, frames, rate=FPS, resize=False, origin=0):
    av = _import_av()
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264" if resize else "mpeg4", rate=rate)
        stream.width, stream.height = (128, 96) if resize else frames[0].shape[::-1]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        if resize:
            stream.options = {"preset": "ultrafast", "crf": "30"}
        else:
            stream.bit_rate = 320_000
        for index, gray in enumerate(frames):
            if resize:
                gray = np.asarray(Image.fromarray(gray).resize((128, 96), Image.Resampling.BILINEAR))
                gray = np.clip(gray.astype(np.float32) * 0.95 + 10, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(gray, format="gray")
            frame.pts = origin + index
            frame.time_base = 1 / Fraction(rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _schedule(sources, positives):
    # Reserve both ends of a source for each montage, then balance single excerpts.
    schedule = [[] for _ in range(sources)]
    labels = Counter(TRANSFORMS[i % 5] for i in range(positives))
    montages = min(labels[TRANSFORMS[-1]] // 2, sources)
    singles = [label for label in TRANSFORMS[:-1] for _ in range(labels[label])]
    singles += [TRANSFORMS[0]] * (labels[TRANSFORMS[-1]] - 2 * montages)
    for i in range(montages):
        schedule[i].extend([TRANSFORMS[-1]] * 2)
    for label in singles:
        min(schedule, key=len).append(label)
    return schedule


def make_corpus(root, seed, sources, positives, hard_negatives):
    """Build exact pair annotations in slot order. No filename parsing at evaluation."""
    rng = np.random.default_rng(seed)
    paths, truth, negative = [], defaultdict(list), {}

    def add(frames, **kwargs):
        idx = len(paths)
        path = root / f"{idx}.mp4"
        encode(path, frames, **kwargs)
        paths.append(path)
        return idx

    fingerprints = set()
    for labels in _schedule(sources, positives):
        # At four excerpts per source the closest two starts are 3.75 s apart.
        # Thus derived siblings can never share a full four seconds.
        length = max(144, CLIP + 30 * (len(labels) - 1))
        source = motion(rng, length)
        fingerprint = hashlib.sha256(b"".join(source)).digest()
        assert fingerprint not in fingerprints
        fingerprints.add(fingerprint)
        a = add(source)
        with _import_av().open(str(paths[a])) as container:
            decoded = [frame.to_ndarray(format="gray") for frame in container.decode(video=0)]
        assert len(decoded) == length
        starts = [round(x / 2) * 2 for x in np.linspace(0, length - CLIP, len(labels))]
        assert all(x + CLIP - y < 4 * FPS for x, y in zip(starts, starts[1:]))
        if TRANSFORMS[-1] in labels:
            # Reverse excerpt order to test independent local paths on both clocks.
            first, second = starts.pop(), starts.pop(0)
            assert first >= second + CLIP
            target = motion(rng, 8) + decoded[first : first + CLIP] + motion(rng, 12) + decoded[second : second + CLIP]
            b = add(target)
            for x, y in ((first, 8), (second, 8 + CLIP + 12)):
                truth[a, b].append((TRANSFORMS[-1], tuple(t * 125_000 for t in (x, x + CLIP, y, y + CLIP))))
            labels = labels[2:]
        rng.shuffle(labels)
        for label, start in zip(labels, starts, strict=True):
            prefix = int(rng.integers(3, 10)) * 2
            if prefix == start:
                prefix += 2
            rate = {"speed_0.95x": Fraction(38, 5), "speed_1.05x": Fraction(42, 5)}.get(label, FPS)
            target = motion(rng, prefix) + decoded[start : start + CLIP] + motion(rng, 10)
            b = add(target, rate=rate, resize=label == "resize_transcode")
            truth[a, b].append(
                (
                    label,
                    (
                        start * 125_000,
                        (start + CLIP) * 125_000,
                        round(prefix * 1_000_000 / rate),
                        round((prefix + CLIP) * 1_000_000 / rate),
                    ),
                )
            )
    sparse_size = len(paths)
    assert sum(map(len, truth.values())) == positives
    # Use fresh backgrounds for each title/static target, and four unique shots
    # per reversed pair. Neither family has a four-second moving copy.
    quota = math.ceil(hard_negatives / 3)
    group_size = math.ceil((1 + math.sqrt(1 + 8 * quota)) / 2) if quota else 0
    title = []
    for gray in motion(rng, 28):
        frame = Image.fromarray(gray)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((20, 46, 140, 74), fill=16)
        draw.text((80, 60), "Opening credits", anchor="mm", fill=240)
        title.append(np.asarray(frame))
    for label, intro in (("shared_title", title), ("static_frames", motion(rng, 1) * 48)):
        group = [add(intro + motion(rng, 36)) for _ in range(group_size)]
        for pair in combinations(group, 2):
            negative[pair] = label
    for _ in range(quota):
        shots = [motion(rng, 12) for _ in range(4)]
        a = add(sum(shots, []))
        b = add(sum(reversed(shots), []))
        negative[a, b] = "reordered_shots"
    assert len(negative) >= hard_negatives and not truth.keys() & negative.keys()
    return paths, truth, negative, sparse_size


def packet_hash(paths, tracks):
    groups = defaultdict(list)
    for idx, path in enumerate(paths):
        digest = hashlib.md5()
        with _import_av().open(str(path)) as container:
            for packet in container.demux():
                if packet.stream.type == "video":
                    digest.update(bytes(packet))
        groups[digest.digest()].append(idx)
    return {
        (a, b): [(0, tracks[a].duration_us, 0, tracks[b].duration_us)]
        for group in groups.values()
        for a, b in combinations(group, 2)
    }


def unordered_frames(tracks):
    """Use multiset intersection with no order, motion mask or DF filter."""
    postings = defaultdict(lambda: defaultdict(list))
    for i, track in enumerate(tracks):
        for pts, value in zip(track.pts_us, track.hashes):
            postings[int(value)][i].append(int(pts))
    shared = defaultdict(lambda: ([], []))
    for group in postings.values():
        for (a, left), (b, right) in combinations(group.items(), 2):
            count = min(len(left), len(right))
            shared[a, b][0].extend(left[:count])
            shared[a, b][1].extend(right[:count])
    return {
        (a, b): [
            (min(x), min(max(x) + STEP_US, tracks[a].duration_us), min(y), min(max(y) + STEP_US, tracks[b].duration_us))
        ]
        for (a, b), (x, y) in shared.items()
        if len(x) * STEP_US >= 4_000_000
    }


def _iou(x, y):
    return min(
        max(0, min(x[i + 1], y[i + 1]) - max(x[i], y[i])) / (max(x[i + 1], y[i + 1]) - min(x[i], y[i])) for i in (0, 2)
    )


def _metrics(tp, fp, fn, errors):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        p95_boundary_error_s=float(np.percentile(errors, 95)) / 1e6 if errors else None,
    )


def evaluate(predictions, truth, negative):
    """Score every prediction, even outside the annotated hard-negative pairs."""
    counts, errors = Counter(), defaultdict(list)
    failures = Counter()
    for pair in truth.keys() | predictions.keys():
        actual, guesses = truth.get(pair, []), predictions.get(pair, [])
        edges = sorted((-_iou(x, y), i, j) for i, (_, x) in enumerate(actual) for j, y in enumerate(guesses))
        matched, used = set(), set()
        for cost, i, j in edges:
            if cost > -0.7 or i in matched or j in used:
                continue
            matched.add(i)
            used.add(j)
            label, bounds = actual[i]
            errors[label].extend(abs(x - y) for x, y in zip(bounds, guesses[j]))
            counts[label, "tp"] += 1
        for i, (label, _) in enumerate(actual):
            if i not in matched:
                counts[label, "fn"] += 1
        counts[actual[0][0] if actual else "other", "fp"] += len(guesses) - len(used)
        if guesses and pair in negative:
            failures[negative[pair]] += 1
    overall = _metrics(
        *(sum(n for (_, name), n in counts.items() if name == key) for key in ("tp", "fp", "fn")),
        sum(errors.values(), []),
    )
    overall["per_transform"] = {
        label: _metrics(counts[label, "tp"], counts[label, "fp"], counts[label, "fn"], errors[label])
        for label in TRANSFORMS
    }
    overall["hard_negatives"] = {
        label: dict(pairs=n, fp_pairs=failures[label]) for label, n in Counter(negative.values()).items()
    }
    return overall


def _locate(tracks):
    retrieval, segments = locate_segments(tracks)
    predictions = defaultdict(list)
    for s in segments:
        predictions[s["slot_a"], s["slot_b"]].append(tuple(s[k] for k in KEYS))
    ledger = retrieval.ledger
    total = math.comb(len(tracks), 2)
    diagnostics = dict(
        slots=len(tracks),
        all_pairs=total,
        verified_pairs=len(retrieval.candidates),
        pair_reduction_ratio=1 - len(retrieval.candidates) / max(1, total),
        statuses=dict(Counter(t["status"] for t in retrieval.slots)),
        truncated_pairs=retrieval.truncated_pairs,
        effective_max_df=ledger.effective_max_df,
        total_keys=ledger.total_keys,
        suppressed_keys=ledger.suppressed_keys,
        total_postings=ledger.total_postings,
        suppressed_postings=ledger.suppressed_postings,
        suppression_ratio=ledger.suppression_ratio,
        emitted_seeds=sum(ledger.emitted_seed_counts),
        suppressed_seeds=sum(ledger.suppressed_seed_counts),
        repetition_drops=ledger.repetition_drops,
    )
    return predictions, diagnostics


def _exhaustive(tracks, truth, negative):
    subset = set()
    for label in TRANSFORMS:
        pair = next((pair for pair, items in truth.items() if items[0][0] == label), ())
        subset.update(pair)
    for label in sorted(set(negative.values())):
        subset.update(next(pair for pair in negative if negative[pair] == label))
    for idx in range(len(tracks)):
        if len(subset) == 25:
            break
        subset.add(idx)
    pairs = set(combinations(sorted(subset), 2))
    predictions = {}
    start = time.perf_counter()
    for a, b in sorted(pairs):
        matches = exhaustive_align_pair(tracks[a], tracks[b])
        predictions[a, b] = [tuple(s[k] for k in KEYS) for s in matches]
    elapsed = time.perf_counter() - start
    metrics = evaluate(
        predictions,
        {p: items for p, items in truth.items() if p in pairs},
        {p: label for p, label in negative.items() if p in pairs},
    )
    return dict(metrics, slots=len(subset), all_pairs=len(pairs), wall_s=elapsed)


def smoke():
    """Compute Git blob IDs from bytes, including in source archives without .git."""
    files = sorted((Path(__file__).resolve().parents[2] / "tests/ops/data").glob("*.mp4"))
    groups = {}
    for path in files:
        data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        groups.setdefault(blob, path)
    tracks = [decode_video_slot(VideoSlotSpec(i, 0, str(path))) for i, path in enumerate(groups.values())]
    matches, diagnostics = _locate(tracks)
    reasons = dict(Counter(t.reason_code for t in tracks if t.reason_code))
    return dict(paths=len(files), unique_blobs=len(groups), matched_pairs=len(matches), reasons=reasons, **diagnostics)


def run(args):
    start = time.perf_counter()
    result = dict(
        seed=args.seed,
        sources=args.sources,
        positives=args.positives,
        requested_hard_negatives=args.hard_negatives,
        environment=dict(
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            numpy=np.__version__,
            decoder=decoder_provenance(),
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        paths, truth, negative, sparse_size = make_corpus(
            Path(tmp), args.seed, args.sources, args.positives, args.hard_negatives
        )
        result.update(
            generation_s=time.perf_counter() - start, hard_negative_pairs=len(negative), positive_pairs=len(truth)
        )
        before = time.perf_counter()
        tracks = [decode_video_slot(VideoSlotSpec(i, 0, str(path))) for i, path in enumerate(paths)]
        result["decode_s"] = time.perf_counter() - before
        if any(t.status == "abstained" for t in tracks):
            result["abstentions"] = dict(Counter(t.reason_code for t in tracks if t.status == "abstained"))
        for name, method in (
            ("visual_segments", lambda: _locate(tracks)),
            ("sparse", lambda: _locate(tracks[:sparse_size])),
            ("packet_hash", lambda: (packet_hash(paths, tracks), {})),
            ("unordered_frames", lambda: (unordered_frames(tracks), {})),
        ):
            before = time.perf_counter()
            predictions, stats = method()
            elapsed = time.perf_counter() - before
            result[name] = dict(
                evaluate(predictions, truth, {} if name == "sparse" else negative), wall_s=elapsed, **stats
            )
        result["exhaustive_local_align"] = _exhaustive(tracks, truth, negative)
    result["smoke"] = smoke()
    result["wall_s"] = time.perf_counter() - start
    result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    ours = result["visual_segments"]
    result["gates"] = dict(
        precision=(ours["precision"] or 0) >= 0.98,
        recall=(ours["recall"] or 0) >= 0.90,
        boundary=ours["p95_boundary_error_s"] is not None and ours["p95_boundary_error_s"] <= 0.75,
        reduction=result["sparse"]["pair_reduction_ratio"] >= 0.95,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--sources", type=int, default=100)
    parser.add_argument("--positives", type=int, default=400)
    parser.add_argument("--hard-negatives", type=int, default=2000)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.sources < 1 or args.positives < 1 or args.hard_negatives < 0:
        parser.error("Expected positive sources and positives, and non-negative hard negatives")
    result = run(args)
    report = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    args.output_json.write_text(report + "\n", encoding="utf-8")
    print(report)
    if not all(result["gates"].values()):
        raise SystemExit("One or more acceptance gates failed")


if __name__ == "__main__":
    main()
