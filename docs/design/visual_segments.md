# Cross-video visual copy localization

Use this CPU postprocessor to find where two videos reuse the same moving footage. It reads ordered Data-Juicer exports and produces a separate evidence directory. It never edits dataset rows, deletes media, groups samples by transitive closure, or chooses a copy to keep. A match between A and B and another between B and C say nothing about A and C.

## Run locally

Install the Data-Juicer core dependencies. Real video decoding also needs `av==13.1.0`. From the repository root, run the following commands with a new or empty destination.

```sh
python tools/postprocess/visual_segments.py locate \
  --input-paths part-0.jsonl part-1.parquet --output-dir evidence
python tools/postprocess/visual_segments.py verify-sidecar --output-dir evidence
```

Each export row must contain a nonempty string path or a nonempty list of paths in `videos`. Relative paths resolve against the containing export. The slot number starts at zero within each row. IDs are nonempty strings or integers in `id`. A missing ID becomes `file{file_idx}:row{row_idx}` with zero-based indices in input order. Use `--video-key` and `--sample-id-key` for other column names. Malformed rows and duplicate `(sample_id, video_slot)` keys fail the run before decoding. A repeated path under a different key is a separate slot.

For precomputed tracks, call `locate_segments(tracks, config)` directly or save them with `save_descriptor_fixtures(path, tracks)` and use the offline CLI. Both routes work without importing PyAV.

```sh
python tools/postprocess/visual_segments.py locate \
  --descriptor-fixtures tracks.jsonl --output-dir offline-evidence
```

Each JSONL fixture row maps to a `VideoDescriptorTrack`. It stores the two identity fields, integer `duration_us`, normalized strictly increasing `pts_us` starting at zero, unsigned 64-bit integer `hashes`, normalized float32 `luma` rows of length 64, and boolean arrays `seed_mask` and `diverse_mask`. All arrays have the same frame count. The optional metadata fields are `origin_pts_us`, `rotation_deg`, `status` and `reason_code`. Preserve 64-bit integers when moving fixtures between languages. Fixture producers supply the masks and clocks.

## Retrieval and verification

```mermaid
flowchart LR
    Export[JSONL or Parquet] --> Slots[Validate unique slots]
    Slots --> Clock[PyAV clock and display rotation]
    Clock --> Frames[4 Hz luma and gradient descriptors]
    Clock -->|unusable| Coverage[Slot coverage]
    Fixtures[Offline tracks] --> Tracks[Full tracks in memory]
    Frames --> Tracks
    Tracks -->|active frames| Runs[Sorted 16-bit band runs]
    Runs --> Merge[Stream merge and count distinct slots]
    Merge --> Ledger[Suppression ledger]
    Merge --> Votes[External sort of pair and offset votes]
    Votes --> Rank[Rank and cap pairs]
    Rank --> Coverage
    Rank --> DP[Banded local alignment]
    Tracks --> DP
    DP --> Verify[Verify support and disjoint intervals]
    Verify --> Sidecar[Atomic evidence directory]
    Ledger --> Sidecar
    Coverage --> Sidecar
```

**Clock and descriptors.** The first video stream supplies the time base. Convert each decoded PTS to microseconds using rational arithmetic and round before subtracting the first timestamp. Check every decoded frame, including frames between sampling targets. For each 250,000 us grid point inside the video choose the nearest actual frame in its half-open 250 ms cell. Keep its normalized timestamp and skip empty cells. Use the declared stream duration when consistent with the last timestamp, otherwise estimate the final frame duration from the last step.

Record `rotation_deg` as the clockwise turn needed to display the stored pixels upright. The `rotate` metadata uses clockwise degrees. Convert PyAV's counterclockwise stream matrix angle or the raw frame display matrix to this same convention, giving the frame matrix precedence. Apply the turn before resizing grayscale luma to 32 by 32 with Pillow bilinear interpolation. Pool 4 by 4 blocks, center the 64 means and divide by their L2 norm. A block standard deviation below 6 makes the frame blank with a zero vector. Compare neighbors on 9 by 4 and 4 by 9 smoothed grids. Interleave 32 horizontal and 32 vertical bits into four bands, each sampling the whole frame. Mask all frames in a run of at least three samples with successive normalized luma distances below 0.07 and Hamming distances at most six. Blank and frozen frames cannot seed retrieval or count as support.

**Index.** Each active frame emits four 19-byte records with band ID, band value, ordered slot index, frame index and actual time. Sort and spill up to `--max-memory-postings` records per run (default 500,000). Merge at most 32 runs at a time. Count distinct slots for each band key before any repetition cap. For at least 20 active slots, suppress keys whose document frequency exceeds `min(32, max(4, floor(0.04 * active_slots)))`. Smaller inputs use the absolute cap only. The CLI exposes these settings as `--max-band-df`, `--min-df-floor`, `--max-band-df-ratio` and `--df-suppression-min-corpus`.

Keep the first eight occurrences per slot per retained key by default. Expand only canonical pairs, externally sort their votes and combine neighboring 750 ms offset bins. A qualifying window needs at least three different frame indices spanning at least one second on each clock. Rank pairs on disk by their strongest window, first by descending support, then descending span, then ascending slot indices. Accept up to 100 candidates per slot and 100,000 total. The posting budget controls run size. Descriptor storage, retained candidates and alignment tracebacks still require RAM, and temporary runs and rankings require local disk.

**Local alignment.** Each cluster points to a diagonal in the two clocks. Its half-width starts at one second, expands by 8% of the distance from the reference time and is capped at 48 frames per side. Work per band is proportional to the track length times the band width. The local recurrence uses half Hamming similarity and half nonnegative luma cosine, subtracts 0.75 on diagonal matches, and charges gaps by elapsed time at 0.55 per second. Unsupported runs longer than 750 ms break paths. Ties prefer diagonal, then advancing A, then advancing B, then a new start.

A verified path starts and ends on diverse matches scoring at least 0.80. It requires at least 12 such matches, eight distinct visual states per side, a mean diagonal similarity of at least 0.85, at least four seconds on each clock and a B-to-A duration ratio from 0.90 to 1.11 inclusive. Ends are the last supported timestamp plus 250 ms, clipped at the track duration. Rank verified peaks across clusters by descending total DP path score, then by descending support frame count and descending mean similarity. Break remaining ties by earlier starts on A then B. This lets a longer match with stronger cumulative evidence outrank a cleaner fragment. The sidecar `score` remains the mean similarity in [0, 1]. Reject any segment overlapping an accepted interval on either clock. Separated clips may appear in opposite order in a montage.

```mermaid
sequenceDiagram
    participant CLI
    participant Reader
    participant Index
    participant Aligner
    participant Stage
    CLI->>Reader: Validate all identities and read tracks
    Reader-->>CLI: Descriptors or explicit abstentions
    CLI->>Index: Index active frames
    Index-->>CLI: Ranked pairs, suppression and coverage
    loop Each retained pair
        CLI->>Aligner: Both tracks and offset clusters
        Aligner-->>CLI: Zero or more verified intervals
    end
    CLI->>Stage: Write slots, segments and ledger
    CLI->>Stage: Replace manifest and verify checksums and schema
    Stage-->>CLI: Rename complete directory into place
```

## Evidence format 1.0.0

The writer stages a sibling directory, atomically replaces the staged manifest and verifies the complete result before renaming the directory. An existing nonempty destination is rejected. Use a fresh output directory for each run. The verifier checks file digests and cross-file invariants. It does not rerun decoding or prove the original inputs are unchanged.

| File | Fields and interpretation |
| --- | --- |
| `manifest.json` | `schema_version` is `"1.0.0"`. `config` records all tuning values. `decoder` gives backend, sample rate and step, plus PyAV and FFmpeg versions, pixel format and resize policy for real video. `sha256` maps the three data filenames to digests. |
| `manifest.json` summary | `slots`, `slot_status_counts`, `segments`, `all_pairs`, `verified_pairs`, `pair_reduction_ratio`, `truncated`, `truncated_pairs` and `suppression`. Verified pairs count every pair sent to alignment, including rejected matches. Reduction is one minus this count divided by all unordered pairs, or zero if there are none. |
| `slots.jsonl` | One row per ordered slot with `sample_id`, `video_slot`, `status`, `reason_code`, `duration_us`, `sampled_frames`, `active_seed_frames`, `suppressed_seed_count`, `suppressed_seed_ratio`, `rotation_deg` and `origin_pts_us`. Clock values for a failed decode may be partial or zero. |
| `segments.jsonl` | `slot_a` and `slot_b` are zero-based line indices in `slots.jsonl`, with A less than B. Each verified row has `status` equal to `verified`, `start_a_us`, `end_a_us`, `start_b_us`, `end_b_us`, `score`, `support_frames`, `support_duration_us`, `estimated_speed_ratio` and `transforms`. |
| `suppression_ledger.json` | `effective_max_df`, `total_keys`, `suppressed_keys`, `total_postings`, `suppressed_postings`, `suppression_ratio`, `repetition_drops`, per-slot arrays `emitted_seed_counts` and `suppressed_seed_counts`, and up to ten `top_suppressed_keys` with `band_id`, `band_val`, `df` and `postings`. |

Intervals use normalized microseconds and half-open bounds `[start_us, end_us)`. Add each slot's own `origin_pts_us` to recover source presentation time. `support_duration_us` is the shorter supported span, including short gaps. `estimated_speed_ratio` divides B duration by A duration. The optional tags `temporal_shift`, `speed_change` and `visual_reencode` describe measured differences, without establishing the actual editing operation. The ledger counts suppressed postings individually. A suppressed seed has lost all four bands. Its slot ratio uses emitted frames as the denominator, with zero for no seeds.

### Coverage and failure handling

| Slot status | Reason code | Meaning and response |
| --- | --- | --- |
| `indexed` | null | The slot participated under the configured thresholds. Absence of a verified pair is not proof of uniqueness. |
| `insufficient_evidence` | `no_active_seeds` | No usable motion remained after masking. Review static material separately. |
| `insufficient_evidence` | `all_seeds_suppressed` | Every seed lost all bands. Inspect high-frequency keys and consider a higher DF cap. |
| `incomplete` | `candidate_limit_exceeded` | A candidate was dropped for this slot. Both endpoints are flagged. Retained evidence remains valid. Increase either cap as appropriate and rerun before interpreting missing pairs. |
| `abstained` | `missing_file`, `decode_error`, `no_video_stream` | Check media availability, codec support and stream type. |
| `abstained` | `missing_time_base`, `missing_pts`, `non_monotonic_pts`, `discontinuous_pts` | Repair the source clock. A jump over two seconds triggers abstention by default. |
| `abstained` | `too_short` | Duration is below the minimum segment length. |

| Failure mode | Mitigation or limitation |
| --- | --- |
| Common credits, frozen slides or repeated shots | Mask plateaus, suppress high-DF keys and check distinct states and monotone support on both clocks. |
| Heavy cropping, picture-in-picture, overlays or large speed changes | The global descriptors and narrow bands can miss these. Review examples before changing thresholds. |
| Repetition cap hides a late occurrence | Inspect `repetition_drops` and raise `--max-postings-per-slot-per-key` if needed. |
| Disk or process failure before publication | Use a local filesystem with adequate scratch space. A partial staged directory is never published as valid evidence. |
| Missing PyAV | Install the vision dependency or use precomputed tracks. A missing decoder is a dependency error for the run. |

## Held-out CPU benchmark

```sh
python tools/benchmark/visual_segments.py --seed 20270102 --sources 100 \
  --positives 400 --hard-negatives 2000 --output-json bench-12a.json
```

Development used seed 41. The held-out run used seed 20270102 on an Apple Silicon CPU (macOS arm64), Python 3.11.16, NumPy 2.4.6, PyAV 13.1.0 and FFmpeg libavcodec 61.3.100. It generated 100 distinct 18-second MPEG-4 sources at 160 by 120 and 8 fps. Each scene has moving coarse and fine textures, an independently moving foreground and a cut every two seconds. The generator checks source fingerprints. It decodes each source before assembling 6.5-second excerpts. Adjacent source windows overlap by at most 2.75 seconds, so targets derived from the same source cannot have an unlabelled four-second copy.

There are 400 labeled intervals across 360 source-target pairs. Each of the 40 montages contributes two disjoint intervals in reversed order with an unrelated 1.5-second insert. Single excerpts have unrelated prefixes and suffixes. Resized targets use 128 by 96, a brightness and contrast change and H.264 at CRF 30. The two speed groups use rational frame rates of 38/5 and 42/5 fps with the same source frames. The hard-negative groups are separate from the positive sources and targets.

Score every prediction, including those on unlabelled pairs. Greedily match predictions to truth one-to-one in descending order of the smaller temporal IoU. Both clocks must reach 0.70. Unmatched truth, including abstained positives, counts as missed. The boundary statistic is the 95th percentile of absolute start and end errors pooled across both clocks of true positives. Precision is undefined for a method returning no predictions.

| Method | Videos | TP | FP | FN | Precision | Recall | p95 error (s) | Method time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visual segments | 1,870 | 400 | 0 | 0 | 100% | 100% | 0.131579 | 1.415 |
| Packet hash | 1,870 | 0 | 0 | 400 | n/a | 0% | n/a | 1.377 |
| Unordered frames | 1,870 | 95 | 1,410 | 305 | 6.31% | 23.75% | 0.500000 | 0.040 |
| Exhaustive local alignment | 25 | 17 | 0 | 0 | 100% | 100% | 0.131360 | 0.281 |

Packet hash mirrors the demuxed video packet MD5 in `VideoDeduplicator` and assigns whole-file bounds to equal digests. Unordered frames takes the multiset intersection of exact 64-bit hashes and returns the enclosing intervals for at least four seconds of overlap. Exhaustive alignment bypasses retrieval and fills the entire local alignment grid for all 300 pairs of a deterministic subset. It includes examples of each transform and each hard-negative family. Its metrics apply only to those 25 videos.

| Transform | Visual TP / truth | Precision | Recall | Visual p95 error (s) | Unordered TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temporal crop and shift | 80 / 80 | 100% | 100% | 0 | 78 |
| Resize and transcode | 80 / 80 | 100% | 100% | 0 | 17 |
| Speed 0.95x | 80 / 80 | 100% | 100% | 0.131579 | 0 |
| Speed 1.05x | 80 / 80 | 100% | 100% | 0.130953 | 0 |
| Spliced montage | 80 / 80 | 100% | 100% | 0 | 0 |

| Hard negative | Pairs | Visual FP pairs | Packet FP pairs | Unordered FP pairs |
| --- | ---: | ---: | ---: | ---: |
| Shared 3.5-second animated title, distinct tails | 703 | 0 | 0 | 0 |
| Shared six-second frozen frame, distinct tails | 703 | 0 | 0 | 703 |
| Four 1.5-second shots in reverse order | 667 | 0 | 0 | 667 |
| Total | 2,073 | 0 | 0 | 1,370 |

The unordered baseline also returned 40 enclosing montage intervals that failed the dual IoU test. The shared-title and static groups each use the 703 pair combinations of 38 videos. The reordered pairs use independent sets of four shots. None of these pairs contains a contiguous moving copy of at least four seconds.

| Retrieval metric | Full corpus | Sparse sources and targets only |
| --- | ---: | ---: |
| Indexed slots | 1,870 | 460 |
| Pairs sent to alignment / all pairs | 1,397 / 1,747,515 | 681 / 105,570 |
| Pair reduction | 99.9201% | 99.3549% |
| Effective DF cap | 32 | 18 |
| Suppressed keys / total keys | 46 / 83,253 | 0 / 41,717 |
| Suppressed postings / total postings | 2,207 / 222,328 | 0 / 86,664 |
| Posting suppression ratio | 0.9927% | 0% |
| Fully suppressed seeds / emitted seeds | 532 / 55,582 | 0 / 21,666 |
| Truncated pairs | 0 | 0 |
| Retrieval and verification time (s) | 1.415 | 0.452 |

The sparse run rebuilds the index without the negative groups and recovers all 400 intervals. The acceptance thresholds are 98% precision, 90% recall, at most 0.75 seconds p95 boundary error and at least 95% sparse pair reduction. This run met all four. These synthetic results measure controlled edits and do not establish accuracy on arbitrary web video.

| Resource | Measured value |
| --- | ---: |
| Corpus generation | 11.872 s |
| Shared video decode and descriptors | 8.435 s |
| Total benchmark wall time including baselines and smoke | 26.771 s |
| Process peak RSS | 390.6 MiB |

Method times exclude shared decoding and scoring. Packet hashing measures its own demux pass. The separate repository smoke check grouped 17 MP4 paths by 13 unique Git blobs before decoding. Ten slots were indexed, two were too short and one had no active seeds. One of 78 pairs reached alignment and none passed verification. This smoke check has no annotated ground truth.
