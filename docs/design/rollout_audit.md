# Auditing verifiable rollout groups

A verifier can report 50% accuracy for two very different datasets. With four attempts per
prompt, two groups scoring `[1, 1, 0, 0]` each have population variance `1/4`. A perfect group
paired with a completely wrong group has the same overall accuracy and zero variance in
both groups. A missing or unparseable attempt makes either conclusion unreliable.

In reinforcement learning with verifiable rewards (RLVR), a task-specific check can assign a
binary reward to a final answer. [DeepSeekMath, Section 4.1](https://arxiv.org/pdf/2402.03300#page=11)
introduces Group Relative Policy Optimization (GRPO), which uses rewards from multiple
responses to the same prompt to estimate a baseline. Equal rewards give no within-group
contrast. [DAPO, Section 3.2](https://arxiv.org/pdf/2503.14476#page=5) describes dynamic
sampling to address this case.

This offline audit retains one row per observed group, including groups with uniform rewards
and groups that need investigation. It does no sampling, training, filtering or advantage
estimation. A mixed group establishes reward variation under the chosen verifier. It provides
no guarantee of training benefit.

## Local recipe

Run from the repository root with a trusted plugin and a local input file. Each row is one
attempt. All seven input columns are required. Use strings for the four identity fields
`task_id`, `prompt_id`, `policy_revision`, `rollout_batch`, an integer `attempt_index` starting
at zero, and strings for `gold` and `final_answer`. For example, a four-attempt group uses
the same identity on four rows with indices 0, 1, 2 and 3.

```yaml
dataset_path: ./rollouts.jsonl
text_keys: []
executor_type: default
np: 1
work_dir: ./jobs
export_path: ./audit.parquet
custom_operator_paths:
  - demos/rollout_audit/rollout_audit_pipeline.py
process:
  - rollout_audit_pipeline:
      group_size: 4
      answer_mode: rational
      mask_encoding: hex
      output_arrow_path: ./audit.arrow
```

Save the recipe as `audit.yaml` and run `dj-process --config audit.yaml`. Setting
`text_keys: []` prevents the data loader from requiring a text column or dropping null
answers before the audit. Each input name has a corresponding `*_key` override, for example
`final_answer_key: prediction`. Output names stay fixed. Use `answer_mode: choice` and
`choices: ["A", "B", "C", "D"]` for a multiple-choice task. Keep the recipe with the output
so that the choice set and limits are available for reproduction.

The operator supports the default executor only. It accepts a local Hugging Face `Dataset`
or Data-Juicer `NestedDataset`. The returned dataset reads its IPC file from disk.
Choose a dedicated output path in an existing directory. A successful run replaces that
path. Omitting it creates a temporary cache file that the caller can remove after all
readers have finished. Keep the IPC path separate from the export path.

## Data flow

```mermaid
flowchart TD
  subgraph Local["PR 11A · local default executor"]
    A["Dataset or NestedDataset"] --> B["Validate and select seven Arrow columns"]
    B --> C["Read logical batches and verify final answers"]
    C --> D["One mutable partial per key"]
    D -->|over budget| E["Sorted binary runs"]
    E --> F["Bounded fan-in merge"]
    D -->|last sorted keys| F
  end
  F --> G["Finalize once per identity"]
  G --> H["Typed Arrow IPC stream"]
  H --> I["Disk-backed NestedDataset"]
  I --> J["Parquet or JSONL export"]
  subgraph Future["PR 11B preview · proposed Ray execution"]
    K["Ray blocks"] -.-> L["Verify and reduce per block"]
    L -.-> M["Reduce salted keys"]
    M -.-> N["Merge by original identity"]
  end
  N -.-> G
```

The local engine selects the required columns before converting batches to Python. It
applies Hugging Face index mappings to the projected table, preserving repeated selections.
Trace and reasoning columns never enter the verifier, spills or output. A hot key updates
the same partial regardless of its row count. Consecutive keys can share immutable identity
strings. The reducer keeps no list of attempts.

The default input batch holds up to 8,192 rows. The engine estimates the bytes retained
by the dictionary, key tuples and strings, partials, masks, counters and canonical golds.
Above `spill_max_bytes` (32 MiB by default) it flushes sorted keys to a private directory
under `spill_dir` or the system temporary directory. A record contains a signed 64-bit count,
32-bit flags, three fixed-width masks and six length-prefixed UTF-8 fields for the identity
and gold extrema. The header uses little-endian integers and stores all six lengths before
the payload.

Numbered runs allow multiple merge passes without retaining every path in memory.
Each pass merges at most `max_merge_fan_in` streams (default 32, minimum 2), combines
adjacent equal keys and deletes consumed runs. The last pass includes the remaining
in-memory keys. A temporary-directory context cleans up on both success and failure.
The budget bounds estimated group state, subject to one insertion or update. Total RSS
also includes mapped pages, Python allocation overhead, sorting workspace, input and
output batches, and merge buffers. Large identity strings and wide input rows can increase
these costs. Disk space must accommodate intermediate runs and output.

## Answer policy

`rollout_audit.v1` accepts only exact Python strings of ASCII characters. The length check
includes outer whitespace. `max_input_length` defaults to 1,024 and accepts integers from
1 through 65,536. Both modes trim only space, tab, carriage return and line feed.
The selected production must match the entire input.

```ebnf
rational = { ws }, [ sign ], ( fraction | decimal | digits ), { ws } ;
fraction = digits, "/", digits ;
decimal  = [ digits ], ".", digits ;
digits   = digit, { digit } ;
digit    = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;
sign     = "+" | "-" ;
ws       = " " | "\t" | "\r" | "\n" ;
choice   = { ws }, declared_token, { ws } ;
```

A denominator must be positive. Leading zeros in integer runs and trailing fractional
zeros are removed before constructing any large integer. The normalized numerator and
explicit denominator each have a digit budget. A decimal uses its unscaled numerator
and its scale (the number of remaining digits after the point). Both must fit
`max_significant_digits`, a positive integer with default 128. Thus 510 zeros followed by
`.5` pass, while a tiny nonzero decimal with scale 129 fails. Python's integer conversion
limit still applies if the configured budget is unusually high.

Exact integer arithmetic and `Fraction` reduce the value to `p/q` with positive `q`.
For example, `2/4`, `+.50` and `000.500` yield `1/2`, and `-0` yields `0/1`. Exponents,
units, signed denominators, separators, LaTeX, prose and non-ASCII digits fail verification.
There is no expression evaluation or answer extraction.

In choice mode, `declared_token` is one of the configured nonempty ASCII strings without
whitespace. The list must be nonempty and unique under the case policy. Matching is
case-sensitive by default. Setting `choice_case_sensitive: false` compares ASCII lowercase
forms and returns the declared spelling. Numeric values never match string tokens.

## Failure handling

| Condition | Result |
| --- | --- |
| Invalid configuration, including a non-integer `group_size`, a boolean, or a size outside 2–256 | `RolloutSchemaError` |
| Missing or ambiguous column, nested field, non-string identity, boolean or non-integer index column | `RolloutSchemaError` |
| Null, empty or whitespace-only identity value | `RolloutSchemaError`. Nonblank identity strings are preserved verbatim. |
| Null attempt index, including an all-null index column, or a slot outside the group | Quarantine the corresponding identity |
| Missing or repeated slot, invalid or inconsistent gold, invalid answer, including non-string scalars | Quarantine the corresponding identity and retain all reasons |
| Attempt count exceeding signed int64, or spill or output I/O failure | Abort the run and clean up temporary files |
| Typed input with zero rows | Return the full output schema with zero rows |

A group with no rows cannot be detected without an external prompt inventory.
An unverifiable answer never becomes a negative reward. With duplicate slots, the same
slot can appear in both the correct and invalid masks. These masks describe the evidence
present in the rows. Variance is undefined for every quarantined group.

| Bit | Value | Reason code | Condition |
| ---: | ---: | --- | --- |
| 0 | 1 | `missing_attempt` | Some slot in `[0, G)` was never observed |
| 1 | 2 | `duplicate_slot` | At least two rows used the same in-range index |
| 2 | 4 | `index_out_of_range` | Index is absent or outside `[0, G)` |
| 3 | 8 | `invalid_gold` | At least one reference failed verification |
| 4 | 16 | `gold_conflict` | Valid references have distinct canonical values |
| 5 | 32 | `invalid_answer` | At least one final answer failed verification |

### Why merge order is immaterial

For a multiset of rows sharing an identity, `GroupPartial` stores the row count, three
sets of slots encoded as masks, reason bits and the lexical minimum and maximum of
the valid canonical gold strings. A slot belongs to the correct set if any row at that
slot has equal valid gold and answer. Invalid answers contribute to the invalid set
only for in-range slots. Every row contributes to the count and both verification checks.

For any partition into multisets A and B, addition gives the total count, bitwise OR
gives each set union and preserves any existing reason, and extrema over nonempty
gold sets give the extrema of their union. A duplicate exists exactly when A already
has one, B already has one, or `seen_A & seen_B` is nonzero. A conflict exists exactly
when both extrema exist and differ. Thus merging produces the summary of the multiset
union even for corrupt rows. Multiset union is associative and commutative, so every
reduction tree gives the same summary for representable counts. Checked addition
prevents wraparound. Replaying rows increases the count and can create duplicates.

Finalization sets the missing bit exactly when `seen_mask != (1 << G) - 1`. A valid
group with `k` correct slots has binary population variance `k * (G - k) / G²` reduced
to lowest terms. The status is `all_fail` at zero, `all_pass` at G and `mixed` otherwise.
Both uniform cases emit `0/1`. Any reason bit instead yields `quarantine` and two null
variance fields.

## Arrow output

The IPC stream emits rows in lexicographic identity order and batches up to
`output_batch_size` groups (default 4,096). The empty case writes one typed zero-row
record batch so that `datasets` 5.2.0 can reopen it. All fields are non-nullable except
the three marked nullable.

| Fields in stream order | Arrow type | Meaning |
| --- | --- | --- |
| `task_id`, `prompt_id`, `policy_revision`, `rollout_batch` | string | Identity |
| `group_size` | int32 | Configured G |
| `attempt_count` | int64 | All observed rows, including duplicates and out-of-range indices |
| `seen_count`, `correct_count`, `invalid_count` | int32 | Population counts of the corresponding masks |
| `seen_mask`, `correct_mask`, `invalid_mask` | string or fixed-size binary | Little-endian slot sets |
| `reason_flags` | uint32 | Bitwise union of reasons, zero for valid groups |
| `reason_codes` | list&lt;string&gt; | Names in ascending bit order |
| `canonical_gold` | string, nullable | Present only when every gold is valid and all agree |
| `status` | string | Group classification |
| `reward_variance_num`, `reward_variance_den` | int64, nullable | Reduced population variance for verified groups |
| `policy_version` | string | `rollout_audit.v1` |
| `schema_version` | string | `1.0.0` |

For `W = ceil(G / 8)`, slot `i` uses bit `i % 8` in byte `i // 8`, with unused high bits
zero. Default `hex` stores exactly `2W` lowercase characters, so slots 0 and 9 in a
16-slot group encode as `0102`. Hex works for Parquet and JSONL even when a mask byte
exceeds 127. Raw bytes can trigger UTF-8 decoding errors in Hugging Face JSON writers.
Use `mask_encoding: bytes` for Arrow or Parquet consumers that expect `pa.binary(W)`.

## Local CPU benchmark

Run the paired benchmark from the repository root.

```sh
PYTHONPATH="$PWD" python tools/benchmark/rollout_audit.py \
  --attempts 100000 1000000 --workloads skew balanced --warmups 1 --runs 5
```

Both workloads use 16 attempts per ordinary group, interleaved in slot order across
a shuffled prompt list. Each physical row includes an unused 1,024-byte trace.
Balanced inputs use short rational tokens (`.5`, `2/4`, `0`, `1`) against `1/2`.
In skew inputs, half the rows repeat slot zero of one corrupt key. Every tenth ordinary
group also has an invalid answer. The 512-byte decimal case is covered by unit tests.

The baseline feeds seven projected Arrow columns to `KeyValueGrouper.process` as
batched row dictionaries. Both paths use the same verifier, group logic, key order,
IPC writer and dataset reopening. Each trial runs in a fresh child. Seed 41 supplies
one warm-up and seed 20270102 supplies five measured trials per method. The method
order alternates. The parent checks the expected group count, schema and every output
value after each pair.

The table reports medians on Apple Silicon with 32 GiB RAM, Python 3.11.16,
PyArrow 26.0.1 and datasets 5.2.0. Time covers projection through reopening the output,
excluding fixture creation, input opening and comparison. Incremental peak RSS is the
child's high-water RSS less idle RSS after imports and before mapping the fixture.
It includes resident input and output pages. The harness maps the input on demand
so that opening a file does not preload its trace column.

| Workload | Attempts | Method | Wall time (s) | Attempts/s | Incremental peak RSS (MiB) | IPC bytes | Groups |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| skew | 100,000 | KeyValueGrouper | 0.406779 | 245,834 | 74.41 | 520,200 | 3,126 |
| skew | 100,000 | RolloutAuditPipeline | 0.293843 | 340,318 | 12.97 | 520,200 | 3,126 |
| balanced | 100,000 | KeyValueGrouper | 0.433651 | 230,600 | 78.31 | 1,022,808 | 6,250 |
| balanced | 100,000 | RolloutAuditPipeline | 0.301326 | 331,867 | 15.13 | 1,022,808 | 6,250 |
| skew | 1,000,000 | KeyValueGrouper | 4.192082 | 238,545 | 764.73 | 5,186,128 | 31,251 |
| skew | 1,000,000 | RolloutAuditPipeline | 2.890001 | 346,021 | 75.22 | 5,186,128 | 31,251 |
| balanced | 1,000,000 | KeyValueGrouper | 4.748474 | 210,594 | 778.86 | 10,211,152 | 62,500 |
| balanced | 1,000,000 | RolloutAuditPipeline | 3.138425 | 318,631 | 92.11 | 10,211,152 | 62,500 |

All 24 pairs matched exactly, including warm-ups. At 100k and 1M attempts, respectively,
the audit reduced skew incremental peak RSS by 82.57% and 90.16%. Balanced throughput was
1.439× and 1.513× the baseline. These figures describe local CPU processing with short answers.
Peak RSS grows with resident input pages and the number of active groups, even with a fixed
spill budget. The forced multi-pass test exercises the disk path separately.
