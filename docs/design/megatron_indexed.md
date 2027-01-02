# Megatron-Core IndexedDataset export and verification

This standalone postprocessor turns an ordered list of local Data-Juicer outputs into a native Megatron-Core training prefix. Each row produces one document containing one sequence. The bridge runs on CPU and has no dependency on PyTorch or Megatron-Core. The format target is the text dataset in NVIDIA's [core_v0.12.0 IndexedDataset](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/megatron/core/datasets/indexed_dataset.py) and its [preprocessing script](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/tools/preprocess_data.py).

## Usage

Run from the repository root with Data-Juicer installed. For pretokenized data, the defaults preserve IDs and use `int32`. Pass the training vocabulary size to select a dtype automatically and reject IDs outside the vocabulary.

```sh
python tools/postprocess/megatron_indexed.py export \
  --input part-02.parquet part-01.jsonl --output-dir corpus \
  --prefix train --dtype auto --vocab-size 50000
python tools/postprocess/megatron_indexed.py verify --output-dir corpus
```

For raw text, install the optional `tokenizers` package and supply a frozen local JSON file. This example assumes the tokenizer defines `<eod>`.

```sh
python tools/postprocess/megatron_indexed.py export \
  --input text.parquet --output-dir text-corpus --mode text \
  --tokenizer-path tokenizer.json --dtype auto --eod-policy append --eod-token '<eod>'
```

Both commands print JSON on success. To pin a training job to a particular generation, resolve the prefix once and pass its string value to the trainer's `--data-path`. A subsequent export can publish a new generation while the job keeps reading the old files.

```python
from data_juicer.utils.megatron_indexed import MegatronIndexedReader, resolve_published_prefix

prefix = resolve_published_prefix("corpus")
with MegatronIndexedReader(prefix) as reader:
    first_document = reader.get_document(0)
    first_token = reader.get_sequence(0, offset=0, length=1)
```

To inspect an existing native pair, run `python tools/postprocess/megatron_indexed.py verify --prefix train` for `train.bin` and `train.idx`. Supply `--manifest-path` for SHA-256 checks against a bridge manifest, `--vocab-size` for a vocabulary bound and `--expected-one-seq-per-doc` to enforce this exporter's document layout.

## Architecture

```mermaid
flowchart LR
    J[JSONL rows] --> S[Check keys and preserve order]
    P[Parquet schema] --> C[Project one column]
    C --> S
    S --> I[Flat input IDs]
    S --> T[Local tokenizer batches]
    I --> V[Check IDs, lengths and EOD]
    T --> V
    V --> B[Token bytes]
    V --> L[Length, pointer and document spools]
    L --> X[Native index]
    B --> R[Independent mmap verifier]
    X --> R
    M[Generation manifest] --> R
    R --> G[Immutable generation]
    G --> A[Atomic manifest replacement]
```

- Each explicitly listed file contributes rows in physical order. Repeated paths contribute repeated documents. The manifest records a zero-based ordinal, basename, format, byte size, SHA-256 and document count for each occurrence. Hashing reads the entire input file, including unprojected Parquet data. Only the selected column is decoded.
- `--column` defaults to `input_ids` or `text` according to the mode. The default batch holds up to 256 rows. Arrow integer list values and lengths are validated in bulk before conversion. Text batches use `add_special_tokens=False` with padding and truncation disabled. The manifest records the tokenizer file digest, vocabulary size and library version.
- `none` leaves each nonempty sequence unchanged. `append` adds one EOD even when the last ID already matches. `require_present` checks the final ID. Both active policies require `--eod-token-id` or a token resolvable by the text tokenizer. The final length limit defaults to 1,048,576 tokens with a hard cap of 2,147,483,647.
- The writer keeps one batch and bounded file buffers in memory, plus provenance proportional to the number of input files. Three temporary spools use 20 bytes per sequence plus an 8-byte sentinel in total. Allow disk space for these spools during index assembly. Reduce `--batch-size` for unusually long rows.

## Binary format

All integers are little-endian. In `MMIDIDX` version 1, let `N` be the number of sequences and `D` the number of documents. This exporter writes `N = D >= 1`. Each pointer is a **byte offset**, and each document boundary is a **sequence index**.

| Index field | Byte offset | Encoding | Value |
| --- | ---: | --- | --- |
| Magic | 0 | 9 bytes | `MMIDIDX\x00\x00` |
| Version | 9 | `<Q` | 1 |
| Dtype code | 17 | `<B` | 8 for `uint16`, 4 for `int32` |
| Sequence count | 18 | `<Q` | N |
| Document boundary count | 26 | `<Q` | D + 1 |
| Sequence lengths | 34 | N x `<i4` | Positive token counts |
| Sequence pointers | 34 + 4N | N x `<i8` | Cumulative byte offsets starting at zero |
| Document indices | 34 + 12N | (D + 1) x `<i8` | 0 through N inclusive for this exporter |

The exact index size is `34 + 12*N + 8*(D+1)` bytes. The binary file contains consecutive `<u2` or `<i4` token arrays without padding. Valid IDs range from 0 through 65,535 or 2,147,483,647 respectively. A known vocabulary size also sets an exclusive upper bound. Following `DType.optimal_dtype`, `auto` selects `uint16` below 65,500 and `int32` otherwise. It requires a known vocabulary size.

For `[[7, 8], [9]]`, both indexes occupy 82 bytes. The second pointer is 4 for the 6-byte `uint16` file and 8 for the 12-byte `int32` file. The test suite pins both pairs as literal bytes.

## Publication and verification

```mermaid
sequenceDiagram
    participant W as Exporter
    participant S as Private staging directory
    participant V as Verifier
    participant O as Output directory
    participant T as Trainer
    W->>S: Stream binary and three spools
    W->>S: Assemble index, sync pair, remove spools
    W->>S: Write and sync generation_manifest.json
    W->>V: Verify staged prefix against manifest
    V->>S: Read index, hash files, check tokens and slices
    alt Verification succeeds
        W->>O: Rename stage into generations/id
        W->>O: Write and sync temporary manifest
        W->>O: Replace manifest.json atomically
        T->>O: Resolve published prefix once
    else Verification fails
        W->>S: Remove staging directory
    end
```

Both manifests contain the generation ID, prefix basename, input and tokenizer provenance, EOD settings, counts, dtype, file sizes and digests. The trainer prefix is `generations/<generation_id>/<prefix>` under the output directory. Atomic replacement assumes local same-filesystem renames. Concurrent successful exports publish in replacement order. Old generations remain available until the operator removes them. A process killed during publication can leave an unreferenced staging directory, generation or temporary manifest.

The reader validates sizes, positive lengths, cumulative byte offsets and nondecreasing document boundaries including both sentinels. It accepts multiple sequences per document for external prefixes. Index checks use bounded chunks and Python integer totals to avoid signed overflow. Token bounds and file digests share a streaming pass over the binary. The verifier compares first and last tokens and 1,000 seeded random mmap slices with independent file reads by default. Returned NumPy arrays own a snapshot of the requested bytes and remain readable after close.

## Failure modes

| Condition | Behavior |
| --- | --- |
| Missing file or column, malformed row, unsupported format | Reject the input with its file ordinal. |
| Packed metadata in any JSON object or Parquet schema | Reject `attention_mask`, `loss_mask`, `position_ids`, `cu_seqlens`, `packed_lengths`, `segment_ids` or `doc_boundaries` before projection. |
| Nested, null, boolean, floating-point, string, negative or oversized IDs | Reject before narrowing the token dtype. |
| Empty corpus, empty token sequence, missing EOD or excessive final length | Abort the generation. No rows are skipped or truncated. |
| Missing local tokenizer or optional library | Fail text mode. Pretokenized export can run without `tokenizers`. |
| Bad header, truncated files, invalid offsets, corrupt boundaries, digest or vocabulary mismatch | Fail verification. Skip publication if the prefix is staged. |
| Write, verification or manifest replacement failure | Clean up unpublished files and preserve the previous manifest. |

## Measured CPU baseline

These results use Apple Silicon on macOS (arm64), Python 3.11.16, NumPy 2.4.6, PyArrow 27.0.0 and tokenizers 1.0.1.

```sh
python tools/benchmark/megatron_indexed.py --sizes 1000000 10000000 \
  --warmup 1 --runs 5 --seed 41 --output-json bench.json
```

The seeded Parquet fixture contains equivalent ID and text columns, 128 tokens per document except the final partial row, and a 256-word frozen WordLevel tokenizer. Both writers use `uint16`, identical source validation, input hashing, tokenization, file hashing and verification. The standalone reference reproduces the core_v0.12.0 builder's per-document binary writes and retains the index lists until finalization. The exporter also stages and publishes a generation.

Each writer runs in a fresh process for one warm-up and five timed trials per case. Timing excludes interpreter startup, fixture construction and pair comparison. Peak RSS is the maximum process high-water mark across measured trials. p95 uses nearest rank, which gives the slowest of five runs. Output bytes include the native pair only.

All 24 comparisons, including warm-ups, matched both files byte for byte. Each median throughput exceeded 80% of its reference, and both increases in exporter peak RSS stayed below 128 MiB. These measurements cover a synthetic local CPU workload. Short-run latency and tokenizer throughput can vary with storage and vocabulary.

### Parquet `input_ids`

| Tokens | Writer | Median (s) | p95 (s) | Tokens/s | Peak RSS (MiB) | Pair bytes | Speed vs reference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | export | 0.037820 | 0.059596 | 26,441,094 | 174.188 | 2,156,302 | 85.49% |
| 1,000,000 | reference | 0.032333 | 0.050021 | 30,927,756 | 174.609 | 2,156,302 | 100.00% |
| 10,000,000 | export | 0.101070 | 0.155600 | 98,941,450 | 194.641 | 21,562,542 | 155.29% |
| 10,000,000 | reference | 0.156950 | 0.157948 | 63,714,508 | 202.062 | 21,562,542 | 100.00% |

Exporter peak RSS grew by 20.453 MiB.

### Parquet `text`

| Tokens | Writer | Median (s) | p95 (s) | Tokens/s | Peak RSS (MiB) | Pair bytes | Speed vs reference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | export | 0.102019 | 0.107383 | 9,802,120 | 180.766 | 2,156,302 | 80.84% |
| 1,000,000 | reference | 0.082470 | 0.087758 | 12,125,634 | 181.094 | 2,156,302 | 100.00% |
| 10,000,000 | export | 0.282358 | 0.313811 | 35,416,069 | 213.047 | 21,562,542 | 113.20% |
| 10,000,000 | reference | 0.319627 | 0.326858 | 31,286,423 | 220.797 | 21,562,542 | 100.00% |

Exporter peak RSS grew by 32.281 MiB.
