# tokpack

[![CI](https://github.com/sandy-sachin7/tokpack/actions/workflows/ci.yml/badge.svg)](https://github.com/sandy-sachin7/tokpack/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tokpack.svg)](https://pypi.org/project/tokpack/)
[![crates.io](https://img.shields.io/crates/v/tokpack-core.svg)](https://crates.io/crates/tokpack-core)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.80](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`tokpack` is a block-indexed, lossless storage and HTTP/S3 range-streaming format for pre-tokenized LLM datasets (`uint32` or `uint16` `.tpk` shards; unrelated to the npm package of the same name). On FineWeb tokenized with `o200k_base` (200k vocabulary, `uint32`, 4K-token blocks), `tokpack` is:

- **21.1% smaller** than seekable `zstd -19` with a 590 KiB dictionary (`39.34 MB` versus `49.87 MB`), and **35.1% smaller** than seekable `zstd -3` at 1.15 GB scale (`344.60 MB` versus `530.83 MB`)
- **8.7% to 9.3% smaller** than `frequency-rank remap + ULEB128 varint + seekable zstd -19` with a 590 KiB dictionary on FineWeb (`39.34 MB` versus `43.09 MB` on `o200k_base`; `39.30 MB` versus `43.31 MB` on `gpt2`)
- **21.0% smaller** than seekable chunked UTF-8 text compressed with 590 KiB-dictionary `zstd -19` (`49.80 MB`), and **10.7% smaller** than non-seekable `xz` on raw UTF-8 text (`44.04 MB`)
- **69.5% to 70.1% smaller** than raw `uint32` arrays (`39.34 MB` versus `129.18 MB` at 32.3M tokens; `344.60 MB` versus `1,154.09 MB` at 288.5M tokens) and **45.9% smaller** than 18-bit packed arrays (`72.66 MB`)

Every `.tpk` shard supports O(1) block lookup, single-block decode, crash-atomic writes (`temp + sync_all + rename`), and full-stream SHA-256 verification. `tokpack` is written in Rust (zero `unsafe` in codec logic, MSRV 1.80) with `PyO3` Python bindings, a standalone pure-Python reference decoder ([reference/tpk_ref_decode.py](reference/tpk_ref_decode.py)), golden test vectors ([tests/vectors/](tests/vectors/)), a read-only 1-D `np.memmap`-compatible view (`TpkMemmap`), a fork- and spawn-safe PyTorch `TpkDataset`, a lossless two-way Megatron-LM `.bin`/`.idx` converter, and a streaming CLI.

## Who this is for

Raw S3 storage costs around `$23` per TB-month, so cloud storage bills alone rarely justify changing formats on a large cluster. The real bottlenecks hit teams and individuals working with local NVMe limits, slow dataset downloads, and cross-region egress:

- Single-node researchers and academic labs fitting pre-tokenized corpora onto 1 to 4 TB NVMe drives
- Open-source pretraining workflows (`nanoGPT`, `llm.c`, Hugging Face `datasets`, `MosaicML MDS`) hosting or pulling multi-hundred-GB token shards
- Pipelines comparing pre-tokenized binary shards against `Parquet+zstd` or `MDS+zstd` text archives while needing exact token-offset seeking and zero runtime tokenizer drift

A GPU training run consumes tens of thousands of tokens per second per GPU (`< 1 MB/s` of `uint32` tokens per GPU). Single-core `tokpack` decoding runs at `119 to 127 M tok/s` (`477 to 509 MB/s` raw `uint32`). In `benchmarks/bench_dataloader.py` (4 workers, `batch_size=16`, `seq_len=2048`, `shuffle=True`), `TpkDataset` sustains `52.13 M tok/s` versus `66.13 M tok/s` for raw `np.memmap` while using `30.5%` of the disk footprint.

### When not to use `tokpack`

- **Your dataset fits comfortably on disk as raw `.bin` and stays in RAM page cache:** raw `np.memmap` is faster (`66.13` versus `52.13 M tok/s` in warm-cache `DataLoader`).
- **Tiny shards under 5M tokens:** each `.tpk` shard embeds a `~250 to 960 KB` model section; use shards of at least `10M` tokens (`40 MB` raw `u32`).
- **Repetitive source-code corpora where you do not need exact token-offset seeking:** `64 to 256 KiB` seekable UTF-8 `zstd -19` (`8.77 to 8.94 MB`) matches `tokpack` (`8.70 to 8.83 MB`), and `rank_remap + ULEB128 + zstd_dict` (`9.13 MB`) edges 4K `tokpack` (`9.22 MB`) by `1.0%`.
- **Whole-file archival without random access:** non-seekable `xz` or `zstd -19` on UTF-8 text is simpler if you never seek by token offset.

## Benchmarks

Measured on an AMD Ryzen 5 5600H (6 cores, 12 threads, 22 GiB RAM). All sizes use decimal megabytes (`1 MB = 10^6 B`). Every codec passed full-stream SHA-256 verification against the uncompressed input.

All stored sizes are self-contained and include headers, block indexes, dictionaries, and models. Sharing one external `zstd` dictionary across many shards would save at most `0.6 to 1.0 MB` per shard (`~0.5%` on 129 MB shards, `< 0.1%` on 1.15 GB shards), leaving the compression gap intact.

### Full adversarial baselines on FineWeb `o200k_base` (`129.18 MB` raw `u32`, `32,294,297` tokens, `150.30 MB` UTF-8, 4K blocks)

Modern tokenizers (GPT-4o `o200k_base`, Llama-3 128k, Qwen 152k, Gemma 256k) exceed 65,536 tokens and store raw arrays as `uint32`. `tokpack` embeds a `961.8 KB` compressed model section; `zstd_dict_block_4k` and `utf8_zstd_dict_block_l19` each embed a `604.2 KB` (`590 KiB`) trained dictionary (and `1,024 KiB` in the block-size sweep below).

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | 1T Dec (M tok/s) | Seek p50 (ms) | Peak RSS (MB) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 129.18 | 100.00% | 32.00 | 6.876 | 4400.09 | 0.0018 | 155.2 | Yes |
| `bitpack_raw` (18-bit) | 72.66 | 56.25% | 18.00 | 3.868 | 54.85 | 0.0756 | 111.3 | Yes |
| `utf8_zstd_block_l3` (19 KB UTF-8 chunks) | 67.28 | 52.08% | 16.67 | 3.581 | retok | - | - | Yes |
| `zstd_block_4k` (l=3) | 59.42 | 46.00% | 14.72 | 3.163 | 201.92 | 0.0436 | 98.7 | Yes |
| `utf8_zstd_l3` (whole UTF-8 text) | 57.95 | 44.86% | 14.36 | 3.085 | retok | N/A | - | No |
| `zstd_block_4k` (l=19) | 56.95 | 44.08% | 14.11 | 3.031 | 207.70 | 0.0429 | 96.2 | Yes |
| `zstd_dict_block_4k` (l=19, 590 KiB dict) | 49.87 | 38.60% | 12.35 | 2.654 | 178.07 | 0.0501 | 90.3 | Yes |
| `utf8_zstd_dict_block_l19` (19 KB chunks, 590 KiB dict) | 49.80 | 38.55% | 12.34 | 2.651 | retok | - | - | Yes |
| `order0_shannon_bound` (ideal) | 45.58 | 35.28% | 11.29 | 2.426 | - | - | - | - |
| `utf8_zstd_l19` (whole UTF-8 text) | 44.63 | 34.55% | 11.06 | 2.376 | retok | N/A | - | No |
| `zstd_whole` (l=19) | 44.50 | 34.45% | 11.02 | 2.368 | 140.95 | N/A | 200.2 | No |
| `utf8_xz` (whole UTF-8 text, preset=6) | 44.04 | 34.09% | 10.91 | 2.344 | retok | N/A | - | No |
| `xz_whole` (tokens, preset=6) | 40.02 | 30.98% | 9.91 | 2.130 | 25.19 | N/A | 332.5 | No |
| **`tokpack` (`bigram_lz`, 4K blocks)** | **39.34** | **30.46%** | **9.75** | **2.094** | **119.36** | **0.0670** | **81.8** | **Yes** |

UTF-8 text rows decompress UTF-8 bytes and then require a tokenizer pass (single-core `tiktoken` `o200k_base` runs at `5.21 M tok/s` on this shard) and cannot seek by exact token offset without retokenizing from chunk start.

### 1.15 GB FineWeb shard (`o200k_base`, `uint32`, `288,522,240` tokens, `1.34 GB` UTF-8)

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode (12t) | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 1154.09 | 100.00% | 32.00 | 6.88 | - | - | - | Yes |
| `zstd_block_4k` (l=3) | 530.83 | 46.00% | 14.72 | 3.17 | 0.92s | 580.2 | 145.05 | Yes |
| `byte_shuffle + zstd_block_4k` (l=3) | 528.89 | 45.83% | 14.66 | 3.16 | 0.90s | 393.5 | 98.38 | Yes |
| `zstd_block_4k` (l=19) | 508.74 | 44.08% | 14.11 | 3.03 | 30.74s | 594.2 | 148.55 | Yes |
| `zstd_whole` (l=3) | 498.21 | 43.17% | 13.81 | 2.97 | 2.19s | 803.6 | 200.90 | No |
| `brotli_block_4k` (l=6) | 489.39 | 42.40% | 13.57 | 2.92 | 18.61s | 161.4 | 40.35 | Yes |
| `zstd_dict_block_4k` (l=19, 112 KiB dict) | 458.70 | 39.75% | 12.72 | 2.74 | 43.04s | 516.0 | 129.00 | Yes |
| `order0_shannon_bound` (ideal) | 407.67 | 35.32% | 11.30 | 2.43 | - | - | - | - |
| `zstd_whole` (l=19) | 397.04 | 34.40% | 11.01 | 2.37 | 123.58s | 521.4 | 130.35 | No |
| **`tokpack` (`bigram_lz`, 4K blocks)** | **344.60** | **29.86%** | **9.55** | **2.06** | **11.04s** | **481.7** | **120.43** | **Yes** |
| **`tokpack` (`bigram_lz`, 16K blocks)** | **341.31** | **29.57%** | **9.46** | **2.04** | **11.48s** | **509.2** | **127.30** | **Yes** |

Note: the 1.15 GB run used a `112 KiB` `zstd` dictionary and predates the 18-bit packing (`649.18 MB` exact at 18 bits/tok) and seekable UTF-8 baselines measured on the `129.18 MB` shard above.

### Block-size sweep (`4K` to `256K` tokens) with a 1 MiB `zstd` dictionary

Measured on the `129.18 MB` FineWeb `o200k_base` shard. `zstd` receives a `1,024 KiB` dictionary (larger than `tokpack`'s `939.2 KiB` stored model).

| Block tokens | `zstd` l=3 (MB) | `zstd` l=19 (MB) | `zstd` dict 1 MiB l=19 (MB) | `tokpack` `bigram_lz` (MB) | vs `zstd` l=3 | vs `zstd` dict 1 MiB | `tokpack` Seek p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 59.42 | 56.95 | 49.47 | 39.34 | -33.8% | -20.5% | 0.0675 |
| 16,384 | 57.67 | 54.20 | 48.28 | 38.98 | -32.4% | -19.3% | 0.1263 |
| 65,536 | 56.59 | 51.98 | 48.01 | 39.02 | -31.1% | -18.7% | 0.4775 |
| 262,144 | 55.98 | 49.66 | 47.68 | 39.04 | -30.3% | -18.1% | 1.9104 |

### Multi-domain results (`o200k_base`, `uint32`, 4K blocks)

| Corpus | Raw `u32` (MB) | 18-bit pack (MB) | `zstd_4k` l=3 (MB) | `zstd_dict_4k` 590 KiB l=19 (MB) | Seekable UTF-8 `zstd_dict` l=19 (MB) | Whole UTF-8 `zstd` l=19 (MB) | **`tokpack` 4K (MB)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | 129.18 | 72.66 | 59.42 | 49.87 | 49.80 | 44.63 | **39.34** |
| Python and C/C++ code (`12.84M` tok) | 51.36 | 28.89 | 13.35 | 10.35 | 9.58 | 7.83 | **9.22** |
| Multilingual Wiki (`7.24M` tok, 6 langs) | 28.97 | 16.29 | 14.90 | 11.87 | 11.42 | 9.34 | **9.45** |

At 4K-token granularity, `tokpack` beats seekable chunked UTF-8 `zstd -19` (590 KiB dictionary) by `21.0%` on FineWeb English, `17.3%` on 6-language Wikipedia, and `3.7%` on Python and C/C++ code (`9.22 MB` versus `9.58 MB`).

Sweeping UTF-8 chunk sizes to `64 KiB` and `256 KiB` (590 KiB dictionary, `zstd -19`, SHA-256 verified) clarifies the code tradeoff:

| Corpus | UTF-8 `16 KiB` / `tokpack` 4K (MB) | UTF-8 `64 KiB` / `tokpack` 16K (MB) | UTF-8 `256 KiB` / `tokpack` 64K (MB) |
| --- | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | `49.80` / **39.34** (`-21.0%`) | `49.11` / **38.98** (`-20.6%`) | `48.65` / **39.02** (`-19.8%`) |
| Python and C/C++ code (`12.84M` tok) | `9.53` / **9.22** (`-3.3%`) | `8.94` / **8.83** (`-1.2%`) | `8.77` / **8.70** (`-0.8%`) |

On FineWeb English, 4K-block `tokpack` (`39.34 MB`) beats even `256 KiB` seekable UTF-8 chunks (`48.65 MB`) by `19.1%`. On repetitive source code, `64 KiB` and `256 KiB` UTF-8 chunks beat 4K `tokpack` (`9.22 MB`) by `3.0% to 4.9%` and nearly tie matched `tokpack` block sizes (`0.8% to 1.2%`), while non-seekable whole-file `utf8_zstd` l=19 reaches `7.83 MB`. For code corpora, the practical reason to choose `tokpack` over chunked UTF-8 is exact token-offset seeking and zero runtime retokenization (`183.4 M tok/s` decode versus `5.17 M tok/s` single-core `tiktoken`), not a large size advantage.

### PyTorch `DataLoader` and nanoGPT `get_batch` timing

Measured with [benchmarks/bench_dataloader.py](benchmarks/bench_dataloader.py) on the `129.18 MB` FineWeb `o200k_base` shard (`32,294,297` tokens, 4K blocks, 1 warm-up pass + 3 timed repeats, bit-exact verified against `np.memmap`):

| Workload | `raw_memmap` (`129.18 MB`) | `zstd_block_4k` (`59.42 MB`) | `tokpack` (`39.34 MB`) |
| --- | ---: | ---: | ---: |
| `DataLoader` (`shuffle=False`, 4 workers, `16 x 2048`) | `67.24 M tok/s` (`0.480s`) | `61.80 M tok/s` (`0.523s`) | `50.75 M tok/s` (`0.636s`) |
| `DataLoader` (`shuffle=True`, 4 workers, `16 x 2048`) | `66.13 M tok/s` (`0.488s`) | `62.96 M tok/s` (`0.513s`) | `52.13 M tok/s` (`0.619s`) |
| nanoGPT `get_batch` kept-open (`16 x 1024`) | `0.294 ms/batch` (`53.24 M tok/s`) | - | `1.890 ms/batch` (`8.57 M tok/s`) |
| nanoGPT `get_batch` open-per-batch (`16 x 1024`, default cache) | `0.509 ms/batch` (`30.15 M tok/s`) | - | `1.938 ms/batch` (`8.34 M tok/s`) |
| nanoGPT `get_batch` open-per-batch (`16 x 1024`, `cache=False`) | - | - | `4.985 ms/batch` (`3.24 M tok/s`) |

Calling `tokpack.open_memmap` on every step without caching adds `~3.1 ms/batch` to re-parse the `~960 KB` model section. The built-in PID- and stat-safe LRU shard cache removes that overhead (`1.938 ms/batch` versus `1.890 ms/batch` kept-open). While `1.94 ms` is `3.8x` slower than raw `np.memmap` (`0.51 ms`), both are noise against a real GPU training step of `100 to 500+ ms`. Reproduce:

```bash
python benchmarks/bench_dataloader.py --synthetic-mb 64 --dtype uint32 --vocab-size 200019
```

On a larger-than-RAM Google Colab VM (`2` vCPUs, `13.61 GB` RAM, `19.00 GB` raw `uint32` = `4.75B` `o200k_base` tokens across 19 shards; [benchmarks/colab_cold_cache_nvme.ipynb](benchmarks/colab_cold_cache_nvme.ipynb) / [Open in Google Colab](https://colab.research.google.com/github/sandy-sachin7/tokpack/blob/main/benchmarks/colab_cold_cache_nvme.ipynb)), `tokpack` shrinks the corpus to **`5.66 GB` (`29.8%` of raw, fitting entirely in RAM)** versus `8.74 GB` for `zstd_block_4k`. On first-read cold persistent disk (`posix_fadvise(DONTNEED)`), `tokpack` edged raw `np.memmap` (`1.13` versus `0.96 M tok/s`, `+17.7%`); once host/hypervisor disk cache warmed, raw `np.memmap` led (`12.97 to 21.57 M tok/s` versus `6.17 to 8.15 M tok/s` on 2 vCPUs). `tokpack` is a storage, download, and egress format that stays >100x faster than GPU training consumption, not a warm-cache throughput accelerator.

### Attribution ablation: `rank_remap + ULEB128 + zstd_dict` versus `tokpack`

To isolate how much compression comes from frequency-rank remapping alone versus `tokpack`'s bigram table, intra-block token LZ77, and rANS coder, [benchmarks/bench_ablation.py](benchmarks/bench_ablation.py) benchmarks self-contained seekable 4K-token blocks (including rank-map header, 590 KiB `zstd` dictionary, and block index; SHA-256 verified):

| Corpus (4K seekable blocks) | `zstd_dict_4k` l=19 (MB) | `rank_remap + uleb128` raw (MB) | `rank_remap + uleb128 + zstd_dict` l=19 (MB) | **`tokpack` `bigram_lz` (MB)** | `tokpack` vs remapped `zstd_dict` |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb English `o200k_base` (`129.18 MB` `u32`) | 49.87 | 53.18 | 43.09 | **39.34** | **-8.7%** (`-0.93 b/tok`) |
| FineWeb English `gpt2` (`67.11 MB` `u16`) | 45.42 | 54.14 | 43.31 | **39.30** | **-9.3%** (`-0.96 b/tok`) |
| Python and C/C++ code `o200k_base` (`51.36 MB` `u32`) | 10.35 | 21.12 | **9.13** | 9.22 | `+1.0%` (`+0.06 b/tok`) |

On natural language (`o200k_base` `u32` and `gpt2` `u16`), frequency-rank remapping plus ULEB128 recovers roughly two-thirds of the gap over plain dictionary `zstd`, and `tokpack`'s bigram + token-LZ + rANS stage cuts another `8.7% to 9.3%` (`-0.93 to -0.96 bits/tok`). On repetitive source code, `rank_remap + ULEB128 + zstd_dict` edges 4K `tokpack` by `1.0%` because zstd matches longer multi-line boilerplate than `tokpack`'s 17-token LZ cap.

Component ablation inside `tokpack` (`benchmarks/bench_ablation.py --components` on `129.18 MB` FineWeb `o200k_base`): `raw` `32.00 b/tok` -> `rans_order0` `16.55 b/tok` -> log-bucketed literals `11.47 b/tok` (`-5.07`) -> `+tiered bigram` (`51.0%` hit rate) `10.36 b/tok` (`-1.11`) -> `+intra-block LZ77` (`bigram_lz`) `9.75 b/tok` (`-0.61`). Note: `rans_order0` (`16.55 b/tok`) sits above the `11.29 b/tok` ideal order-0 bound on 200k-vocab `uint32` because it encodes only a top-`K` rANS table plus raw `uint32` escapes for tail IDs; `bigram_lz` replaces raw escapes with frequency-ranked log-bucketed literals (`11.47 b/tok`), then exploits token bigrams and intra-block repeats to beat the order-0 bound by `1.54 b/tok`.

### Remote HTTP / S3 coalesced range streaming (`benchmarks/bench_remote_range.py`)

Measured over a bandwidth-throttled local HTTP/1.1 `Range` server (`cache_blocks=0`, `100` random `16K`-token windows on `129.18 MB` FineWeb `o200k_base`, bit-exact verified):

| Bandwidth Cap | `raw_http_range` (`6.55 MB` fetched) | `zstd_block_4k` (`3.76 MB` fetched) | **`tokpack_remote` (`2.42 MB` fetched, `-63.0%`)** |
| --- | ---: | ---: | ---: |
| `50 MB/s` | `8.81 M tok/s` (`0.186s`) | `11.77 M tok/s` (`1.34x`) | **`13.45 M tok/s` (`1.53x` faster than raw)** |
| `100 MB/s` | `14.05 M tok/s` (`0.117s`) | `15.80 M tok/s` (`1.12x`) | **`16.99 M tok/s` (`1.21x` faster than raw)** |

On small unaligned `2K`-token windows across `4K` blocks (`200` windows), `3x` block read amplification makes `zstd_block_4k` fetch `+37.7%` *more* bytes than raw (`2.26` versus `1.64 MB`), while `tokpack_remote` still fetches `-11.4%` fewer bytes than raw (`1.45 MB`).

Live internet concurrency test from a Google Cloud Colab VM (`2` vCPUs, `28.9 MB/s` HF Hub link) against [`SANTHOSHSACHIN/fineweb-tokpack-sample`](https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample) (`cache_blocks=0`, `16K`-token random windows, `100%` bit-exact verified against local decode):

| Threads | Windows (`16K`) | HTTP Reqs | Egress (MB) | Raw `u32` (MB) | Saved | p50 (ms) | p95 (ms) | p99 (ms) | Agg M tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 10 | 0.24 | 0.66 | `-63.4%` | 248.7 | 303.5 | 333.0 | 0.05 |
| 4 | 40 | 40 | 0.97 | 2.62 | `-63.0%` | 228.0 | 494.4 | 597.2 | 0.18 |
| 8 | 80 | 80 | 1.94 | 5.24 | `-62.9%` | 214.3 | 293.0 | 471.9 | 0.35 |
| 16 | 160 | 160 | 3.90 | 10.49 | `-62.8%` | 215.4 | 315.6 | 511.3 | 0.65 |

Zero-download time-to-first-16K-batch was `1.42s` (`4` HTTP requests, `2.19 MB` including the 1-time model header), and `16` concurrent readers scaled cleanly to `0.65 M tok/s` with flat `215 ms` p50 latency and exact 1:1 coalesced HTTP requests per window.

End-to-end live GPU training on Google Colab **NVIDIA L4** (`121.8M`-param `o200k_base` GPT, `bf16`, `50` steps x `4 x 1024`, `8.7 MB/s` HF Hub link, bit-exact batch tensors verified across all arms):

| Arm | Time to 1st Step | Total Wall (`50` steps) | Network Egress | Final Loss |
| --- | ---: | ---: | ---: | ---: |
| Remote `tokpack` (1-worker, sync RTT-bound) | `13.44s` | `99.50s` | `3.38 MB` (`200` reqs) | `49.1251` |
| **Remote `tokpack` (`4`-worker `DataLoader`)** | **`4.27s`** | **`19.06s`** | **streamed (`0 MB` disk)** | **`49.1302`** |
| **Download `.tpk` + local `TpkMemmap`** | **`4.76s`** | **`16.36s` (`11.84s` train)** | **`39.34 MB`** | **`49.1276`** |
| Raw `uint32` (with est. `129.18 MB` dl) | `15.09s` | `26.67s` | `129.18 MB` | `49.1324` |
| Raw `uint32` (already on disk) | `0.24s` | `11.81s` | `0.00 MB` | `49.1324` |

On a real GPU step (`231.6 ms` p50), local `TpkMemmap` (`11.84s`) matches raw `np.memmap` (`11.81s`) within `0.25%`. Streaming directly from Hugging Face Hub with `num_workers=4` starts training `3.5x` faster (`4.27s` vs `15.09s`) and finishes `50` steps `1.4x` faster (`19.06s` vs `26.67s`) than downloading raw `uint32` first, using zero local shard storage.

### Shard-size scaling (FineWeb `o200k_base`, `uint32`, 4K blocks)

Each `.tpk` shard embeds its own model section (~`850 to 960 KB` compressed on 200k-vocab `uint32` shards). Use shards of at least `10M` tokens (`40 MB` raw) to amortize model overhead.

| Tokens | Raw `u32` (MB) | `tokpack` (MB) | bits/tok | Stored model (KiB) | Model share | `zstd_4k` l=3 (MB) | vs `zstd_4k` l=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 4.00 | 1.50 | 11.96 | 254.3 | 17.42% | 1.83 | -18.2% |
| 5,000,000 | 20.00 | 6.69 | 10.71 | 830.9 | 12.71% | 9.18 | -27.1% |
| 10,000,000 | 40.00 | 12.71 | 10.17 | 876.7 | 7.06% | 18.38 | -30.9% |
| 32,294,297 | 129.18 | 39.34 | 9.75 | 939.2 | 2.44% | 59.42 | -33.8% |
| 288,522,240 | 1154.09 | 344.60 | 9.55 | ~960 | ~0.28% | 530.83 | -35.1% |

### Legacy 50k-vocab `uint16` (`gpt2`, `67.11 MB` raw, `33,554,432` tokens)

| Codec | Size (MB) | % Raw `u16` | bits/tok | Encode | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `byte_shuffle + zstd_block_4k` (l=3) | 53.99 | 80.45% | 12.87 | 0.34s | 298.1 | 149.05 | Yes |
| `zstd_block_4k` (l=3) | 49.64 | 73.97% | 11.84 | 0.39s | 688.9 | 344.45 | Yes |
| `brotli_block_4k` (l=6) | 49.57 | 73.86% | 11.82 | 2.28s | 112.9 | 56.45 | Yes |
| `zstd_block_4k` (l=19) | 48.84 | 72.78% | 11.65 | 5.53s | 656.1 | 328.05 | Yes |
| `tokpack` (`rans_order0`, 4K) | 48.36 | 72.06% | 11.53 | 0.17s | 589.1 | 294.55 | Yes |
| `zstd_dict_block_4k` (l=19, 112 KiB dict) | 46.47 | 69.24% | 11.08 | 6.86s | 616.2 | 308.10 | Yes |
| `order0_shannon_bound` (ideal) | 46.35 | 69.07% | 11.05 | - | - | - | - |
| `zstd_whole` (l=19) | 40.45 | 60.28% | 9.64 | 16.67s | 536.3 | 268.15 | No |
| **`tokpack` (`bigram_lz`, 4K blocks)** | **39.30** | **58.57%** | **9.37** | **0.84s** | **271.1** | **135.55** | **Yes** |
| **`tokpack` (`bigram_lz`, 16K blocks)** | **38.94** | **58.03%** | **9.29** | **0.86s** | **281.1** | **140.55** | **Yes** |
| `xz_whole` (preset=6) | 38.25 | 57.00% | 9.12 | 33.38s | 57.9 | 28.95 | No |

Reproduce the full hostile suite on your own machine:

```bash
python benchmarks/bench_layer1.py --download-fineweb-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --include-hostile
```

Full logs, RSS numbers, seek-latency measurements, DataLoader timings, and multi-domain runs live in [NOTES.md](NOTES.md).

## Why byte-plane splitting plus `zstd` fails on tokens

Byte-plane transposing (Blosc or Bitshuffle style) works on smooth numeric arrays where adjacent integers share high bytes. BPE token IDs are arbitrary discrete indices. Splitting a `uint16` or `uint32` token across separate byte planes breaks the joint token identity and breaks cross-token phrase matches.

On real FineWeb tokens, byte-plane splitting plus `zstd_block_4k` made `uint16` 8.8% worse (`53.99 MB` versus `49.64 MB`) and barely changed `uint32` (`528.89 MB` versus `530.83 MB`). On Python and C/C++ code, it made `uint32` 15.9% worse (`15.47 MB` versus `13.35 MB`).

`tokpack` (`bigram_lz`, `CodecId = 2`) compresses token IDs directly inside each independent block:

1. **Frequency-ranked log-bucketed literals:** Maps the active vocabulary by descending unigram frequency. The top 1,024 tokens code directly; rare tokens code as `(sub_bucket, extra_bits)` in `10 to 23` bits rather than 32-bit `u32` escapes.
2. **Tiered variable-K bigram table:** Stores up to 64 common successors for hot prefix tokens. Together with the frequency-ranked vocabulary map, the compressed model section is `~940 to 980 KB` on 200k-vocab `uint32` shards, amortizing to `2.4%` at 32M tokens and `< 0.3%` on 1 GB shards.
3. **Token-aligned intra-block LZ77:** Matches repeated `2 to 17`-token phrases inside each block.
4. **4-way interleaved rANS:** Encodes the event stream (`<= 1,160` symbols, 64 KB `DecodeTable`) and LZ distance codes (`8 KB` `DecodeTable`) into independent blocks indexed by a footer `BlockIndex`.

```mermaid
flowchart LR
    H["Header (65 B)\nmagic TPK1, version 1, dtype, codec, SHA-256"] --> M["Model Section\nFreqModel (CodecId 1) or BigramLzModel (CodecId 2)"]
    M --> B["Independent Block Payloads\nBlock 0 | Block 1 | ... | Block N-1"]
    B --> I["Footer BlockIndex\n(N+1) x u64 byte offsets"]
    I --> T["footer_offset (u64)"]
```

See [docs/FORMAT.md](docs/FORMAT.md) for the exact binary specification.

## Install

Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64`) on Python `3.10 to 3.13` are published to PyPI:

```bash
pip install tokpack
pip install "tokpack[torch]"
```

To build from source (requires Rust `1.80+` and Python `3.10+`):

```bash
git clone https://github.com/sandy-sachin7/tokpack.git
cd tokpack
uv venv
source .venv/bin/activate
uv pip install maturin numpy
maturin develop --release
uv pip install ".[torch,dev,bench]"
```

## Quickstart

### Python API

```python
import numpy as np
import tokpack

tokens = np.random.default_rng(0).integers(0, 200_019, size=100_000, dtype=np.uint32)

# Encode a NumPy array (or a raw .bin shard via tokpack.encode_bin)
meta = tokpack.encode_array(tokens, "shard.tpk", vocab_size=200_019, block_tokens=4096)
print(meta["codec"], meta["compressed_bytes"], meta["sha256"][:12])

# O(1) block lookup + single-block decode over mmap
shard = tokpack.TpkShard("shard.tpk")
assert shard.verify()
block0 = shard.read_block(0)               # zero-copy writable np.ndarray
window = shard.read_range(4090, 2048)      # crosses block boundaries transparently
```

### Training integrations

#### nanoGPT `np.memmap`-compatible view

`TpkMemmap` implements a read-only 1-D subset of `np.memmap` (`len`, `dtype`, `shape`, `ndim`, `size`, `nbytes`, integer and slice indexing, and `__array__`). Slices decode only the blocks they intersect and return standard NumPy arrays. `open_memmap` caches opened `TpkShard` readers by real path and file stat metadata (and clears automatically across `fork()`), so nanoGPT's open-per-batch `get_batch` pattern does not re-parse the shard model on every step:

```python
import numpy as np
import torch
import tokpack

data = tokpack.open_memmap("train.tpk")  # read-only 1-D np.memmap-compatible view
ix = torch.randint(len(data) - 1024, (16,))
x = torch.stack([torch.from_numpy((data[int(i) : int(i) + 1024]).astype(np.int64)) for i in ix])
```

See [examples/nanogpt_memmap_dropin.py](examples/nanogpt_memmap_dropin.py) for a runnable bit-exact comparison against `np.memmap`.

#### Hugging Face `datasets` and `Trainer`

Stream a pre-tokenized Hugging Face `Dataset` or `IterableDataset` into bounded-RAM shards with `encode_hf_shards` (recommended for multi-hundred-GB corpora), or pack a single shard with `encode_hf_dataset` (spools rows to disk in fixed-size chunks before encoding one shard). Then pass `TpkDataset(..., return_dict=True)` directly to `Trainer`. `labels` equals `input_ids` (unshifted), matching Hugging Face causal LM models that shift labels internally:

```python
import tokpack
from tokpack import TpkDataset

shards = tokpack.encode_hf_shards(
    tokenized_hf_dataset,
    "shards/",
    vocab_size=200_019,
    shard_tokens=100_000_000,
    column="input_ids",
    eos_token_id=199_999,
)

train_ds = TpkDataset([s["path"] for s in shards], seq_len=2048, return_dict=True)
# Each item is {"input_ids": LongTensor(2048), "labels": LongTensor(2048)}
```

#### Megatron-LM `.bin`/`.idx` lossless converter

Convert existing Megatron-LM / GPT-NeoX `MMapIndexedDataset` shards (`MMIDIDX\x00\x00`, `uint16` or `int32`) to `.tpk` and back bit-for-bit (preserving exact `.idx` document boundaries):

```python
from tokpack.megatron import megatron_to_tpk, tpk_to_megatron

megatron_to_tpk("fineweb_text_document", "fineweb.tpk", vocab_size=200_019)
tpk_to_megatron("fineweb.tpk", "restored_document", src_idx="fineweb_text_document.idx")
```

#### `llm.c` / `modded-nanogpt` `.bin` converter and drop-in loader

Convert `llm.c` / `modded-nanogpt` (`fineweb10B`, 1,024-byte header, magic `20240520` `uint16`/`uint32` or Llama-3 `20240801`) shards to `.tpk` and back bit-for-bit, or replace `_load_data_shard` with `load_llmc_tokens` to read either `.bin` or `.tpk` transparently:

```python
from tokpack.llmc import llmc_to_tpk, tpk_to_llmc, load_llmc_tokens

llmc_to_tpk("fineweb_train_000001.bin", "fineweb_train_000001.tpk")
tokens = load_llmc_tokens("fineweb_train_000001.tpk")  # TpkMemmap (or np.memmap for .bin)
tpk_to_llmc("fineweb_train_000001.tpk", "restored.bin")
```

See [examples/modded_nanogpt_dropin.py](examples/modded_nanogpt_dropin.py).

#### Remote HTTP / S3 / Hugging Face Hub range streaming

Stream random token windows directly from any HTTP `Range`-capable URL (S3 presigned URLs, GCS, R2, or Hugging Face Hub `resolve/main/...`) without downloading the shard first. Adjacent missing blocks coalesce into a single HTTP `Range` request and decode in Rust via `_TpkBlockDecoder` with an optional LRU decoded-block cache:

```python
import tokpack

url = "https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample/resolve/main/fineweb_o200k_32m.tpk"
with tokpack.open_remote(url, cache_blocks=64) as shard:
    window = shard[1_000_000 : 1_016_384]  # 16K-token slice via coalesced HTTP Range + Rust decode
    print(window.shape, window.dtype, shard.stats)
```

Try it directly against the live [`SANTHOSHSACHIN/fineweb-tokpack-sample`](https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample) shard (`32.29M` FineWeb `o200k_base` tokens, `129.18 MB` raw -> `39.34 MB` `.tpk`): 5 random 16K-token slices fetch `121.5 KB` over 5 coalesced Range requests versus `327.7 KB` raw (`-62.9%` steady-state egress).

### PyTorch `DataLoader`

`TpkDataset` loads PyTorch lazily (so non-PyTorch callers stay under `85 MB` peak RSS), opens shards per worker, and checks `os.getpid()` for both `fork` and `spawn` workers.

```python
from torch.utils.data import DataLoader
from tokpack import TpkDataset

dataset = TpkDataset(["shard_000.tpk", "shard_001.tpk"], seq_len=2048)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

for batch in loader:
    # batch.shape == (16, 2048), batch.dtype == torch.int64
    ...
```

See [examples/pytorch_training_loop.py](examples/pytorch_training_loop.py) for a runnable script.

### CLI

```bash
# Compress a raw little-endian token shard (default codec: bigram_lz)
tokpack encode fineweb_000.bin fineweb_000.tpk --dtype uint32 --vocab-size 200019 --block-tokens 4096

# Inspect shard metadata without decoding blocks
tokpack inspect fineweb_000.tpk --json

# Verify bit-exact SHA-256 integrity across all blocks in parallel
tokpack verify fineweb_000.tpk

# Stream-decode back to raw .bin with incremental SHA-256 check and atomic replace
tokpack decode fineweb_000.tpk fineweb_000_restored.bin
```

### Rust crate

```rust
use std::path::Path;
use tokpack_core::{write_u32_file_with_codec, CodecId, TpkReader};

let path = Path::new("shard.tpk");
write_u32_file_with_codec(path, &tokens, 200_019, 4096, CodecId::BigramLzRans)?;

let reader = TpkReader::open(path)?;
reader.verify_sha256()?;

let mut window = Vec::new();
reader.read_range_u32(4090, 2048, &mut window)?;
```

## Development and testing

```bash
cargo fmt --check
PYO3_PYTHON=.venv/bin/python cargo test --workspace
PYO3_PYTHON=.venv/bin/python cargo clippy --workspace --all-targets -- -D warnings
maturin develop --release
pytest tests/python/test_tokpack.py -v
```

Untrusted `.tpk` parsing is covered in CI by 2,000 deterministic mutation cases (`reader::tests::test_deterministic_mutation_fuzz_2000`) and adversarial header/OOM tests. To run libFuzzer on nightly Rust:

```bash
cargo +nightly fuzz run fuzz_tpk_reader
```

## Roadmap

Layer 1 (`tokpack` v0.2.0) is published on PyPI with prebuilt wheels, golden vectors, fuzzing, and training integrations. Remaining optional Layer 1 items:

1. **Optional block cache and batched `__getitems__`:** Evaluate a per-shard decoded-block cache and batched reads in `TpkDataset` against `benchmarks/bench_dataloader.py`.
2. **Coalesced HTTP and S3 range reader:** Stream multi-block ranges from object storage using the footer `BlockIndex` (see [docs/FORMAT.md](docs/FORMAT.md)) once external training pipelines adopt `.tpk`.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

- Binary container specification: [docs/FORMAT.md](docs/FORMAT.md)
- Format compatibility and governance policy: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)
- Standalone pure-Python reference decoder: [reference/tpk_ref_decode.py](reference/tpk_ref_decode.py) and [tests/vectors/](tests/vectors/)
- Cold-cache NVMe Google Colab benchmark: [Open in Google Colab](https://colab.research.google.com/github/sandy-sachin7/tokpack/blob/main/benchmarks/colab_cold_cache_nvme.ipynb) ([benchmarks/colab_cold_cache_nvme.ipynb](benchmarks/colab_cold_cache_nvme.ipynb))
- Phase 2 compressed-domain training research (FLOP-matched 3-arm Colab Pro notebook): [research/layer2_compressed_training/README.md](research/layer2_compressed_training/README.md)
- Engineering and benchmark log: [NOTES.md](NOTES.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
