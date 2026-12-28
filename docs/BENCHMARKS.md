# Benchmarks

Measured on an AMD Ryzen 5 5600H (6 cores, 12 threads, 22 GiB RAM) unless noted otherwise. All sizes use decimal megabytes (`1 MB = 10^6 B`). Every codec passed full-stream SHA-256 verification against the uncompressed input.

All stored sizes are self-contained and include headers, block indexes, dictionaries, and models. Sharing one external `zstd` dictionary across many shards would save at most `0.6 to 1.0 MB` per shard (`~0.5%` on 129 MB shards, `< 0.1%` on 1.15 GB shards), leaving the compression gap intact.

## Contents

- [Full adversarial baselines on FineWeb `o200k_base` (129.18 MB)](#full-adversarial-baselines-on-fineweb-o200k_base-12918-mb)
- [1.15 GB FineWeb shard (`o200k_base`, `uint32`)](#115-gb-fineweb-shard-o200k_base-uint32)
- [Block-size sweep (`4K` to `256K` tokens, 1 MiB `zstd` dict)](#block-size-sweep-4k-to-256k-tokens-1-mib-zstd-dict)
- [Multi-domain results and UTF-8 chunk sweep](#multi-domain-results-and-utf-8-chunk-sweep)
- [AllenAI OLMo-2 (`dolma2-tokenizer`) public benchmarks](#allenai-olmo-2-dolma2-tokenizer-public-benchmarks)
- [PyTorch `DataLoader`, nanoGPT `get_batch`, and cold-cache NVMe](#pytorch-dataloader-nanogpt-get_batch-and-cold-cache-nvme)
- [Attribution ablation and internal component breakdown](#attribution-ablation-and-internal-component-breakdown)
- [Remote HTTP/S3 coalesced range streaming and NVIDIA L4 training](#remote-https3-coalesced-range-streaming-and-nvidia-l4-training)
- [v1.5 streaming engine (`DistributedTpkLoader`, Rust async vs Python vs raw HTTP)](#v15-streaming-engine-distributedtpkloader-rust-async-vs-python-vs-raw-http)
- [Multimodal RVQ and Video VQ (`CodecId = 3`)](#multimodal-rvq-and-video-vq-codecid--3)
- [Shard-size scaling](#shard-size-scaling)
- [Legacy 50k-vocab `uint16` (`gpt2`)](#legacy-50k-vocab-uint16-gpt2)
- [Why byte-plane splitting plus `zstd` underperforms on tokens](#why-byte-plane-splitting-plus-zstd-underperforms-on-tokens)

## Full adversarial baselines on FineWeb `o200k_base` (129.18 MB)

Input: `129.18 MB` raw `u32`, `32,294,297` tokens, `150.30 MB` UTF-8, 4K blocks. Modern tokenizers (GPT-4o `o200k_base`, Llama-3 128k, Qwen 152k, Gemma 256k) exceed 65,536 tokens and store raw arrays as `uint32`. `tokpack` embeds a `961.8 KB` compressed model section; `zstd_dict_block_4k` and `utf8_zstd_dict_block_l19` each embed a `604.2 KB` (`590 KiB`) trained dictionary (and `1,024 KiB` in the block-size sweep below).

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

## 1.15 GB FineWeb shard (`o200k_base`, `uint32`)

Input: `288,522,240` tokens, `1,154.09 MB` raw `u32`, `1.34 GB` UTF-8.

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

The 1.15 GB run used a `112 KiB` `zstd` dictionary and predates the 18-bit packing (`649.18 MB` exact at 18 bits/tok) and seekable UTF-8 baselines measured on the `129.18 MB` shard above.

## Block-size sweep (`4K` to `256K` tokens, 1 MiB `zstd` dict)

Measured on the `129.18 MB` FineWeb `o200k_base` shard. `zstd` receives a `1,024 KiB` dictionary (larger than `tokpack`'s `939.2 KiB` stored model).

| Block tokens | `zstd` l=3 (MB) | `zstd` l=19 (MB) | `zstd` dict 1 MiB l=19 (MB) | `tokpack` `bigram_lz` (MB) | vs `zstd` l=3 | vs `zstd` dict 1 MiB | `tokpack` Seek p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 59.42 | 56.95 | 49.47 | 39.34 | -33.8% | -20.5% | 0.0675 |
| 16,384 | 57.67 | 54.20 | 48.28 | 38.98 | -32.4% | -19.3% | 0.1263 |
| 65,536 | 56.59 | 51.98 | 48.01 | 39.02 | -31.1% | -18.7% | 0.4775 |
| 262,144 | 55.98 | 49.66 | 47.68 | 39.04 | -30.3% | -18.1% | 1.9104 |

## Multi-domain results and UTF-8 chunk sweep

Tokenized with `o200k_base` (`uint32`), 4K blocks:

| Corpus | Raw `u32` (MB) | 18-bit pack (MB) | `zstd_4k` l=3 (MB) | `zstd_dict_4k` 590 KiB l=19 (MB) | Seekable UTF-8 `zstd_dict` l=19 (MB) | Whole UTF-8 `zstd` l=19 (MB) | **`tokpack` 4K (MB)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | 129.18 | 72.66 | 59.42 | 49.87 | 49.80 | 44.63 | **39.34** |
| Python and C/C++ code (`12.84M` tok) | 51.36 | 28.89 | 13.35 | 10.35 | 9.58 | 7.83 | **9.22** |
| Multilingual Wiki (`7.24M` tok, 6 langs) | 28.97 | 16.29 | 14.90 | 11.87 | 11.42 | 9.34 | **9.45** |

At 4K-token granularity, `tokpack` beats seekable chunked UTF-8 `zstd -19` (590 KiB dictionary) by `21.0%` on FineWeb English, `17.3%` on 6-language Wikipedia, and `3.7%` on Python and C/C++ code (`9.22 MB` versus `9.58 MB`).

Sweeping UTF-8 chunk sizes to `64 KiB` and `256 KiB` (590 KiB dictionary, `zstd -19`, SHA-256 verified):

| Corpus | UTF-8 `16 KiB` / `tokpack` 4K (MB) | UTF-8 `64 KiB` / `tokpack` 16K (MB) | UTF-8 `256 KiB` / `tokpack` 64K (MB) |
| --- | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | `49.80` / **39.34** (`-21.0%`) | `49.11` / **38.98** (`-20.6%`) | `48.65` / **39.02** (`-19.8%`) |
| Python and C/C++ code (`12.84M` tok) | `9.53` / **9.22** (`-3.3%`) | `8.94` / **8.83** (`-1.2%`) | `8.77` / **8.70** (`-0.8%`) |

On FineWeb English, 4K-block `tokpack` (`39.34 MB`) beats `256 KiB` seekable UTF-8 chunks (`48.65 MB`) by `19.1%`. On repetitive source code, `64 KiB` and `256 KiB` UTF-8 chunks beat 4K `tokpack` (`9.22 MB`) by `3.0% to 4.9%` and nearly tie matched `tokpack` block sizes (`0.8% to 1.2%`), while non-seekable whole-file `utf8_zstd` l=19 reaches `7.83 MB`. For code corpora, the practical reason to choose `tokpack` over chunked UTF-8 is exact token-offset seeking and zero runtime retokenization (`183.4 M tok/s` decode versus `5.17 M tok/s` single-core `tiktoken`).

## AllenAI OLMo-2 (`dolma2-tokenizer`) public benchmarks

Measured on public AllenAI OLMo-2 pre-tokenized `uint32` shards using `dolma2-tokenizer`:

| Corpus | Tokens | Raw `u32` (MB) | **`tokpack` (MB)** | bits/tok | vs raw `u32` | vs seekable `zstd -3` | vs seekable `zstd -19` + 112 KiB dict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMo-2 DCLM | `32M` | 128.00 | **38.20** | 9.55 | `-70.2%` | `-32.8%` | `-21.9%` |
| OLMo-2 StarCoder | `8M` | 32.00 | **7.31** | 7.31 | `-77.2%` | `-20.7%` | `-7.6%` |

`OLMo-core` `NumpyFSLDataset` HTTP Range integration (Draft PR `allenai/Olmo-core#1033`): across `64` shuffled instances at `40 ms` RTT, `tokpack` achieved exact `1:1` steady-state HTTP requests per instance, `-71.3%` steady-state egress at `seq_len=4096`, and `64/64` `torch.equal` parity against raw `.npy` reads.

## PyTorch `DataLoader`, nanoGPT `get_batch`, and cold-cache NVMe

Measured with [benchmarks/bench_dataloader.py](../benchmarks/bench_dataloader.py) on the `129.18 MB` FineWeb `o200k_base` shard (`32,294,297` tokens, 4K blocks, 1 warm-up pass + 3 timed repeats, bit-exact verified against `np.memmap`):

| Workload | `raw_memmap` (`129.18 MB`) | `zstd_block_4k` (`59.42 MB`) | `tokpack` (`39.34 MB`) |
| --- | ---: | ---: | ---: |
| `DataLoader` (`shuffle=False`, 4 workers, `16 x 2048`) | `67.24 M tok/s` (`0.480s`) | `61.80 M tok/s` (`0.523s`) | `50.75 M tok/s` (`0.636s`) |
| `DataLoader` (`shuffle=True`, 4 workers, `16 x 2048`) | `66.13 M tok/s` (`0.488s`) | `62.96 M tok/s` (`0.513s`) | `52.13 M tok/s` (`0.619s`) |
| nanoGPT `get_batch` kept-open (`16 x 1024`) | `0.294 ms/batch` (`53.24 M tok/s`) | - | `1.890 ms/batch` (`8.57 M tok/s`) |
| nanoGPT `get_batch` open-per-batch (`16 x 1024`, default cache) | `0.509 ms/batch` (`30.15 M tok/s`) | - | `1.938 ms/batch` (`8.34 M tok/s`) |
| nanoGPT `get_batch` open-per-batch (`16 x 1024`, `cache=False`) | - | - | `4.985 ms/batch` (`3.24 M tok/s`) |

Calling `tokpack.open_memmap` on every step without caching adds `~3.1 ms/batch` to re-parse the `~960 KB` model section. The built-in PID- and stat-safe LRU shard cache removes that overhead (`1.938 ms/batch` versus `1.890 ms/batch` kept-open). While `1.94 ms` is `3.8x` slower than raw `np.memmap` (`0.51 ms`), both are negligible against a GPU training step of `100 to 500+ ms`.

Reproduce:

```bash
python benchmarks/bench_dataloader.py --synthetic-mb 64 --dtype uint32 --vocab-size 200019
```

On a larger-than-RAM Google Colab VM (`2` vCPUs, `13.61 GB` RAM, `19.00 GB` raw `uint32` = `4.75B` `o200k_base` tokens across 19 shards; [benchmarks/colab_cold_cache_nvme.ipynb](../benchmarks/colab_cold_cache_nvme.ipynb) / [Open in Google Colab](https://colab.research.google.com/github/sandy-sachin7/tokpack/blob/main/benchmarks/colab_cold_cache_nvme.ipynb)), `tokpack` shrinks the corpus to **`5.66 GB` (`29.8%` of raw, fitting entirely in RAM)** versus `8.74 GB` for `zstd_block_4k`. On first-read cold persistent disk (`posix_fadvise(DONTNEED)`), `tokpack` edged raw `np.memmap` (`1.13` versus `0.96 M tok/s`, `+17.7%`); once host/hypervisor disk cache warmed, raw `np.memmap` led (`12.97 to 21.57 M tok/s` versus `6.17 to 8.15 M tok/s` on 2 vCPUs).

## Attribution ablation and internal component breakdown

To isolate how much compression comes from frequency-rank remapping alone versus `tokpack`'s bigram table, intra-block token LZ77, and rANS coder, [benchmarks/bench_ablation.py](../benchmarks/bench_ablation.py) benchmarks self-contained seekable 4K-token blocks (including rank-map header, 590 KiB `zstd` dictionary, and block index; SHA-256 verified):

| Corpus (4K seekable blocks) | `zstd_dict_4k` l=19 (MB) | `rank_remap + uleb128` raw (MB) | `rank_remap + uleb128 + zstd_dict` l=19 (MB) | **`tokpack` `bigram_lz` (MB)** | `tokpack` vs remapped `zstd_dict` |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb English `o200k_base` (`129.18 MB` `u32`) | 49.87 | 53.18 | 43.09 | **39.34** | **-8.7%** (`-0.93 b/tok`) |
| FineWeb English `gpt2` (`67.11 MB` `u16`) | 45.42 | 54.14 | 43.31 | **39.30** | **-9.3%** (`-0.96 b/tok`) |
| Python and C/C++ code `o200k_base` (`51.36 MB` `u32`) | 10.35 | 21.12 | **9.13** | 9.22 | `+1.0%` (`+0.06 b/tok`) |

On natural language (`o200k_base` `u32` and `gpt2` `u16`), frequency-rank remapping plus ULEB128 recovers roughly two-thirds of the gap over plain dictionary `zstd`, and `tokpack`'s bigram + token-LZ + rANS stage cuts another `8.7% to 9.3%` (`-0.93 to -0.96 bits/tok`). On repetitive source code, `rank_remap + ULEB128 + zstd_dict` edges 4K `tokpack` by `1.0%` because `zstd` matches longer multi-line boilerplate than `tokpack`'s 17-token LZ cap.

Component ablation inside `tokpack` (`benchmarks/bench_ablation.py --components` on `129.18 MB` FineWeb `o200k_base`):

| Stage | bits/tok | Delta vs prior |
| --- | ---: | ---: |
| `raw_u32` | 32.00 | - |
| `rans_order0` | 16.55 | -15.45 |
| Log-bucketed literals | 11.47 | -5.07 |
| + Tiered bigram (`51.0%` hit rate) | 10.36 | -1.11 |
| + Intra-block LZ77 (`bigram_lz`) | 9.75 | -0.61 |

`rans_order0` (`16.55 b/tok`) sits above the `11.29 b/tok` ideal order-0 bound on 200k-vocab `uint32` because it encodes only a top-`K` rANS table plus raw `uint32` escapes for tail IDs. `bigram_lz` replaces raw escapes with frequency-ranked log-bucketed literals (`11.47 b/tok`), then exploits token bigrams and intra-block repeats to beat the order-0 bound by `1.54 b/tok`.

## Remote HTTP/S3 coalesced range streaming and NVIDIA L4 training

Measured with [benchmarks/bench_remote_range.py](../benchmarks/bench_remote_range.py) over a bandwidth-throttled local HTTP/1.1 `Range` server (`cache_blocks=0`, `100` random `16K`-token windows on `129.18 MB` FineWeb `o200k_base`, bit-exact verified):

| Bandwidth Cap | `raw_http_range` (`6.55 MB` fetched) | `zstd_block_4k` (`3.76 MB` fetched) | **`tokpack_remote` (`2.42 MB` fetched, `-63.0%`)** |
| --- | ---: | ---: | ---: |
| `50 MB/s` | `8.81 M tok/s` (`0.186s`) | `11.77 M tok/s` (`1.34x`) | **`13.45 M tok/s` (`1.53x` faster than raw)** |
| `100 MB/s` | `14.05 M tok/s` (`0.117s`) | `15.80 M tok/s` (`1.12x`) | **`16.99 M tok/s` (`1.21x` faster than raw)** |

On small unaligned `2K`-token windows across `4K` blocks (`200` windows), `3x` block read amplification makes `zstd_block_4k` fetch `+37.7%` more bytes than raw (`2.26` versus `1.64 MB`), while `tokpack_remote` fetches `-11.4%` fewer bytes than raw (`1.45 MB`).

Live internet concurrency test from a Google Cloud Colab VM (`2` vCPUs, `28.9 MB/s` HF Hub link) against [`SANTHOSHSACHIN/fineweb-tokpack-sample`](https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample) (`cache_blocks=0`, `16K`-token random windows, `100%` bit-exact verified against local decode):

| Threads | Windows (`16K`) | HTTP Reqs | Egress (MB) | Raw `u32` (MB) | Saved | p50 (ms) | p95 (ms) | p99 (ms) | Agg M tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 10 | 0.24 | 0.66 | `-63.4%` | 248.7 | 303.5 | 333.0 | 0.05 |
| 4 | 40 | 40 | 0.97 | 2.62 | `-63.0%` | 228.0 | 494.4 | 597.2 | 0.18 |
| 8 | 80 | 80 | 1.94 | 5.24 | `-62.9%` | 214.3 | 293.0 | 471.9 | 0.35 |
| 16 | 160 | 160 | 3.90 | 10.49 | `-62.8%` | 215.4 | 315.6 | 511.3 | 0.65 |

Zero-download time-to-first-16K-batch was `1.42s` (`4` HTTP requests, `2.19 MB` including the 1-time model header), and `16` concurrent readers scaled to `0.65 M tok/s` with flat `215 ms` p50 latency and exact 1:1 coalesced HTTP requests per window.

End-to-end live GPU training on Google Colab **NVIDIA L4** (`121.8M`-param `o200k_base` GPT, `bf16`, `std=0.02` init, `50` steps x `4 x 1024`, all 50 batch tensors SHA-256 verified bit-exact across all arms):

| Arm | Time to 1st Step | Total Wall (`50` steps) | Local Disk | 50-Batch SHA-256 | Step 1 -> 50 Loss |
| --- | ---: | ---: | ---: | --- | ---: |
| **Remote `tokpack` (`4`-worker `DataLoader`)** | **`4.88s`** | **`20.31s`** | **`0.00 MB`** | `5809b619177b18b3` | `12.34 -> 7.96` |
| **Download `.tpk` + local `TpkMemmap`** | **`7.82s`** | **`19.54s` (`11.96s` train)** | **`39.34 MB`** | `5809b619177b18b3` | `12.34 -> 7.96` |
| Local raw `uint32` `np.memmap` | `0.24s` | `12.00s` | `129.18 MB` | `5809b619177b18b3` | `12.34 -> 7.96` |

All three arms received the exact same 50-batch token stream (`5809b619177b18b3`) and converged identically (`12.3404 -> 7.9575/7.9576`, matching `ln(200,019) = 12.21` at init). On L4 compute, local `TpkMemmap` (`11.96s`) matched raw `np.memmap` (`12.00s`) at `30.5%` of the disk footprint, and live 4-worker HF Hub streaming started training in `4.88s` with `0 MB` local shard disk.

## v1.5 streaming engine (`DistributedTpkLoader`, Rust async vs Python vs raw HTTP)

Measured with [benchmarks/bench_streaming_engine.py](../benchmarks/bench_streaming_engine.py) on a `64.00 MB` synthetic Zipfian `uint32` shard (`16,000,000` tokens, `vocab_size=200019`, `block_tokens=4096`, `23.68 MB` `.tpk` = `37.0%` of raw) over a local threaded HTTP/1.1 `Range` server with `steps=16`, `batch_size=4`, `seq_len=4096`, `prefetch_batches=4`, and `cache_blocks=64`. Every arm runs in its own subprocess for isolated `VmHWM` peak RSS.

At `40 ms` simulated per-request RTT:

| Arm | Open Reqs | Open (MB) | Open (ms) | Throughput (M tok/s) | p50 (ms) | p95 (ms) | Total Reqs | Steady (MB) | Steady vs Raw | Total (MB) | Peak RSS (MB) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rust` | 3 | 1.368 | 133.0 | 0.483 | 0.36 | 120.09 | 67 | 0.369 | 35.2% | 1.736 | 578.5 | PASS |
| `python` | 2 | 2.163 | 98.7 | 0.051 | 329.43 | 331.76 | 127 | 0.721 | 68.7% | 2.883 | 573.7 | PASS |
| `raw` | 1 | 0.000 | 50.3 | 0.099 | 164.36 | 165.17 | 65 | 1.049 | 100.0% | 1.049 | 568.5 | PASS |

At `0 ms` RTT (loopback):

| Arm | Open Reqs | Open (MB) | Open (ms) | Throughput (M tok/s) | p50 (ms) | p95 (ms) | Total Reqs | Steady (MB) | Steady vs Raw | Total (MB) | Peak RSS (MB) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rust` | 3 | 1.368 | 11.3 | 11.913 | 0.41 | 3.69 | 83 | 0.461 | 44.0% | 1.829 | 578.0 | PASS |
| `python` | 2 | 2.163 | 18.2 | 5.267 | 3.04 | 3.43 | 127 | 0.721 | 68.7% | 2.883 | 573.7 | PASS |
| `raw` | 1 | 0.000 | 6.7 | 10.486 | 1.54 | 1.79 | 65 | 1.049 | 100.0% | 1.049 | 568.6 | PASS |

At `40 ms` RTT, `backend="rust"` uses non-blocking background prefetch (`wait=False`) with in-flight block deduplication so network I/O overlaps with caller execution, running `9.5x` faster than `backend="python"` (`0.483` vs `0.051 M tok/s`, `0.36` vs `329.43 ms` p50) and `4.9x` faster than sequential raw HTTP `Range` (`0.099 M tok/s`, `164.36 ms` p50), with `0.369 MB` steady-state egress (`35.2%` of raw `1.049 MB`, `-64.8%`) and `67` total requests (vs `65` raw). At `0 ms` loopback RTT, `rust` reaches `11.913 M tok/s` (`0.41 ms` p50), ahead of sequential `raw` (`10.486 M tok/s`, `1.54 ms` p50). Note that the `python` backend fires a single background prefetch thread with `wait=False` and does not deduplicate in-flight requests across foreground reads, so it issues `127` requests (`0.721 MB` steady egress) in this short benchmark. Total 16-step egress exceeds raw (`165.6%` for `rust`, `275.0%` for `python` at `40 ms` RTT; `174.4%` and `275.0%` at `0 ms` RTT) because this short run only reads `262,144` tokens and does not amortize the one-time shard open model fetch (`1.368 MB` exact for `rust`, `2.163 MB` speculative 2 MiB window for `python`). All arms matched bit-exactly (`torch.equal` true for `rust==raw`, `python==raw`, and `rust==python`).

Reproduce:

```bash
NO_PROXY=127.0.0.1,localhost python benchmarks/bench_streaming_engine.py --synthetic-mb 64 --rtt-ms 40
NO_PROXY=127.0.0.1,localhost python benchmarks/bench_streaming_engine.py --synthetic-mb 64 --rtt-ms 0
```

On a `32.00 MB` synthetic Zipfian `uint32` shard (`8,000,000` tokens, `12.34 MB` `.tpk` = `38.6%` of raw) at `40 ms` RTT (`steps=16`, `batch_size=4`, `seq_len=4096`, `prefetch_batches=4`, `cache_blocks=64`):

| Arm | Open Reqs | Open (MB) | Open (ms) | Throughput (M tok/s) | p50 (ms) | p95 (ms) | Total Reqs | Steady (MB) | Steady vs Raw | Total (MB) | Peak RSS (MB) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rust` | 3 | 1.356 | 136.2 | 0.698 | 1.59 | 52.53 | 71 | 0.391 | 37.3% | 1.747 | 578.6 | PASS |
| `python` | 2 | 2.163 | 99.2 | 0.052 | 326.25 | 328.43 | 127 | 0.718 | 68.5% | 2.881 | 573.6 | PASS |
| `raw` | 1 | 0.000 | 46.1 | 0.100 | 163.09 | 166.48 | 65 | 1.049 | 100.0% | 1.049 | 568.5 | PASS |

Total egress vs raw: `rust=166.6%`, `python=274.8%`, `raw=100.0%`. Bit-exact check: `rust==raw: True`, `python==raw: True`, `rust==python: True`.

## Multimodal RVQ and Video VQ (`CodecId = 3`)

Measured with [benchmarks/bench_multimodal.py](../benchmarks/bench_multimodal.py) against seekable `zstd` block compression (`l=3` and `l=19`):

### Audio RVQ (`uint16`, `[100000, 8]`, `vocab=2048`, `800,000` tokens, `1,600,000 B` raw)

| Format | Bytes | Bits/Tok | Ratio | Decode (M tok/s) | Seek (ms) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `raw` | 1,600,000 | 16.00 | 1.00x | - | - | OK |
| `zstd_block (l=3)` | 1,202,877 | 12.03 | 1.33x | 135.9 | 0.013 | - |
| `zstd_block (l=19)` | 1,183,558 | 11.84 | 1.35x | 122.2 | 0.014 | - |
| **`tokpack (CodecId=3)`** | **1,141,537** | **11.42** | **1.40x** | **399.9** | **0.041** | **OK** |

### Audio RVQ (`uint32`, `[100000, 8]`, `vocab=2048`, `800,000` tokens, `3,200,000 B` raw)

| Format | Bytes | Bits/Tok | Ratio | Decode (M tok/s) | Seek (ms) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `raw` | 3,200,000 | 32.00 | 1.00x | - | - | OK |
| `zstd_block (l=3)` | 1,542,058 | 15.42 | 2.08x | 74.0 | 0.024 | - |
| `zstd_block (l=19)` | 1,426,105 | 14.26 | 2.24x | 63.4 | 0.029 | - |
| **`tokpack (CodecId=3)`** | **1,141,537** | **11.42** | **2.80x** | **352.3** | **0.032** | **OK** |

### Video VQ (`uint32`, `[2000, 16, 16]`, `vocab=16384`, `512,000` tokens, `2,048,000 B` raw)

| Format | Bytes | Bits/Tok | Ratio | Decode (M tok/s) | Seek (ms) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `raw` | 2,048,000 | 32.00 | 1.00x | - | - | OK |
| `zstd_block (l=3)` | 250,371 | 3.91 | 8.18x | 169.3 | 0.033 | - |
| `zstd_block (l=19)` | 206,738 | 3.23 | 9.91x | 258.1 | 0.024 | - |
| **`tokpack (CodecId=3)`** | **175,317** | **2.74** | **11.68x** | **496.8** | **0.102** | **OK** |

Against seekable `zstd_block (l=19)`, `CodecId=3` reduces stored size by `3.6%` on Audio RVQ `uint16`, `20.0%` on Audio RVQ `uint32`, and `15.2%` on Video VQ `uint32`, with `1.9x` to `5.6x` faster single-thread decode.

Reproduce:

```bash
python benchmarks/bench_multimodal.py
```

## Shard-size scaling

FineWeb `o200k_base`, `uint32`, 4K blocks. Each `.tpk` shard embeds its own model section (~`850 to 960 KB` compressed on 200k-vocab `uint32` shards). Use shards of at least `10M` tokens (`40 MB` raw) to amortize model overhead.

| Tokens | Raw `u32` (MB) | `tokpack` (MB) | bits/tok | Stored model (KiB) | Model share | `zstd_4k` l=3 (MB) | vs `zstd_4k` l=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 4.00 | 1.50 | 11.96 | 254.3 | 17.42% | 1.83 | -18.2% |
| 5,000,000 | 20.00 | 6.69 | 10.71 | 830.9 | 12.71% | 9.18 | -27.1% |
| 10,000,000 | 40.00 | 12.71 | 10.17 | 876.7 | 7.06% | 18.38 | -30.9% |
| 32,294,297 | 129.18 | 39.34 | 9.75 | 939.2 | 2.44% | 59.42 | -33.8% |
| 288,522,240 | 1154.09 | 344.60 | 9.55 | ~960 | ~0.28% | 530.83 | -35.1% |

## Legacy 50k-vocab `uint16` (`gpt2`)

Input: `67.11 MB` raw `u16`, `33,554,432` tokens.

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

Reproduce the full hostile suite:

```bash
python benchmarks/bench_layer1.py --download-fineweb-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --include-hostile
```

Full logs, RSS numbers, seek-latency measurements, DataLoader timings, and multi-domain runs live in [NOTES.md](../NOTES.md).

## Why byte-plane splitting plus `zstd` underperforms on tokens

Byte-plane transposing (Blosc or Bitshuffle style) works on smooth numeric arrays where adjacent integers share high bytes. BPE token IDs are arbitrary discrete indices. Splitting a `uint16` or `uint32` token across separate byte planes breaks the joint token identity and breaks cross-token phrase matches.

On real FineWeb tokens, byte-plane splitting plus `zstd_block_4k` made `uint16` 8.8% worse (`53.99 MB` versus `49.64 MB`) and barely changed `uint32` (`528.89 MB` versus `530.83 MB`). On Python and C/C++ code, it made `uint32` 15.9% worse (`15.47 MB` versus `13.35 MB`).
