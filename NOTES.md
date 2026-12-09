# Engineering & Research Notes

Periodic log of decisions, benchmarks, dead ends, and milestones for `tokzip`.

## 2026-12-10 — Project Kickoff & Architecture Lock

- **Problem split:** Separated lossless dataset compression into two distinct layers:
  - **Layer 1 (Storage & Streaming):** Compress pre-tokenized `uint16`/`uint32` streams on disk/RAM and decode on the fly. Strictly zero accuracy loss (SHA-256 verified).
  - **Layer 2 (Compressed-Domain Training):** Shorten training sequences directly using learnable lossless representations to cut activation VRAM and $O(N^2)$ attention FLOPs.
- **Hardware split:** Local AMD Ryzen 5 5600H (6c/12t, 22 GiB RAM, GTX 1650 4 GB) for Rust codec dev and CPU benchmarks; Google Colab Pro (L4/A100) for Layer 2 50M–124M training runs.
- **Approach selected:** Approach 1 — Rust core codec (`PyO3`/`maturin`) + PyTorch `DataLoader` first, then Layer 2 experiments dogfooding Layer 1.
- **Key v1 decisions (post builder-review):**
  - Local/`mmap` I/O in v1 with a range-request-compatible footer index for v2 HTTP/S3 streaming.
  - Hard Layer 1 gate: beat block-seekable `zstd` (4K–16K blocks), `lz4`, and `snappy` on size at >= 500 MB/s single-core decode; track whole-shard `zstd` as reference.
  - Layer 2 Arm B locked to Static 16-bit Equal-Info Windows (`uint16` tokens) so autoregressive generation and exact byte-level BPB remain valid.
  - Layer 2 trains all arms to matched training FLOPs on non-repeating FineWeb text, logging held-out BPB along bytes seen, FLOPs, and wall-clock time.
- **Next:** Finalize Layer 1 implementation plan and run the 5-metric baseline benchmark harness on a 1 GB FineWeb shard before tuning the rANS model.

## 2026-12-10 — Layer 1 Benchmark Harness & Synthetic Zipfian 64 MB (preliminary offline baseline)

- **Harness:** Implemented `benchmarks/bench_layer1.py` comparing `raw_u16`/`raw_u32`, `lz4` (`lz4.frame`), `snappy` (`cramjam.snappy`), `zstd_block_4k` (level-3 frames matched to `block_tokens` + 8 B/block offset index + 8 B trailer), `zstd_whole_l3`, `zstd_whole_l19`, and `tokzip` across compression ratio, 1T/MT decode throughput (`MB/s` = `10^6 B/s`, using a hoisted `ThreadPoolExecutor` over block ranges for MT), 1,000-iteration random 4K-token seek latency (`p50`/`p99` ms, `N/A` for non-seekable codecs), isolated child-process `/proc/self/clear_refs` + `VmHWM` Peak RSS & RSS delta, and full-stream `SHA-256` bit-exactness.
- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --synthetic-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --seed 42 --seek-iters 1000`
- **Dataset:** `synthetic_zipf_s1.07_64MiB`, `33,554,432` `uint16` tokens (`67.11 MB`), `cpus=12`.

| Codec | Size (MB) | % Raw | B/tok | bits/tok | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 2.000 | 16.00 | 15827.3 | N/A | 0.0017 | 0.0046 | 64.9 | 87.1 | PASS |
| `lz4` | 65.02 | 96.89% | 1.938 | 15.50 | 716.1 | N/A | N/A | N/A | 190.9 | 213.4 | PASS |
| `snappy` | 67.12 | 100.01% | 2.000 | 16.00 | 1475.5 | N/A | N/A | N/A | 129.2 | 153.5 | PASS |
| `zstd_block_4k` | 48.13 | 71.72% | 1.434 | 11.47 | 661.1 | 1982.5 | 0.0270 | 0.0356 | 46.2 | 81.3 | PASS |
| `zstd_whole_l3` | 47.09 | 70.17% | 1.403 | 11.23 | 694.6 | N/A | N/A | N/A | 109.9 | 132.6 | PASS |
| `zstd_whole_l19` | 45.15 | 67.27% | 1.345 | 10.76 | 906.8 | N/A | N/A | N/A | 108.3 | 131.0 | PASS |
| `tokzip` | 42.67 | 63.58% | 1.272 | 10.17 | 325.5 | 1437.9 | 0.0495 | 0.0667 | 41.5 | 573.5 | PASS |

- **Findings:**
  - **Size & exactness:** `tokzip` compressed to `42.67 MB` (`63.58%` of raw, `1.272 B/tok`), beating `zstd_block_4k` (`71.72%`), `lz4` (`96.89%`), `snappy` (`100.01%`), and even whole-shard `zstd_whole_l19` (`67.27%`). All 7 codecs passed `SHA-256` verification.
  - **Memory:** `tokzip` had the lowest streaming decode RSS delta (`41.5 MB`), vs `108.3–190.9 MB` for whole-shard codecs. Total `Peak RSS` (`573.5 MB`) for `tokzip` is dominated by eager `import torch` via `tokzip.dataset`.
  - **Decode speed gap:** On 1T sequential `read_block(i)` from Python, `tokzip` decoded at `325.5 MB/s` (`1437.9 MB/s` MT via pooled `read_block(i)` across 12 threads; `959.8 MB/s` via full-shard Rayon `read_all()`), below the `>= 500 MB/s` single-core target and slower than `zstd_block_4k` (`661.1 MB/s` 1T, `1982.5 MB/s` MT). Seek latency (`0.0495 ms` p50, `0.0667 ms` p99) is ~1.8x `zstd_block_4k` (`0.0270 ms` p50).
- **Next:** Run `benchmarks/bench_layer1.py --download-fineweb-mb 256` (or `--input <fineweb_shard.bin>`) outside sandbox on a real FineWeb tokenized shard and append the results below.

## 2026-12-10 — Task 7: Single-Lookup `DecodeSlot` Table & Lazy `torch` Import

- **Changes:**
  - Replaced the 3-array per-token rANS decode lookup (`cum2sym` -> `freqs` -> `cdfs` + per-token invariant branches) with a pre-validated immutable `DecodeTable` (`Box<[DecodeSlot]>`, 8 B/slot = 128 KB at `prob_bits = 14`, zero `unsafe`, LLVM bounds-check elision via `(s as usize) & mask` and 8-byte `u64` batch refill check in `decode_lanes_fast`).
  - Wired `TzpReader::open` to build `DecodeTable` once per non-empty shard and decode via `decode_block_{u16,u32}_fast`, with zero `.tzp` wire-format changes.
  - Lazy-loaded `TzpDataset` via PEP 562 module `__getattr__` in `python/tokzip/__init__.py` and added a `os.getpid()` fork guard in `python/tokzip/dataset.py`.
- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --synthetic-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --seed 42 --seek-iters 1000`
- **Before / After (`tokzip` on `synthetic_zipf_s1.07_64MiB`, 33,554,432 tokens, `cpus=12`):**

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Size (MB / % Raw) | 42.67 (63.58%) | 42.67 (63.58%) | 0.0% (wire-identical) |
| 1T Dec (MB/s) | 325.5 | 600.5 | +84.5% (`>= 500 MB/s` gate PASS) |
| MT Dec (MB/s, pooled) | 1437.9 | 1512.7 | +5.2% |
| `read_all()` (MB/s, Rayon) | 959.8 | 1084.8 | +13.0% |
| Seek p50 (ms) | 0.0495 | 0.0267 | -46.1% (faster than `zstd_block_4k` 0.0272 ms) |
| Seek p99 (ms) | 0.0667 | 0.0328 | -50.8% (faster than `zstd_block_4k` 0.0397 ms) |
| Peak RSS (MB) | 573.5 | 77.3 | -86.5% (-496.2 MB; lowest of all codecs) |
| RSS Δ (MB) | 41.5 | 41.8 | ~flat |
| SHA-256 | PASS | PASS | bit-exact |

| Codec | Size (MB) | % Raw | B/tok | bits/tok | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 2.000 | 16.00 | 14380.9 | N/A | 0.0013 | 0.0020 | 64.4 | 86.7 | PASS |
| `lz4` | 65.02 | 96.89% | 1.938 | 15.50 | 706.5 | N/A | N/A | N/A | 191.1 | 213.7 | PASS |
| `snappy` | 67.12 | 100.01% | 2.000 | 16.00 | 1520.7 | N/A | N/A | N/A | 128.8 | 153.1 | PASS |
| `zstd_block_4k` | 48.13 | 71.72% | 1.434 | 11.47 | 652.8 | 2030.7 | 0.0272 | 0.0397 | 46.0 | 81.0 | PASS |
| `zstd_whole_l3` | 47.09 | 70.17% | 1.403 | 11.23 | 702.6 | N/A | N/A | N/A | 110.0 | 132.7 | PASS |
| `zstd_whole_l19` | 45.15 | 67.27% | 1.345 | 10.76 | 934.4 | N/A | N/A | N/A | 108.3 | 131.1 | PASS |
| `tokzip` | 42.67 | 63.58% | 1.272 | 10.17 | 600.5 | 1512.7 | 0.0267 | 0.0328 | 41.8 | 77.3 | PASS |

## 2026-12-10 — Real 64 MiB FineWeb GPT-2 Benchmark & Final-Review Hardening

- **Units:** All size, throughput, and memory columns below use decimal MB (`1 MB = 10^6 B`).
- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --input /tmp/fineweb_real_64mib.bin --dtype uint16 --vocab-size 50257 --block-tokens 4096`
- **Dataset:** `/tmp/fineweb_real_64mib.bin`, `33,554,432` real FineWeb GPT-2 `uint16` tokens (`67.11 MB`), `cpus=12`.

| Codec | Size (MB) | % Raw | B/tok | bits/tok | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 2.000 | 16.00 | 14534.6 | N/A | 0.0012 | 0.0017 | 67.7 | 91.2 | PASS |
| `lz4` | 61.03 | 90.94% | 1.819 | 14.55 | 673.5 | N/A | N/A | N/A | 195.4 | 219.3 | PASS |
| `snappy` | 63.98 | 95.33% | 1.907 | 15.25 | 1161.8 | N/A | N/A | N/A | 131.4 | 157.2 | PASS |
| `zstd_block_4k` | 49.64 | 73.97% | 1.479 | 11.84 | 664.9 | 1926.0 | 0.0270 | 0.0437 | 49.5 | 86.4 | PASS |
| `zstd_whole_l3` | 48.63 | 72.46% | 1.449 | 11.59 | 480.8 | N/A | N/A | N/A | 116.3 | 140.2 | PASS |
| `zstd_whole_l19` | 40.45 | 60.28% | 1.206 | 9.64 | 363.0 | N/A | N/A | N/A | 108.6 | 132.5 | PASS |
| `tokzip` | 48.36 | 72.06% | 1.441 | 11.53 | 579.5 | 1431.7 | 0.0377 | 0.0537 | 49.5 | 86.8 | PASS |

- **Rayon `read_all()` throughput:** `984.8 MB/s`.
- **Scientific insight:** On real FineWeb GPT-2 tokens, `tokzip`'s token-native order-0 rANS (`48.36 MB`, `11.53 bits/tok`) beats both `zstd_block_4k` (`49.64 MB`, `11.84 bits/tok`) and `zstd_whole_l3` (`48.63 MB`, `11.59 bits/tok`) on size while decoding faster (`579.5 MB/s` 1T vs `480.8 MB/s` for `zstd_whole_l3` and `363.0 MB/s` for `zstd_whole_l19`) and using half the peak RSS (`86.8 MB` vs `132.5–219.3 MB` for whole-shard codecs). Byte-level `zstd` splits each 16-bit token across unaligned low/high bytes, wasting entropy in level-3/4K-block mode; meanwhile `zstd_whole_l19` drops to `40.45 MB` (`9.64 bits/tok`) by exploiting multi-token phrases and collocations across a large sliding window (losing seekability and falling to `363.0 MB/s`). That `1.89 bits/tok` gap between order-0 (`11.53`) and `zstd_whole_l19` (`9.64`) motivates v1.1 `CodecId = 2` (order-1 bigram / token-LZ) inside each 4K-token block.
