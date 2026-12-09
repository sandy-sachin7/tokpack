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
