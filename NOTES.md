# Engineering & Research Notes

Periodic log of decisions, benchmarks, dead ends, and milestones for `tokpack`.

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

- **Harness:** Implemented `benchmarks/bench_layer1.py` comparing `raw_u16`/`raw_u32`, `lz4` (`lz4.frame`), `snappy` (`cramjam.snappy`), `zstd_block_4k` (level-3 frames matched to `block_tokens` + 8 B/block offset index + 8 B trailer), `zstd_whole_l3`, `zstd_whole_l19`, and `tokpack` across compression ratio, 1T/MT decode throughput (`MB/s` = `10^6 B/s`, using a hoisted `ThreadPoolExecutor` over block ranges for MT), 1,000-iteration random 4K-token seek latency (`p50`/`p99` ms, `N/A` for non-seekable codecs), isolated child-process `/proc/self/clear_refs` + `VmHWM` Peak RSS & RSS delta, and full-stream `SHA-256` bit-exactness.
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
| `tokpack` | 42.67 | 63.58% | 1.272 | 10.17 | 325.5 | 1437.9 | 0.0495 | 0.0667 | 41.5 | 573.5 | PASS |

- **Findings:**
  - **Size & exactness:** `tokpack` compressed to `42.67 MB` (`63.58%` of raw, `1.272 B/tok`), beating `zstd_block_4k` (`71.72%`), `lz4` (`96.89%`), `snappy` (`100.01%`), and even whole-shard `zstd_whole_l19` (`67.27%`). All 7 codecs passed `SHA-256` verification.
  - **Memory:** `tokpack` had the lowest streaming decode RSS delta (`41.5 MB`), vs `108.3–190.9 MB` for whole-shard codecs. Total `Peak RSS` (`573.5 MB`) for `tokpack` is dominated by eager `import torch` via `tokpack.dataset`.
  - **Decode speed gap:** On 1T sequential `read_block(i)` from Python, `tokpack` decoded at `325.5 MB/s` (`1437.9 MB/s` MT via pooled `read_block(i)` across 12 threads; `959.8 MB/s` via full-shard Rayon `read_all()`), below the `>= 500 MB/s` single-core target and slower than `zstd_block_4k` (`661.1 MB/s` 1T, `1982.5 MB/s` MT). Seek latency (`0.0495 ms` p50, `0.0667 ms` p99) is ~1.8x `zstd_block_4k` (`0.0270 ms` p50).
- **Next:** Run `benchmarks/bench_layer1.py --download-fineweb-mb 256` (or `--input <fineweb_shard.bin>`) outside sandbox on a real FineWeb tokenized shard and append the results below.

## 2026-12-10 — Task 7: Single-Lookup `DecodeSlot` Table & Lazy `torch` Import

- **Changes:**
  - Replaced the 3-array per-token rANS decode lookup (`cum2sym` -> `freqs` -> `cdfs` + per-token invariant branches) with a pre-validated immutable `DecodeTable` (`Box<[DecodeSlot]>`, 8 B/slot = 128 KB at `prob_bits = 14`, zero `unsafe`, LLVM bounds-check elision via `(s as usize) & mask` and 8-byte `u64` batch refill check in `decode_lanes_fast`).
  - Wired `TpkReader::open` to build `DecodeTable` once per non-empty shard and decode via `decode_block_{u16,u32}_fast`, with zero `.tpk` wire-format changes.
  - Lazy-loaded `TpkDataset` via PEP 562 module `__getattr__` in `python/tokpack/__init__.py` and added a `os.getpid()` fork guard in `python/tokpack/dataset.py`.
- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --synthetic-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --seed 42 --seek-iters 1000`
- **Before / After (`tokpack` on `synthetic_zipf_s1.07_64MiB`, 33,554,432 tokens, `cpus=12`):**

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
| `tokpack` | 42.67 | 63.58% | 1.272 | 10.17 | 600.5 | 1512.7 | 0.0267 | 0.0328 | 41.8 | 77.3 | PASS |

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
| `tokpack` | 48.36 | 72.06% | 1.441 | 11.53 | 579.5 | 1431.7 | 0.0377 | 0.0537 | 49.5 | 86.8 | PASS |

- **Rayon `read_all()` throughput:** `984.8 MB/s`.
- **Scientific insight:** On real FineWeb GPT-2 tokens, `tokpack`'s token-native order-0 rANS (`48.36 MB`, `11.53 bits/tok`) beats both `zstd_block_4k` (`49.64 MB`, `11.84 bits/tok`) and `zstd_whole_l3` (`48.63 MB`, `11.59 bits/tok`) on size while decoding faster (`579.5 MB/s` 1T vs `480.8 MB/s` for `zstd_whole_l3` and `363.0 MB/s` for `zstd_whole_l19`) and using half the peak RSS (`86.8 MB` vs `132.5–219.3 MB` for whole-shard codecs). Byte-level `zstd` splits each 16-bit token across unaligned low/high bytes, wasting entropy in level-3/4K-block mode; meanwhile `zstd_whole_l19` drops to `40.45 MB` (`9.64 bits/tok`) by exploiting multi-token phrases and collocations across a large sliding window (losing seekability and falling to `363.0 MB/s`). That `1.89 bits/tok` gap between order-0 (`11.53`) and `zstd_whole_l19` (`9.64`) motivates v1.1 `CodecId = 2` (order-1 bigram / token-LZ) inside each 4K-token block.

## 2026-12-10 — Layer 1.5 `tokpack_v2` (`bigram_lz`) vs `zstd_whole_l19` on Real 64 MiB FineWeb

- **Harness:** Updated `benchmarks/bench_layer1.py` to benchmark 8 codecs (`raw_u16`/`raw_u32`, `lz4`, `snappy`, `zstd_block_4k` using `--block-tokens`, `zstd_whole_l3`, `zstd_whole_l19`, `tokpack_v1` [`rans_order0`], `tokpack_v2` [`bigram_lz`]) with uniform decimal MB (`1 MB = 10^6 B`), isolated `/proc/self/clear_refs` + `VmHWM` memory measurement, pooled MT streaming, disjoint warm-up seeks, and full-stream SHA-256 verification.
- **Dataset:** `/tmp/fineweb_real_64mib.bin`, `33,554,432` real FineWeb GPT-2 `uint16` tokens (`67.11 MB`), `cpus=12`.

### `block_tokens = 4096`

- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --input /tmp/fineweb_real_64mib.bin --dtype uint16 --vocab-size 50257 --block-tokens 4096 --seed 42 --seek-iters 1000`

| Codec | Size (MB) | % Raw | B/tok | bits/tok | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 2.000 | 16.00 | 15440.6 | N/A | 0.0012 | 0.0017 | 67.7 | 91.3 | PASS |
| `lz4` | 61.03 | 90.94% | 1.819 | 14.55 | 700.4 | N/A | N/A | N/A | 196.0 | 220.0 | PASS |
| `snappy` | 63.98 | 95.33% | 1.907 | 15.25 | 1249.5 | N/A | N/A | N/A | 132.2 | 158.0 | PASS |
| `zstd_block_4k` | 49.64 | 73.97% | 1.479 | 11.84 | 676.2 | 2074.1 | 0.0265 | 0.0348 | 50.1 | 87.1 | PASS |
| `zstd_whole_l3` | 48.63 | 72.46% | 1.449 | 11.59 | 688.0 | N/A | N/A | N/A | 116.9 | 141.0 | PASS |
| `zstd_whole_l19` | 40.45 | 60.28% | 1.206 | 9.64 | 536.3 | N/A | N/A | N/A | 108.7 | 132.9 | PASS |
| `tokpack_v1` | 48.36 | 72.06% | 1.441 | 11.53 | 589.1 | 1531.5 | 0.0269 | 0.0335 | 49.5 | 87.0 | PASS |
| `tokpack_v2` | 39.30 | 58.57% | 1.171 | 9.37 | 254.8 | 1320.8 | 0.0627 | 0.0872 | 42.5 | 80.0 | PASS |

- **Rayon full-shard `read_all()` throughput:** `tokpack_v1 = 1105.2 MB/s`, `tokpack_v2 = 864.4 MB/s`.
- **Encode time (MT):** `tokpack_v1 = 0.17s (393.4 MB/s)`, `tokpack_v2 = 0.84s (79.6 MB/s)`, `zstd_whole_l19 = 16.67s (4.0 MB/s)`.

### `block_tokens = 16384` (note: `zstd_block_4k` row uses `block_tokens = 16384` here)

- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --input /tmp/fineweb_real_64mib.bin --dtype uint16 --vocab-size 50257 --block-tokens 16384 --seed 42 --seek-iters 1000`

| Codec | Size (MB) | % Raw | B/tok | bits/tok | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 2.000 | 16.00 | 22776.2 | N/A | 0.0024 | 0.0045 | 68.1 | 91.8 | PASS |
| `lz4` | 61.03 | 90.94% | 1.819 | 14.55 | 703.5 | N/A | N/A | N/A | 196.4 | 220.2 | PASS |
| `snappy` | 63.98 | 95.33% | 1.907 | 15.25 | 1251.7 | N/A | N/A | N/A | 132.4 | 158.2 | PASS |
| `zstd_block_4k` | 49.84 | 74.26% | 1.485 | 11.88 | 939.6 | 6362.7 | 0.0746 | 0.0834 | 50.5 | 87.5 | PASS |
| `zstd_whole_l3` | 48.63 | 72.46% | 1.449 | 11.59 | 682.4 | N/A | N/A | N/A | 117.2 | 141.3 | PASS |
| `zstd_whole_l19` | 40.45 | 60.28% | 1.206 | 9.64 | 537.6 | N/A | N/A | N/A | 108.7 | 132.8 | PASS |
| `tokpack_v1` | 48.21 | 71.84% | 1.437 | 11.49 | 633.5 | 4098.6 | 0.1038 | 0.1593 | 49.4 | 86.8 | PASS |
| `tokpack_v2` | 38.94 | 58.03% | 1.161 | 9.29 | 269.5 | 2072.5 | 0.2381 | 0.3844 | 42.1 | 79.6 | PASS |

- **Rayon full-shard `read_all()` throughput:** `tokpack_v1 = 1091.1 MB/s`, `tokpack_v2 = 868.8 MB/s`.
- **Encode time (MT):** `tokpack_v1 = 0.17s (393.0 MB/s)`, `tokpack_v2 = 0.86s (78.0 MB/s)`, `zstd_whole_l19 = 16.22s (4.1 MB/s)`.

- **Findings (`tokpack_v2` vs `tokpack_v1` vs `zstd_whole_l19`):**
  - **Size & encode speed:** `tokpack_v2` compresses real FineWeb tokens to `39.30 MB` (`58.57%` raw, `9.37 bits/tok`) at 4K blocks and `38.94 MB` (`58.03%` raw, `9.29 bits/tok`) at 16K blocks — beating non-seekable `zstd_whole_l19` (`40.45 MB`, `60.28%`, `9.64 bits/tok`) by `1.15 MB` (`-0.27 bits/tok`) at 4K and `1.51 MB` (`-0.35 bits/tok`) at 16K, and beating `tokpack_v1` (`48.36 MB`) by `9.06 MB` (`-2.16 bits/tok`) while encoding ~20x faster than `zstd_whole_l19` (`0.84s` vs `16.67s`).
  - **Memory & seekability:** `tokpack_v2` achieves the lowest streaming memory of all codecs (`42.5 MB` RSS Δ, `80.0 MB` Peak RSS vs `132.9 MB` for `zstd_whole_l19`) while preserving O(1) random-access block seeks (`0.0627 ms` p50, `0.0872 ms` p99 at 4K blocks).
  - **1T decode gap (honest assessment):** `tokpack_v2` decodes at `254.8 MB/s` 1T (`269.5 MB/s` at 16K) — below the `>= 500 MB/s` single-thread gate (whereas `tokpack_v1` hits `589.1 MB/s` 1T). Multi-threaded decode remains fast (`1320.8 MB/s` pooled MT and `864.4 MB/s` Rayon `read_all()` at 4K; `2072.5 MB/s` pooled MT at 16K), making `tokpack_v2` well-suited for `DataLoader` training pipelines while leaving single-core Stage-2 bigram/LZ decode optimization as clear follow-up work if `>= 500 MB/s` 1T is required for `v2`.

## 2026-12-10 — Task 5: Stage 2 Decode Perf Pass (`FastV2U16Tables`, Register `prev`, 64-bit `BitReader`)

- **Changes (zero wire-format change, zero `unsafe`, Rust 1.80 MSRV):**
  - Added pre-validated immutable `FastV2U16Tables` (`rank_to_tok_u16`, `entries_u16`, `packed_rows` packing `(start << 7) | len`, cutting hot `u16` tables from ~1.63 MB to ~890 KB) built once in `TpkReader::open` via `BigramLzModel::build_fast_u16_tables()`.
  - Added `decode_block_v2_u16_fast` / `decode_stage2_u16_fast` keeping `prev` in a local register, binary-splitting the hot event dispatch on `ev >= BASE_LIT` (at most 2 branches per event), and eliminating per-token `vocab_size` / `u16::try_from` checks.
  - Upgraded `BitReader::read_bits` (`#[inline(always)]`) to 64-bit little-endian word refills (`u64::from_le_bytes`, branchless `pos += (63 - bits) >> 3`, `bits |= 56`) when `pos + 8 <= data.len()`.
  - Dropped `tok_to_rank` after Stage 1 and switched Stage 2 encode to `analyzed_blocks.into_par_iter()` in `writer.rs`.
- **Before / After (`tokpack_v2` on `/tmp/fineweb_real_64mib.bin`, `33,554,432` tokens, `cpus=12`):**

| Config | Metric | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| `block_tokens = 4096` | 1T Dec (MB/s) | 254.8 | 271.1 | +6.4% |
| `block_tokens = 4096` | MT Dec (MB/s, pooled) | 1320.8 | 1374.6 | +4.1% |
| `block_tokens = 4096` | `read_all()` (MB/s, Rayon) | 864.4 | 885.9 | +2.5% |
| `block_tokens = 4096` | Seek p50 / p99 (ms) | 0.0627 / 0.0872 | 0.0584 / 0.0768 | -6.9% / -11.9% |
| `block_tokens = 4096` | RSS Δ / Peak RSS (MB) | 42.5 / 80.0 | 41.3 / 78.9 | -1.2 / -1.1 MB |
| `block_tokens = 16384` | 1T Dec (MB/s) | 269.5 | 281.1 | +4.3% |
| `block_tokens = 16384` | MT Dec (MB/s, pooled) | 2072.5 | 2225.1 | +7.4% |
| `block_tokens = 16384` | `read_all()` (MB/s, Rayon) | 868.8 | 904.9 | +4.2% |
| `block_tokens = 16384` | Seek p50 / p99 (ms) | 0.2381 / 0.3844 | 0.2279 / 0.2762 | -4.3% / -28.1% |
| `block_tokens = 16384` | RSS Δ / Peak RSS (MB) | 42.1 / 79.6 | 41.0 / 78.5 | -1.1 / -1.1 MB |

- **Remaining bottleneck:** Even after eliminating Stage 2 table/branch overhead, `tokpack_v2` 1T decode (`271.1–281.1 MB/s`) remains bounded by Stage 1 running two 4-lane rANS passes (`events` + `dist_codes`) plus per-block Python buffer handoff, confirming `tokpack_v2` is best paired with multi-threaded `DataLoader` / `read_all()` (`885.9–2225.1 MB/s`) while `tokpack_v1` covers `>= 500 MB/s` 1T workloads.

## 2026-12-10 — Hostile Baselines & 1.15 GB Modern 200k-Vocab `uint32` (`o200k_base`) FineWeb Benchmarks

Ran the full adversarial baseline suite (`order0_shannon_bound`, `byte_shuffle + zstd_block_4k` at levels 3 and 19, `zstd_dict_block_4k` with a 112 KB trained dictionary, `brotli_block_4k`, `brotli_whole`, and `xz_whole` preset 6) across both legacy 50k `uint16` (`gpt2`) and modern 200k `uint32` (`o200k_base`) real FineWeb corpora. All codecs passed full-stream SHA-256 verification.

### 1.15 GB `o200k_base` (`200,019` vocab, `uint32`, `288,522,240` tokens, `1,154.09 MB` raw `u32`, `1,341.1 MB` UTF-8)

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode (12t) | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `order0_shannon_bound` (ideal) | 407.67 | 35.32% | 11.30 | 2.43 | - | N/A | - |
| `zstd_block_4k (l=3)` | 530.83 | 46.00% | 14.72 | 3.17 | 0.92s | 580.2 | Yes |
| `byte_shuffle + zstd_block_4k (l=3)` | 528.89 | 45.83% | 14.66 | 3.16 | 0.90s | 393.5 | Yes |
| `zstd_block_4k (l=19)` | 508.74 | 44.08% | 14.11 | 3.03 | 30.74s | 594.2 | Yes |
| `zstd_whole (l=3)` | 498.21 | 43.17% | 13.81 | 2.97 | 2.19s | 803.6 | No |
| `brotli_block_4k (l=6)` | 489.39 | 42.40% | 13.57 | 2.92 | 18.61s | 161.4 | Yes |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 458.70 | 39.75% | 12.72 | 2.74 | 43.04s | 516.0 | Yes |
| `zstd_whole (l=19)` | 397.04 | 34.40% | 11.01 | 2.37 | 123.58s | 521.4 | No |
| `tokpack` (`bigram_lz`, 4K) | 344.60 | 29.86% | 9.55 | 2.06 | 11.04s | 481.7 | Yes |
| `tokpack` (`bigram_lz`, 16K) | 341.31 | 29.57% | 9.46 | 2.04 | 11.48s | 509.2 | Yes |

### 129.17 MB `o200k_base` (`32,292,864` `uint32` tokens, `150.3 MB` UTF-8) including `xz_whole`

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `order0_shannon_bound` (ideal) | 45.58 | 35.29% | 11.29 | 2.43 | - | N/A | - |
| `tokpack` (`rans_order0`, 4K) | 66.79 | 51.70% | 16.54 | 3.55 | 0.24s | 1001.2 | Yes |
| `zstd_block_4k (l=3)` | 59.41 | 46.00% | 14.72 | 3.16 | 0.70s | 818.3 | Yes |
| `byte_shuffle + zstd_block_4k (l=3)` | 59.20 | 45.83% | 14.67 | 3.15 | 0.41s | 463.5 | Yes |
| `byte_shuffle + zstd_block_4k (l=19)` | 57.39 | 44.43% | 14.22 | 3.05 | 16.50s | 500.3 | Yes |
| `byte_shuf + zstd_dict_blk_4k (l=19)` | 57.12 | 44.22% | 14.15 | 3.04 | 11.87s | 413.0 | Yes |
| `zstd_block_4k (l=19)` | 56.94 | 44.08% | 14.11 | 3.03 | 20.81s | 843.6 | Yes |
| `brotli_block_4k (l=6)` | 54.78 | 42.41% | 13.57 | 2.92 | 4.15s | 178.7 | Yes |
| `byte_shuffle + zstd_whole (l=19)` | 51.87 | 40.15% | 12.85 | 2.76 | 39.34s | 427.8 | No |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 51.35 | 39.76% | 12.72 | 2.73 | 20.84s | 699.2 | Yes |
| `zstd_whole (l=19)` | 44.49 | 34.44% | 11.02 | 2.37 | 66.80s | 555.3 | No |
| `xz_whole (preset=6)` | 40.02 | 30.98% | 9.91 | 2.13 | 71.11s | 103.4 | No |
| `tokpack` (`bigram_lz`, 4K) | 39.34 | 30.46% | 9.75 | 2.09 | 0.94s | 469.9 | Yes |
| `tokpack` (`bigram_lz`, 16K) | 38.98 | 30.18% | 9.66 | 2.07 | 0.93s | 506.6 | Yes |

### 67.11 MB `gpt2` (`50,257` vocab, `uint16`, `33,554,432` tokens) hostile baselines

| Codec | Size (MB) | % Raw `u16` | bits/tok | Encode | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `order0_shannon_bound` (ideal) | 46.35 | 69.07% | 11.05 | - | N/A | - |
| `byte_shuf + zstd_dict_blk_4k (l=3)` | 54.35 | 80.99% | 12.96 | 0.61s | 271.5 | Yes |
| `byte_shuffle + zstd_block_4k (l=3)` | 53.99 | 80.45% | 12.87 | 0.34s | 298.1 | Yes |
| `byte_shuffle + zstd_block_4k (l=19)` | 52.91 | 78.84% | 12.61 | 4.97s | 269.2 | Yes |
| `zstd_dict_block_4k (l=3)` | 49.70 | 74.06% | 11.85 | 0.66s | 758.4 | Yes |
| `zstd_block_4k (l=3)` | 49.64 | 73.97% | 11.84 | 0.39s | 688.9 | Yes |
| `brotli_block_4k (l=6)` | 49.57 | 73.86% | 11.82 | 2.28s | 112.9 | Yes |
| `zstd_block_4k (l=19)` | 48.84 | 72.78% | 11.65 | 5.53s | 656.1 | Yes |
| `byte_shuffle + zstd_whole (l=19)` | 48.04 | 71.59% | 11.45 | 29.42s | 285.9 | No |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 46.47 | 69.24% | 11.08 | 6.86s | 616.2 | Yes |
| `brotli_whole (l=9)` | 43.90 | 65.41% | 10.47 | 21.21s | 131.8 | No |
| `xz_whole (preset=6)` | 38.25 | 57.00% | 9.12 | 33.38s | 57.9 | No |

- **Key conclusion:** Byte-plane splitting plus `zstd` degrades `uint16` compression by 8.8% and barely moves `uint32` (-0.4%), because BPE token IDs lack numeric continuity across high/low bytes. On modern 200k-vocab `uint32` shards (`1.15 GB`), `tokpack` (`bigram_lz`) cuts stored size by `35.1%` vs seekable `zstd_block_4k (l=3)`, `24.9%` vs dictionary-trained `zstd_dict_block_4k (l=19)`, and `13.2%` vs non-seekable `zstd_whole (l=19)`, while also beating non-seekable `xz` on the `129.17 MB` `o200k_base` shard.

## 2026-12-10 — Extended Hostile Baselines: 18-bit Packing, Matched Dictionary, Raw UTF-8 Text, Block/Shard Scaling, Code, and Multilingual Corpora

Extended `benchmarks/bench_layer1.py` with `1T Dec (M tok/s)`, `bitpack_raw` (exact `ceil(log2(vocab_size))`-bit seekable packing), `--zstd-dict-kb` (configurable zstd dictionary size), exact stored `.tpk` model-section byte reporting, and `--raw-text` / `--retokenize-encoding` baselines (`utf8_zstd_l3`, `utf8_zstd_l19`, `utf8_xz`, plus single-core `tiktoken` retokenization throughput). All codecs passed full-stream SHA-256 verification.

### 1. FineWeb English `o200k_base` (`129.18 MB` raw `u32`, `32,294,297` tokens, `150.30 MB` raw UTF-8, 4K blocks, 590 KiB zstd dict)

- **Command:** `.venv/bin/python benchmarks/bench_layer1.py --input /tmp/fineweb_o200k_u32.bin --dtype uint32 --vocab-size 200019 --block-tokens 4096 --zstd-dict-kb 590 --raw-text /tmp/fineweb_real_utf8.txt --retokenize-encoding o200k_base --include-hostile`
- **Stored model/dict overhead (included in file sizes):** `tokpack_v1 = 14,084 B`, `tokpack_v2 = 961,770 B`, `zstd_dict = 604,160 B`.
- **Encode time (MT):** `tokpack_v1 = 0.24s (540.2 MB/s)`, `tokpack_v2 = 0.84s (152.9 MB/s)`, `zstd_whole_l19 = 23.35s (5.5 MB/s)`.
- **Rayon `read_all()`:** `tokpack_v1 = 1238.3 MB/s`, `tokpack_v2 = 1079.3 MB/s`.

| Codec | Size (MB) | % Raw | B/tok | bits/tok | bits/UTF8-B | 1T Dec (MB/s) | 1T Dec (M tok/s) | MT Dec (MB/s) | Seek p50 (ms) | Seek p99 (ms) | RSS Δ (MB) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 129.18 | 100.00% | 4.000 | 32.00 | 6.876 | 17600.4 | 4400.09 | N/A | 0.0018 | 0.0034 | 129.9 | 155.2 | PASS |
| `bitpack_raw` (18-bit) | 72.66 | 56.25% | 2.250 | 18.00 | 3.868 | 219.4 | 54.85 | N/A | 0.0756 | 0.0859 | 72.8 | 111.3 | PASS |
| `order0_shannon_bound` | 45.58 | 35.28% | 1.411 | 11.29 | 2.426 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | PASS |
| `lz4` | 79.96 | 61.90% | 2.476 | 19.81 | 4.256 | 680.0 | 170.00 | N/A | N/A | N/A | 339.5 | 365.1 | PASS |
| `snappy` | 79.03 | 61.18% | 2.447 | 19.58 | 4.207 | 725.3 | 181.32 | N/A | N/A | N/A | 209.2 | 236.7 | PASS |
| `zstd_block_4k` | 59.42 | 46.00% | 1.840 | 14.72 | 3.163 | 807.7 | 201.92 | 3520.3 | 0.0436 | 0.0640 | 60.0 | 98.7 | PASS |
| `byte_shuffle_zstd_block` | 59.21 | 45.83% | 1.833 | 14.67 | 3.151 | 479.6 | 119.89 | 1256.2 | 0.0703 | 0.1097 | 59.7 | 98.4 | PASS |
| `zstd_block_l19` | 56.95 | 44.08% | 1.763 | 14.11 | 3.031 | 830.8 | 207.70 | 3549.3 | 0.0429 | 0.0512 | 57.5 | 96.2 | PASS |
| `zstd_dict_block_l19` (590 KiB) | 49.87 | 38.60% | 1.544 | 12.35 | 2.654 | 712.3 | 178.07 | 3401.2 | 0.0501 | 0.0598 | 51.6 | 90.3 | PASS |
| `brotli_block_l6` | 54.78 | 42.41% | 1.696 | 13.57 | 2.916 | 175.9 | 43.98 | 1127.2 | 0.1920 | 0.2635 | 55.7 | 95.7 | PASS |
| `zstd_whole_l3` | 55.76 | 43.17% | 1.727 | 13.81 | 2.968 | 776.0 | 194.00 | N/A | N/A | N/A | 185.8 | 211.6 | PASS |
| `zstd_whole_l19` | 44.50 | 34.45% | 1.378 | 11.02 | 2.368 | 563.8 | 140.95 | N/A | N/A | N/A | 174.4 | 200.2 | PASS |
| `xz_whole` | 40.02 | 30.98% | 1.239 | 9.91 | 2.130 | 100.8 | 25.19 | N/A | N/A | N/A | 307.2 | 332.5 | PASS |
| `tokpack_v1` | 66.79 | 51.70% | 2.068 | 16.55 | 3.555 | 1019.1 | 254.78 | 2710.4 | 0.0313 | 0.0538 | 67.6 | 106.9 | PASS |
| `tokpack_v2` | 39.34 | 30.46% | 1.218 | 9.75 | 2.094 | 477.4 | 119.36 | 2314.4 | 0.0670 | 0.0779 | 42.6 | 81.8 | PASS |

Raw UTF-8 text compression baselines (`150.30 MB` UTF-8, single-core `o200k_base` retokenization: `5.21 M tok/s`, `20.8 MB/s` raw `u32` equiv):

| Codec | Size (MB) | bits/tok | bits/UTF8-B | Encode (s) | 1T Dec UTF8 (MB/s) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `utf8_zstd_l3` | 57.95 | 14.36 | 3.085 | 0.28 | 762.3 | PASS |
| `utf8_zstd_l19` | 44.63 | 11.06 | 2.376 | 28.50 | 579.7 | PASS |
| `utf8_xz` | 44.04 | 10.91 | 2.344 | 88.16 | 120.0 | PASS |

### 2. Block-size sweep (`4K` to `256K` tokens, `1,024 KiB` zstd dictionary) on `129.18 MB` FineWeb `o200k_base`

| Block tokens | `zstd` l=3 (MB) | `zstd` l=19 (MB) | `zstd` dict 1 MB l=19 (MB) | `tokpack_v2` (MB) | `tokpack` vs `zstd` l=3 | `tokpack` vs `zstd` dict 1 MB | `tokpack` 1T (M tok/s) | `tokpack` Seek p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 59.42 | 56.95 | 49.47 | 39.34 | -33.8% | -20.5% | 119.27 | 0.0675 |
| 16,384 | 57.67 | 54.20 | 48.28 | 38.98 | -32.4% | -19.3% | 128.37 | 0.1263 |
| 65,536 | 56.59 | 51.98 | 48.01 | 39.02 | -31.1% | -18.7% | 133.82 | 0.4775 |
| 262,144 | 55.98 | 49.66 | 47.68 | 39.04 | -30.3% | -18.1% | 130.53 | 1.9104 |

### 3. Shard-size scaling (`1M` to `32.3M` tokens) on FineWeb `o200k_base` (4K blocks)

| Tokens | Raw `u32` (MB) | `tokpack_v2` (MB) | bits/tok | Model (KiB) | Model % | `zstd_4k` l=3 (MB) | vs `zstd_4k` l=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 4.00 | 1.50 | 11.96 | 254.3 | 17.42% | 1.83 | -18.2% |
| 5,000,000 | 20.00 | 6.69 | 10.71 | 830.9 | 12.71% | 9.18 | -27.1% |
| 10,000,000 | 40.00 | 12.71 | 10.17 | 876.7 | 7.06% | 18.38 | -30.9% |
| 32,294,297 | 129.18 | 39.34 | 9.75 | 939.2 | 2.44% | 59.42 | -33.8% |

### 4. Python and C/C++ code corpus (`51.36 MB` raw `u32`, `12,839,080` tokens, `50.02 MB` UTF-8, `5,268` files, 4K blocks)

- **Stored model/dict overhead:** `tokpack_v1 = 17,164 B`, `tokpack_v2 = 856,812 B`, `zstd_dict = 604,160 B`.
- **Encode time (MT):** `tokpack_v1 = 0.09s (552.4 MB/s)`, `tokpack_v2 = 0.22s (234.2 MB/s)`, `zstd_whole_l19 = 12.28s (4.2 MB/s)`.
- **Raw UTF-8 text baselines:** `utf8_zstd_l3 = 10.59 MB`, `utf8_zstd_l19 = 7.83 MB`, `utf8_xz = 7.66 MB`. Single-core `o200k_base` retokenization: `5.17 M tok/s` (`20.7 MB/s` raw `u32` equiv).

| Codec | Size (MB) | % Raw | bits/tok | bits/UTF8-B | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seek p50 (ms) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 51.36 | 100.00% | 32.00 | 8.214 | 18983.1 | 4745.77 | 0.0017 | 76.9 | PASS |
| `bitpack_raw` (18-bit) | 28.89 | 56.25% | 18.00 | 4.620 | 217.3 | 54.32 | 0.0742 | 67.3 | PASS |
| `byte_shuffle_zstd_block` | 15.47 | 30.12% | 9.64 | 2.474 | 491.0 | 122.76 | 0.0725 | 54.5 | PASS |
| `zstd_block_4k` (l=3) | 13.35 | 25.99% | 8.32 | 2.135 | 1078.3 | 269.57 | 0.0355 | 52.2 | PASS |
| `zstd_block_l19` | 12.21 | 23.78% | 7.61 | 1.954 | 1107.2 | 276.80 | 0.0345 | 51.3 | PASS |
| `brotli_block_l6` | 11.96 | 23.28% | 7.45 | 1.913 | 288.7 | 72.16 | 0.1251 | 52.6 | PASS |
| `zstd_dict_block_l19` (590 KiB) | 10.35 | 20.16% | 6.45 | 1.656 | 1091.7 | 272.92 | 0.0353 | 50.6 | PASS |
| `tokpack_v2` (4K) | 9.22 | 17.95% | 5.74 | 1.474 | 733.6 | 183.40 | 0.0457 | 51.8 | PASS |
| `zstd_whole_l19` | 8.39 | 16.34% | 5.23 | 1.342 | 872.4 | 218.09 | N/A | 86.8 | PASS |
| `xz_whole` | 7.47 | 14.54% | 4.65 | 1.194 | 182.1 | 45.52 | N/A | 144.6 | PASS |

### 5. Multilingual Wikipedia (`28.97 MB` raw `u32`, `7,241,304` tokens, `30.13 MB` UTF-8 across es/de/fr/ja/hi/zh, shuffled paragraphs, 4K blocks)

- **Stored model/dict overhead:** `tokpack_v1 = 19,708 B`, `tokpack_v2 = 979,790 B`, `zstd_dict = 604,160 B`.
- **Encode time (MT):** `tokpack_v1 = 0.04s (677.0 MB/s)`, `tokpack_v2 = 0.16s (179.0 MB/s)`, `zstd_whole_l19 = 13.63s (2.1 MB/s)`.
- **Raw UTF-8 text baselines:** `utf8_zstd_l3 = 13.81 MB`, `utf8_zstd_l19 = 9.34 MB`, `utf8_xz = 9.10 MB`. Single-core `o200k_base` retokenization: `3.65 M tok/s` (`14.6 MB/s` raw `u32` equiv).

| Codec | Size (MB) | % Raw | bits/tok | bits/UTF8-B | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seek p50 (ms) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 28.97 | 100.00% | 32.00 | 7.691 | 19282.5 | 4820.62 | 0.0016 | 54.9 | PASS |
| `bitpack_raw` (18-bit) | 16.29 | 56.25% | 18.00 | 4.326 | 214.4 | 53.59 | 0.0736 | 54.5 | PASS |
| `zstd_block_4k` (l=3) | 14.90 | 51.44% | 16.46 | 3.956 | 817.3 | 204.33 | 0.0433 | 54.0 | PASS |
| `zstd_block_l19` | 14.67 | 50.63% | 16.20 | 3.894 | 753.7 | 188.44 | 0.0465 | 53.6 | PASS |
| `brotli_block_l6` | 14.03 | 48.42% | 15.49 | 3.724 | 150.3 | 37.58 | 0.2233 | 54.6 | PASS |
| `zstd_dict_block_l19` (590 KiB) | 11.87 | 40.98% | 13.11 | 3.152 | 701.5 | 175.37 | 0.0513 | 52.2 | PASS |
| `zstd_whole_l19` | 9.79 | 33.80% | 10.82 | 2.600 | 888.8 | 222.19 | N/A | 65.5 | PASS |
| `tokpack_v2` (4K) | 9.45 | 32.61% | 10.44 | 2.508 | 409.8 | 102.46 | 0.0781 | 52.2 | PASS |
| `xz_whole` | 8.71 | 30.07% | 9.62 | 2.313 | 107.3 | 26.83 | N/A | 100.5 | PASS |

## 2026-12-10 — Rename to `tokpack`, Seekable Chunked UTF-8 Baselines, and PyTorch `DataLoader` Throughput

- **Package rename:** Renamed the project from `tokzip` to `tokpack` (`.tpk`, magic `TPK1`, `tokpack-core`, `tokpack-py`, `TpkShard`, `TpkDataset`, `TpkMemmap`) after checking live PyPI and finding `tokzip` already registered by another author. Verified `tokpack` and `tokpack-core` are free on both PyPI and crates.io.
- **Seekable chunked UTF-8 baselines (`590 KiB` zstd dictionary, block count matched to 4K token blocks, SHA-256 verified):**

| Corpus | UTF-8 chunk (B) | `utf8_zstd_block_l3` (MB) | `utf8_zstd_dict_block_l19` (MB) | `utf8_zstd_l19` whole (MB) | `tokpack` 4K (MB) | `tokpack` vs seekable `utf8_dict_l19` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | 19,062 | 67.28 | 49.80 | 44.63 | 39.34 | -21.0% |
| Python and C/C++ code (`12.84M` tok) | 15,955 | 13.33 | 9.58 | 7.83 | 9.22 | -3.7% |
| Multilingual Wiki (`7.24M` tok) | 17,041 | 17.09 | 11.42 | 9.34 | 9.45 | -17.3% |

- **End-to-end PyTorch `DataLoader` throughput (`129.18 MB` FineWeb `o200k_base`, `32,276,480` tokens yielded, 4K blocks, `seq_len=2048`, `batch_size=16`, `num_workers=4`):**
  - `shuffle=False`: `0.564s` (`57.19 M tok/s`, `228.8 MB/s` raw `u32` equiv)
  - `shuffle=True`: `0.605s` (`53.32 M tok/s`, `213.3 MB/s` raw `u32` equiv)

## 2026-12-10 — Seekable UTF-8 Chunk Sweep, Reproducible `bench_dataloader.py`, and Pre-v0.1.0 Hardening

- **Seekable UTF-8 chunk-size sweep (`16 KiB` to `256 KiB`, `590 KiB` zstd dictionary, SHA-256 verified) vs matched `tokpack` block sizes:**
  - Python and C/C++ code (`50.02 MB` UTF-8, `12,839,080` tokens):
    - `16 KiB` UTF-8: `l3 = 13.29 MB`, `l19 = 12.11 MB`, `dict590_l19 = 9.53 MB` vs `tokpack` 4K `9.22 MB` (`-3.3%`, or `-3.7%` vs 15,955 B chunks `9.58 MB`)
    - `64 KiB` UTF-8: `l3 = 12.11 MB`, `l19 = 10.63 MB`, `dict590_l19 = 8.94 MB` vs `tokpack` 16K `8.83 MB` (`-1.2%`; `tokpack` 4K `9.22 MB` is `+3.1%` larger)
    - `256 KiB` UTF-8: `l3 = 11.39 MB`, `l19 = 9.69 MB`, `dict590_l19 = 8.77 MB` vs `tokpack` 64K `8.70 MB` (`-0.8%`; `tokpack` 4K `9.22 MB` is `+5.1%` larger)
  - FineWeb English (`150.30 MB` UTF-8, `32,294,297` tokens):
    - `18.6 KiB` (19,062 B) UTF-8: `l3 = 67.28 MB`, `l19 = 63.58 MB`, `dict590_l19 = 49.80 MB` vs `tokpack` 4K `39.34 MB` (`-21.0%`)
    - `64 KiB` UTF-8: `l3 = 63.58 MB`, `l19 = 58.84 MB`, `dict590_l19 = 49.11 MB` vs `tokpack` 16K `38.98 MB` (`-20.6%`; `tokpack` 4K `-19.9%`)
    - `256 KiB` UTF-8: `l3 = 61.94 MB`, `l19 = 54.23 MB`, `dict590_l19 = 48.65 MB` vs `tokpack` 64K `39.02 MB` (`-19.8%`; `tokpack` 4K `-19.1%`)
- **Standalone reproducible DataLoader and nanoGPT `get_batch` benchmark (`benchmarks/bench_dataloader.py`):**
  - Command: `.venv/bin/python benchmarks/bench_dataloader.py --input /tmp/fineweb_o200k_u32.bin --dtype uint32 --vocab-size 200019 --block-tokens 4096 --seq-len 2048 --batch-size 16 --num-workers 4 --repeats 3 --nanogpt-batches 200 --nanogpt-block-size 1024`
  - PyTorch `DataLoader` (`32,292,864` tokens/epoch, 1 warm-up + 3 timed epochs, bit-exact verified):
    - `shuffle=False`: `raw_memmap` (`129.18 MB`) `67.24 M tok/s` (`0.480s`), `zstd_block_4k` (`59.42 MB`) `61.80 M tok/s` (`0.523s`), `tokpack` (`39.34 MB`) `50.75 M tok/s` (`0.636s`).
    - `shuffle=True`: `raw_memmap` `66.13 M tok/s` (`0.488s`), `zstd_block_4k` `62.96 M tok/s` (`0.513s`), `tokpack` `52.13 M tok/s` (`0.619s`).
  - nanoGPT `get_batch` (`200 x 3` timed batches + 20 warm-up, `16 x 1024 = 16,384` tokens/step, bit-exact `(x, y)` verified):
    - `raw_memmap (kept-open)`: `0.294 ms` med (`0.525 ms` p95, `53.24 M tok/s`)
    - `raw_memmap (open-per-batch)`: `0.509 ms` med (`0.801 ms` p95, `30.15 M tok/s`)
    - `tokpack.open_memmap (kept-open)`: `1.890 ms` med (`2.257 ms` p95, `8.57 M tok/s`)
    - `tokpack.open_memmap (open-per-batch, cache=True)`: `1.938 ms` med (`2.309 ms` p95, `8.34 M tok/s`)
    - `tokpack.open_memmap (open-per-batch, cache=False)`: `4.985 ms` med (`5.934 ms` p95, `3.24 M tok/s`)
- **Pre-`v0.1.0` hardening:**
  - Replaced in-memory `np.concatenate` in `encode_hf_dataset` with bounded-RAM disk spooling and added `encode_hf_shards` for bounded-RAM streaming of multi-hundred-GB `IterableDataset` corpora.
  - Added PID-, lock-, and stat-safe LRU shard caching to `open_memmap` to eliminate the `+3.1 ms/batch` model re-parse penalty in nanoGPT-style `get_batch` loops.
  - Added `TpkReader::open_bytes`, fallible `try_reserve` untrusted-input bounds checks across header/model/index/block decoders, `fuzz/fuzz_targets/fuzz_tpk_reader.rs`, and 2,000-case deterministic mutation tests in `tokpack-core`.
  - Pinned Linux manylinux interpreters (`python3.10` to `python3.13`) and added wheel-tag verification in `.github/workflows/release.yml`.

## 2026-12-10 — Post-v0.1.0 Council Wave: Rank-Remap Ablation, Pure-Python Reference Decoder, Golden Vectors, Atomic Writes, and Megatron-LM Converter

- **Attribution ablation (`benchmarks/bench_ablation.py`, 4K seekable blocks, 590 KiB `zstd` dict, self-contained sizes including rank-map/dict/index, SHA-256 verified):**
  - FineWeb English `o200k_base` (`129.18 MB` `u32`, `32,294,297` tokens):
    - `zstd_dict_block_4k (l=19)`: `49.87 MB` (`12.35 bits/tok`)
    - `rank_remap + uleb128 (raw)`: `53.18 MB` (`13.17 bits/tok`)
    - `rank_remap + uleb128 + zstd_4k (l=3 / l=19)`: `44.72 MB` / `44.06 MB`
    - `rank_remap + uleb128 + zstd_dict_4k (l=19)`: `43.09 MB` (`10.67 bits/tok`, `+9.51%` larger than `tokpack`)
    - `rank_remap + u32_le + zstd_dict_4k (l=19)`: `48.02 MB` (`11.90 bits/tok`)
    - `tokpack (bigram_lz, 4K)`: `39.34 MB` (`9.75 bits/tok`, **-8.7% vs `rank_remap + uleb128 + zstd_dict_4k`**)
  - FineWeb English `gpt2` (`67.11 MB` `u16`, `33,554,432` tokens):
    - `zstd_dict_block_4k (l=19)`: `45.42 MB` (`10.83 bits/tok`)
    - `rank_remap + uleb128 + zstd_dict_4k (l=19)`: `43.31 MB` (`10.33 bits/tok`, `+10.20%` larger than `tokpack`)
    - `tokpack (bigram_lz, 4K)`: `39.30 MB` (`9.37 bits/tok`, **-9.3% vs `rank_remap + uleb128 + zstd_dict_4k`**)
  - Python/C/C++ code `o200k_base` (`51.36 MB` `u32`, `12,839,080` tokens):
    - `zstd_dict_block_4k (l=19)`: `10.35 MB` (`6.45 bits/tok`)
    - `rank_remap + uleb128 + zstd_dict_4k (l=19)`: `9.13 MB` (`5.69 bits/tok`, **-1.0% smaller than `tokpack`**)
    - `tokpack (bigram_lz, 4K)`: `9.22 MB` (`5.74 bits/tok`)
- **Format independence & durability:**
  - Added standalone zero-Rust stdlib-only reference decoder (`reference/tpk_ref_decode.py`), 5 deterministic golden `.tpk` vectors (`tests/vectors/`, `58 KB` total, `manifest.json`), `docs/COMPATIBILITY.md`, and 11 cross-verification tests (`tests/python/test_reference_decoder.py`).
  - Upgraded `crates/core/src/writer.rs` to crash-atomic sibling temp-file + `sync_all()` + `rename` writes with automatic temp cleanup on error.
  - Added lossless two-way Megatron-LM `.bin`/`.idx` converter (`python/tokpack/megatron.py`, 9 tests in `tests/python/test_megatron.py`).
  - Added clean-venv wheel and `sdist` install + pytest smoke tests across Linux `x86_64`, Linux `aarch64`, and macOS `arm64` (`3.10..3.13`) in `.github/workflows/release.yml`.

## 2026-12-10 — Google Colab T4 19.00 GB (`4.75B` tokens) Cold-Cache vs Warm-Cache Benchmark

- **Notebook:** `benchmarks/colab_cold_cache_nvme.ipynb` (`tokpack>=0.1.0` installed directly from PyPI `cp313` Linux `x86_64` wheel).
- **Hardware:** Google Colab T4 VM (`Intel Xeon @ 2.00GHz`, 2 logical cores, `13.61 GB` host RAM, `252.95 GB` free disk, Python `3.13.18`, PyTorch `2.14.1+cu130`).
- **Corpus (`19` shards x `1.00 GB` raw `uint32` = `19.00 GB`, `4,749,987,840` tokens, `1.40x` host RAM, bit-exact verified 16/16 random windows + 8/8 Dataset samples):**
  - `raw_memmap`: `19.00 GB` (`100.0%`, exceeds `13.61 GB` RAM)
  - `zstd_block_4k` (l=3): `8.74 GB` (`46.0%`)
  - `tokpack` (`bigram_lz`, 4K): **`5.66 GB` (`29.8%` of raw, `-35.2%` vs `zstd_block_4k`, fits entirely inside `13.61 GB` RAM)**
- **DataLoader (`500` random steps x `16 x 2048` = `16.38M` tokens, `num_workers=4`, 3 repeats, page cache evicted via `posix_fadvise(DONTNEED)` before each cold repeat):**
  - **Cold-Cache (Repeat 1 true cold persistent disk min..max | median across 3 repeats):**
    - `raw_memmap`: `0.96..13.50 M tok/s` (med `12.97 M tok/s`, CPU `2.00s`)
    - `zstd_block_4k`: `1.12..10.27 M tok/s` (med `9.41 M tok/s`, CPU `2.59s`)
    - `tokpack`: `1.13..6.47 M tok/s` (med `6.17 M tok/s`, CPU `4.60s`)
  - **Warm-Cache (1 warm-up + 3 cached repeats):**
    - `raw_memmap`: `21.57 M tok/s` (CPU `1.43s`)
    - `zstd_block_4k`: `14.57 M tok/s` (CPU `2.13s`)
    - `tokpack`: `8.15 M tok/s` (CPU `3.90s`)
- **Honest conclusion:** On true first-read cold persistent disk (Repeat 1), `tokpack` (`1.13 M tok/s`) beat raw `np.memmap` (`0.96 M tok/s`) by **+17.7%** by reading 70% fewer bytes from storage. Once the cloud hypervisor/host cache warms (Repeats 2–3), a 2-vCPU VM is CPU-bound decoding `tokpack` (`6.17–8.15 M tok/s` vs `12.97–21.57 M tok/s` raw), though `6.17 M tok/s` still gives >100x headroom over GPU training consumption. `tokpack` is primarily a storage, download, and egress format with a modest cold-disk edge, not a warm-cache throughput accelerator.

## 2026-12-11 — `v0.3.0`: Coalesced HTTP/S3 Range Reader, Component Ablation, Differential Fuzzing, and Layer 2 Colab Pro Scaffold

- **Component ablation (`benchmarks/bench_ablation.py --components`):**
  - FineWeb `o200k_base` (`129.18 MB` `u32`): `raw` `32.000 b/tok` -> `rans_order0` `16.545` -> `v2_literals_only` `11.473` (`-5.071`) -> `+tiered bigram` (`50.96%` hit rate) `10.361` (`-1.113`) -> `bigram_lz` (`+LZ77`) `9.746` (`-0.614`).
  - FineWeb `gpt2` (`67.11 MB` `u16`): `raw` `16.000` -> `rans_order0` `11.530` -> `v2_literals_only` `11.161` (`-0.369`) -> `+tiered bigram` (`52.37%` hit rate) `9.967` (`-1.193`) -> `bigram_lz` (`+LZ77`) `9.371` (`-0.597`).
- **Remote HTTP Range crossover (`benchmarks/bench_remote_range.py`, `cache_blocks=0`, `129.18 MB` FineWeb `o200k_base`, bit-exact verified):**
  - `16K`-token random windows (`100` windows): `raw_http_range` fetches `6.554 MB`, `zstd_block_4k` fetches `3.764 MB`, `tokpack_remote` fetches `2.423 MB` (`-63.0%` vs raw). At `50 MB/s`, `tokpack_remote` hits `13.45 M tok/s` (`1.53x` faster than raw `8.81 M tok/s`); at `100 MB/s`, `16.99 M tok/s` (`1.21x` faster than raw `14.05 M tok/s`).
  - `2K`-token unaligned windows (`200` windows, `4K` blocks): `zstd_block_4k` fetches `2.255 MB` (`+37.7%` MORE than raw `1.638 MB` due to `3x` read amp), while `tokpack_remote` still fetches `1.451 MB` (`-11.4%` vs raw).
- **Hardening & Phase 2:**
  - Added Unix parent-directory `fsync` after atomic rename (`crates/core/src/writer.rs`), transport-agnostic `TpkBlockDecoder` + PyO3 `_TpkBlockDecoder`, `python/tokpack/remote.py` (`open_remote`), Windows `x86_64` wheels in `.github/workflows/release.yml`, 500-case Rust-vs-Python differential fuzzing (`tests/python/test_differential_fuzz.py`, 100% agreement), and the FLOP-matched 3-arm Layer 2 Colab Pro notebook (`research/layer2_compressed_training/colab_layer2_bpb_vs_flops.ipynb`).

## 2026-12-10 — Layer 2 Kickoff (Phase 0 Offline Gate) & Cross-Chat Project Memory

- **Project memory:** Added `AGENTS.md` (and `CLAUDE.md` -> `@AGENTS.md`) at repo root so any agent chat immediately sees Layer 1 (`v0.2.0` done) and Layer 2 status, invariants, and gotchas. Excluded `research/**` from PyPI wheels in `pyproject.toml`.
- **Layer 2 Phase 0 (`research/layer2/bench_phase0.py`, `20 MB` FineWeb train, `10 MB` disjoint val, SHA-256 bit-exact verified):**
  - Arm A (`gpt2` BPE, `50,257` vocab): `2,263,983` tokens, `4.417` UTF-8 B/tok, `H0 = 10.98 b/tok`, `info_std = 4.25 bits`, `.tpk = 3.01 MB`.
  - Arm B (`eiw_65k` static byte-prefix V2F, `65,536` vocab): `2,522,258` tokens (`+11.4%` longer), `3.965` UTF-8 B/tok, `H0 = 14.04 b/tok`, `info_std = 1.84 bits`, `.tpk = 4.04 MB`, `1.241x` implied attention FLOPs.
- **Decision:** Killed naive unaligned static byte-prefix Tunstall in Phase 0 before any GPU spend. Moving to Phase 1 with matched-65k Standard BPE (Arm A), SuperBPE cross-whitespace BPE (Arm C), and context-conditioned 16-bit Equal-Info Windows (Arm B-v2).

### Layer 2 FLOP-matched L4 GPU benchmark (2026-12-11)

Ran [research/layer2_compressed_training/colab_layer2_bpb_vs_flops.ipynb](research/layer2_compressed_training/colab_layer2_bpb_vs_flops.ipynb) on Colab Pro NVIDIA L4 (`bf16`, `50m` scale, `TARGET_FLOPS = 2.00e+16`, FineWeb `.tpk` shards):

| Arm | Params | Seq Reduction | Peak VRAM (GiB) | Wall Time (s) | Bytes/s | Val BPB @ 2e16 FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm A (Baseline BPE) | 51,430,400 | baseline | 7.35 | 1189.3 | 209,752 | **1.5998** |
| Arm B (Bigram Super-Tokens) | 59,819,008 | -23.9% | 8.98 | 1239.5 | 233,199 | 1.7148 |
| Arm C (2-Token Patch GPT) | 53,956,096 | -50.0% | 6.70 | 1389.4 | 250,033 | 1.7359 |

- **Conclusion:** Negative result on naive Layer 2 compressed-domain training at 50M scale. Arm B increased VRAM (`+22.2%`) and lost `0.1150` BPB due to `8.39M` under-trained sparse embedding/head parameters; Arm C cut VRAM (`-8.8%`) and raised byte throughput (`+19.2%`) but lost `0.1361` BPB from halving per-token backbone compute with a fixed stride. Keeping product focus on `tokpack` Layer 1 lossless storage and remote range streaming (`0.0000` BPB loss).
