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

## 2026-12-10 — Layer 1.5 `tokzip_v2` (`bigram_lz`) vs `zstd_whole_l19` on Real 64 MiB FineWeb

- **Harness:** Updated `benchmarks/bench_layer1.py` to benchmark 8 codecs (`raw_u16`/`raw_u32`, `lz4`, `snappy`, `zstd_block_4k` using `--block-tokens`, `zstd_whole_l3`, `zstd_whole_l19`, `tokzip_v1` [`rans_order0`], `tokzip_v2` [`bigram_lz`]) with uniform decimal MB (`1 MB = 10^6 B`), isolated `/proc/self/clear_refs` + `VmHWM` memory measurement, pooled MT streaming, disjoint warm-up seeks, and full-stream SHA-256 verification.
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
| `tokzip_v1` | 48.36 | 72.06% | 1.441 | 11.53 | 589.1 | 1531.5 | 0.0269 | 0.0335 | 49.5 | 87.0 | PASS |
| `tokzip_v2` | 39.30 | 58.57% | 1.171 | 9.37 | 254.8 | 1320.8 | 0.0627 | 0.0872 | 42.5 | 80.0 | PASS |

- **Rayon full-shard `read_all()` throughput:** `tokzip_v1 = 1105.2 MB/s`, `tokzip_v2 = 864.4 MB/s`.
- **Encode time (MT):** `tokzip_v1 = 0.17s (393.4 MB/s)`, `tokzip_v2 = 0.84s (79.6 MB/s)`, `zstd_whole_l19 = 16.67s (4.0 MB/s)`.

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
| `tokzip_v1` | 48.21 | 71.84% | 1.437 | 11.49 | 633.5 | 4098.6 | 0.1038 | 0.1593 | 49.4 | 86.8 | PASS |
| `tokzip_v2` | 38.94 | 58.03% | 1.161 | 9.29 | 269.5 | 2072.5 | 0.2381 | 0.3844 | 42.1 | 79.6 | PASS |

- **Rayon full-shard `read_all()` throughput:** `tokzip_v1 = 1091.1 MB/s`, `tokzip_v2 = 868.8 MB/s`.
- **Encode time (MT):** `tokzip_v1 = 0.17s (393.0 MB/s)`, `tokzip_v2 = 0.86s (78.0 MB/s)`, `zstd_whole_l19 = 16.22s (4.1 MB/s)`.

- **Findings (`tokzip_v2` vs `tokzip_v1` vs `zstd_whole_l19`):**
  - **Size & encode speed:** `tokzip_v2` compresses real FineWeb tokens to `39.30 MB` (`58.57%` raw, `9.37 bits/tok`) at 4K blocks and `38.94 MB` (`58.03%` raw, `9.29 bits/tok`) at 16K blocks — beating non-seekable `zstd_whole_l19` (`40.45 MB`, `60.28%`, `9.64 bits/tok`) by `1.15 MB` (`-0.27 bits/tok`) at 4K and `1.51 MB` (`-0.35 bits/tok`) at 16K, and beating `tokzip_v1` (`48.36 MB`) by `9.06 MB` (`-2.16 bits/tok`) while encoding ~20x faster than `zstd_whole_l19` (`0.84s` vs `16.67s`).
  - **Memory & seekability:** `tokzip_v2` achieves the lowest streaming memory of all codecs (`42.5 MB` RSS Δ, `80.0 MB` Peak RSS vs `132.9 MB` for `zstd_whole_l19`) while preserving O(1) random-access block seeks (`0.0627 ms` p50, `0.0872 ms` p99 at 4K blocks).
  - **1T decode gap (honest assessment):** `tokzip_v2` decodes at `254.8 MB/s` 1T (`269.5 MB/s` at 16K) — below the `>= 500 MB/s` single-thread gate (whereas `tokzip_v1` hits `589.1 MB/s` 1T). Multi-threaded decode remains fast (`1320.8 MB/s` pooled MT and `864.4 MB/s` Rayon `read_all()` at 4K; `2072.5 MB/s` pooled MT at 16K), making `tokzip_v2` well-suited for `DataLoader` training pipelines while leaving single-core Stage-2 bigram/LZ decode optimization as clear follow-up work if `>= 500 MB/s` 1T is required for `v2`.

## 2026-12-10 — Task 5: Stage 2 Decode Perf Pass (`FastV2U16Tables`, Register `prev`, 64-bit `BitReader`)

- **Changes (zero wire-format change, zero `unsafe`, Rust 1.80 MSRV):**
  - Added pre-validated immutable `FastV2U16Tables` (`rank_to_tok_u16`, `entries_u16`, `packed_rows` packing `(start << 7) | len`, cutting hot `u16` tables from ~1.63 MB to ~890 KB) built once in `TzpReader::open` via `BigramLzModel::build_fast_u16_tables()`.
  - Added `decode_block_v2_u16_fast` / `decode_stage2_u16_fast` keeping `prev` in a local register, binary-splitting the hot event dispatch on `ev >= BASE_LIT` (at most 2 branches per event), and eliminating per-token `vocab_size` / `u16::try_from` checks.
  - Upgraded `BitReader::read_bits` (`#[inline(always)]`) to 64-bit little-endian word refills (`u64::from_le_bytes`, branchless `pos += (63 - bits) >> 3`, `bits |= 56`) when `pos + 8 <= data.len()`.
  - Dropped `tok_to_rank` after Stage 1 and switched Stage 2 encode to `analyzed_blocks.into_par_iter()` in `writer.rs`.
- **Before / After (`tokzip_v2` on `/tmp/fineweb_real_64mib.bin`, `33,554,432` tokens, `cpus=12`):**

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

- **Remaining bottleneck:** Even after eliminating Stage 2 table/branch overhead, `tokzip_v2` 1T decode (`271.1–281.1 MB/s`) remains bounded by Stage 1 running two 4-lane rANS passes (`events` + `dist_codes`) plus per-block Python buffer handoff, confirming `tokzip_v2` is best paired with multi-threaded `DataLoader` / `read_all()` (`885.9–2225.1 MB/s`) while `tokzip_v1` covers `>= 500 MB/s` 1T workloads.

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
| `tokzip` (`bigram_lz`, 4K) | 344.60 | 29.86% | 9.55 | 2.06 | 11.04s | 481.7 | Yes |
| `tokzip` (`bigram_lz`, 16K) | 341.31 | 29.57% | 9.46 | 2.04 | 11.48s | 509.2 | Yes |

### 129.17 MB `o200k_base` (`32,292,864` `uint32` tokens, `150.3 MB` UTF-8) including `xz_whole`

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `order0_shannon_bound` (ideal) | 45.58 | 35.29% | 11.29 | 2.43 | - | N/A | - |
| `tokzip` (`rans_order0`, 4K) | 66.79 | 51.70% | 16.54 | 3.55 | 0.24s | 1001.2 | Yes |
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
| `tokzip` (`bigram_lz`, 4K) | 39.34 | 30.46% | 9.75 | 2.09 | 0.94s | 469.9 | Yes |
| `tokzip` (`bigram_lz`, 16K) | 38.98 | 30.18% | 9.66 | 2.07 | 0.93s | 506.6 | Yes |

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

- **Key conclusion:** Byte-plane splitting plus `zstd` degrades `uint16` compression by 8.8% and barely moves `uint32` (-0.4%), because BPE token IDs lack numeric continuity across high/low bytes. On modern 200k-vocab `uint32` shards (`1.15 GB`), `tokzip` (`bigram_lz`) cuts stored size by `35.1%` vs seekable `zstd_block_4k (l=3)`, `24.9%` vs dictionary-trained `zstd_dict_block_4k (l=19)`, and `13.2%` vs non-seekable `zstd_whole (l=19)`, while also beating non-seekable `xz` on the `129.17 MB` `o200k_base` shard.
