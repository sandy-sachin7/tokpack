# Layer 1.5: `CodecId = 2` (`BigramLzRans`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `CodecId::BigramLzRans = 2` inside the existing `.tzp` container format to beat non-seekable `zstd -19` (`9.64 bits/tok`, `447 MB/s`) on real 64 MiB FineWeb GPT-2 tokens in **both compressed size and decode speed**, while preserving O(1) 4,096-token random access, Rust 1.80 MSRV, zero `unsafe` in codec logic, and bit-exact SHA-256 verification.

**Architecture:** A two-stage block codec combining (1) a frequency-ranked literal alphabet (`K_DIRECT = 1024` direct ranks + 4-subdivision log rank-buckets, eliminating `prob_bits` escape waste), (2) a tiered variable-K bigram successor table (compressed in the shard model section with Order-0 rANS), and (3) intra-block token-aligned LZ77 (`ml = 3..=17` via 4-way hash chain + short-distance `ml = 2`). Stage 1 decodes the primary event stream (`~0.83` events/tok, `<= 1,160` symbols, 64 KB `prob_bits = 13` L2-hot `DecodeTable`) and LZ distance codes (`8 KB` L1-hot `DecodeTable`) via our existing 4-way interleaved rANS decoder; Stage 2 reconstructs the block linearly in L1 cache with a 64-bit shift-register `BitReader`.

**Tech Stack:** Rust (MSRV 1.80, zero `unsafe` in codec), `rayon`, `sha2`, `memmap2`, `PyO3 0.24`, Python 3 (`numpy`, `torch`, `pytest`).

**Spec:** `docs/superpowers/specs/2026-12-10-ai-dataset-compression-design.md` (extending Layer 1 via `Header.codec = CodecId::BigramLzRans`)

## Global Constraints

- Zero breaking changes to `.tzp` container header/footer or `CodecId::RansOrder0 = 1` files.
- Bit-exact lossless round-trip verified by SHA-256 on every shard (both `u16` and `u32`).
- Rust MSRV `1.80` (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` with 0 warnings); zero `unsafe` in `bigram_model.rs` and `bigram_lz.rs`.
- Target gate on real 64 MiB FineWeb (`33,554,432` GPT-2 tokens, `block_tokens = 4096`): beat non-seekable `zstd_whole_l19` (`40.45 MB` / `9.64 bits/tok`, `447 MB/s`) on compressed size AND achieve `>= 500 MB/s` 1T decode with O(1) random seeks.

## Review Focus

1. **Overlapping LZ matches (`dist < ml`):** Run-length patterns (e.g., `[A, B, A, B, A, B, ...]` with `dist = 2, ml = 12`) must decode byte-for-byte identically without using `copy_within` illegally on overlapping ranges. (Pinned in Task 2.)
2. **Untrusted / corrupted `CodecId = 2` payloads & models:** Out-of-bounds bigram rank (`r >= row_len[prev]`), bigram hit at `pos == 0`, `dist == 0` or `dist > pos`, `pos + ml > num_tokens`, rank-bucket `rk >= rank_to_tok.len()`, truncated/overlong `extra_bits`, `num_events` mismatch, and crafted oversized model tables must return typed `TokzipError` without panicking or OOMing. (Pinned in Tasks 1 & 2.)
3. **Small, empty, degenerate, and partial-final-block shards:** Empty shards (`0` tokens), single-symbol shards, shards with `< 200k` tokens (empty bigram table tier), and non-multiple-of-`block_tokens` shards must round-trip cleanly and pass `verify_sha256()`. (Pinned in Tasks 1, 2, & 3.)
4. **`uint32` vocabularies > 65,535 (up to `MAX_VOCAB_SIZE`):** Tokens `> 65,535` (including rank-bucketed literals with `bl` up to 23 and `u32` bigram tables) must round-trip bit-identically without truncation. (Pinned in Tasks 1, 2, & 3.)
5. **Backward compatibility with `CodecId::RansOrder0 = 1`:** Existing v1 `.tzp` files and default `write_u16_file` / `write_u32_file` callers must continue to work identically alongside `CodecId::BigramLzRans = 2`. (Pinned in Task 3.)

---

## File Structure

- Modify: `crates/core/src/format.rs` — add `CodecId::BigramLzRans = 2`
- Create: `crates/core/src/bigram_model.rs` — `BitWriter`, `BitReader`, `BigramTable`, `BigramLzModel` (build + compact rANS-compressed serialization + strict validation)
- Create: `crates/core/src/bigram_lz.rs` — two-stage `BigramLzRans` block analyzer, encoder, and L1-hot fast decoder (`u16` & `u32`)
- Modify: `crates/core/src/writer.rs` & `crates/core/src/reader.rs` & `crates/core/src/lib.rs` — `write_{u16,u32}_file_with_codec`, `TzpReader` codec dispatch, parallel two-pass v2 writer
- Modify: `crates/py/src/lib.rs`, `python/tokzip/{__init__,cli}.py`, `tests/python/test_tokzip.py` — expose `codec: Literal["bigram_lz", "rans_order0"]` option in Python & CLI
- Modify: `benchmarks/bench_layer1.py`, `NOTES.md` — benchmark `tokzip_v1` + `tokzip_v2` on real 64 MiB FineWeb and log full comparison

---

### Task 1: `CodecId::BigramLzRans`, 64-Bit Bitstream, and `BigramLzModel`

**Files:**
- Modify: `crates/core/src/format.rs`
- Create: `crates/core/src/bigram_model.rs`
- Modify: `crates/core/src/lib.rs`

**Interfaces:**
- Consumes: `Dtype`, `CodecId`, `TokzipError`, `MAX_VOCAB_SIZE`, `FreqModel`, `DecodeTable`, `rans::{encode_block_u16, decode_block_u16, encode_block_u32, decode_block_u32}`.
- Produces:
  - `CodecId::BigramLzRans = 2` in `format.rs`
  - Event alphabet constants in `bigram_model.rs`:
    - `pub const MAX_BIGRAM_K: usize = 64;`
    - `pub const BASE_LZ: u16 = 64;`
    - `pub const MIN_LZ_LEN: usize = 2;`
    - `pub const MAX_LZ_LEN: usize = 17;` (`16` LZ length symbols `64..=79`)
    - `pub const BASE_LIT: u16 = 80;`
    - `pub const K_DIRECT: usize = 1024;` (`80..=1103`)
    - `pub const BASE_BKT: u16 = 1104;` (`56` rank-bucket symbols `1104..=1159`, `bl = 10..=23`, 4 sub-buckets each)
    - `pub const EVENT_VOCAB_SIZE: u32 = 1160;`
    - `pub const DIST_VOCAB_SIZE: u32 = 25;` (distance bucket codes `0..=24` covering `dist` up to `2^24`)
    - `pub const V2_EV_PROB_BITS: u8 = 13;` (64 KB `DecodeTable`, L2-hot)
    - `pub const V2_DIST_PROB_BITS: u8 = 10;` (8 KB `DecodeTable`, L1-hot)
  - `pub struct BitWriter` (`new`, `write_bits(&mut self, val: u32, nbits: u8)`, `finish(self) -> Vec<u8>`)
  - `pub struct BitReader<'a>` (`new(data: &'a [u8])`, `read_bits(&mut self, nbits: u8) -> Result<u32, TokzipError>`, `finish(&self) -> Result<(), TokzipError>`)
  - `pub struct BigramTable` (flat `entries: Vec<u32>`, `row_start: Vec<u32>`, `row_len: Vec<u8>` indexed by `prev_tok` `0..vocab_size`; `build_u16`, `build_u32`, `lookup_rank(&self, prev: u32, next: u32) -> Option<u16>`, `get(&self, prev: u32, rank: usize) -> Option<u32>`)
  - `pub struct BigramLzModel` (`dtype`, `vocab_size`, `rank_to_tok: Vec<u32>`, `bigram: BigramTable`, `ev_model: FreqModel`, `dist_model: FreqModel`, `ev_table: Option<DecodeTable>`, `dist_table: Option<DecodeTable>`; `write_to`, `read_from`)

- [ ] **Step 1: Write failing tests**
  - `format::tests`: verify `CodecId::BigramLzRans = 2` header round-trip.
  - `bigram_model::tests`:
    - `test_bitstream_roundtrip_and_bounds`: random `0..=24`-bit writes/reads, empty bitstream, truncated read returns `Err(CorruptBlock(0))`, trailing non-zero padding bits rejected by `finish()`.
    - `test_bigram_table_tiers_and_lookup`: verifies empty tier (`< 200k`), compact tier, lookup/get symmetry, and `u32` tokens `> 65,535`.
    - `test_bigram_lz_model_roundtrip_u16_and_u32`: full `write_to` / `read_from` round-trip (verifying rANS-compressed bigram table shrinks well below raw bytes) + empty shard model.
    - `test_bigram_lz_model_rejects_corrupt_and_oversized`: rejects OOB `rank_to_tok`, duplicate ranks, oversized `num_bigram_entries`, invalid `row_len > 64`, truncated buffers cleanly with `InvalidModel` / `Io`.
- [ ] **Step 2: Run RED** (`cargo test --offline -p tokzip-core`)
- [ ] **Step 3: Implement `CodecId::BigramLzRans`, `BitWriter`/`BitReader`, `BigramTable`, and `BigramLzModel`**
- [ ] **Step 4: Run GREEN** (`cargo fmt --check`, `cargo test --offline -p tokzip-core`, `cargo clippy --offline -p tokzip-core --all-targets -- -D warnings`)
- [ ] **Step 5: Commit** (`feat(core): add CodecId::BigramLzRans, 64-bit bitstream, and BigramLzModel`)

---

### Task 2: Two-Stage `BigramLzRans` Block Analyzer, Encoder, and Fast Decoder

**Files:**
- Create: `crates/core/src/bigram_lz.rs`
- Modify: `crates/core/src/lib.rs`

**Interfaces:**
- Consumes: `BigramLzModel`, `BigramTable`, `BitWriter`, `BitReader`, alphabet constants, `rans::{encode_block_u16, decode_block_u16_fast}`, `TokzipError`.
- Produces:
  - `pub struct AnalyzedBlock { pub events: Vec<u16>, pub dist_codes: Vec<u16>, pub extra_bits: Vec<u8> }`
  - `pub fn analyze_block_u16(tokens: &[u16], tok_to_rank: &[u32], bigram: &BigramTable) -> Result<AnalyzedBlock, TokzipError>`
  - `pub fn analyze_block_u32(tokens: &[u32], tok_to_rank: &[u32], bigram: &BigramTable) -> Result<AnalyzedBlock, TokzipError>`
  - `pub fn encode_analyzed_block(analyzed: &AnalyzedBlock, ev_model: &FreqModel, dist_model: &FreqModel) -> Result<Vec<u8>, TokzipError>`
  - `pub fn decode_block_v2_u16(data: &[u8], num_tokens: usize, model: &BigramLzModel, out: &mut [u16]) -> Result<(), TokzipError>`
  - `pub fn decode_block_v2_u32(data: &[u8], num_tokens: usize, model: &BigramLzModel, out: &mut [u32]) -> Result<(), TokzipError>`

- [ ] **Step 1: Write failing tests**
  - `test_v2_roundtrip_realistic_text_like_u16`: synthetic phrase-repeating + Zipfian 4,096-token block round-trips bit-identically and compresses strictly smaller than Order-0 rANS.
  - `test_v2_overlapping_lz_run_length`: `[7, 9, 7, 9, 7, 9, ...]` (`dist = 2, ml = 17`) and `[42; 4096]` (`dist = 1`) round-trip bit-identically.
  - `test_v2_edge_lengths_and_empty`: lengths `0, 1, 2, 3, 5, 17, 4095, 4096`.
  - `test_v2_u32_large_vocab_roundtrip`: `vocab_size = 128_256` with tokens `> 65,535`, bigram hits, LZ matches, and rank-bucketed literals.
  - `test_v2_rejects_malformed_block_payloads`: truncated header/streams, bigram hit at `pos == 0`, `r >= row_len[prev]`, `dist == 0`, `dist > pos`, `pos + ml > num_tokens`, OOB `rk >= rank_to_tok.len()`, trailing extra bits, wrong `num_events` / `num_lz` — all return `Err(TokzipError::CorruptBlock(_))` without panicking.
- [ ] **Step 2: Run RED** (`cargo test --offline -p tokzip-core bigram_lz::tests`)
- [ ] **Step 3: Implement `bigram_lz.rs`**
  - Fast fixed-size 4-way hash table (`[u32; 4]` slots, e.g., `1 << 13` = 8,192 buckets = 128 KB stack/reusable vec, using a simple stamp/generation counter or cleared per block — zero `HashMap` overhead!) for 3-token matches (`ml = 3..=17`) and 1-slot direct hash table (`1 << 13` buckets) for short-distance 2-token matches (`dist < 1024`, taken when `r0 > 4 || r1 > 4`).
  - Block wire format: empty `[]` if `num_tokens == 0`; else `[num_events: u32 LE][num_lz: u32 LE][ev_rans_len: u32 LE][dist_rans_len: u32 LE][ev_rans_bytes][dist_rans_bytes][extra_bits_bytes]`.
  - Stage 2 decoder: fast non-overlapping `out.copy_within(src..src + ml, pos)` when `dist >= ml`, safe byte/token-by-token loop when `dist < ml`; zero `unsafe`; validates every invariant cleanly.
- [ ] **Step 4: Run GREEN** (`cargo fmt --check`, `cargo test --offline -p tokzip-core`, `cargo clippy --offline -p tokzip-core --all-targets -- -D warnings`)
- [ ] **Step 5: Commit** (`feat(core): add two-stage BigramLzRans block encoder and fast decoder`)

---

### Task 3: Wire `CodecId::BigramLzRans` into Writer, Reader, PyO3, Python API, and CLI

**Files:**
- Modify: `crates/core/src/writer.rs`
- Modify: `crates/core/src/reader.rs`
- Modify: `crates/core/src/lib.rs`
- Modify: `crates/py/src/lib.rs`
- Modify: `python/tokzip/__init__.py`
- Modify: `python/tokzip/cli.py`
- Modify: `tests/python/test_tokzip.py`

**Interfaces:**
- Consumes: `BigramLzModel`, `BigramTable`, `analyze_block_*`, `encode_analyzed_block`, `decode_block_v2_*`.
- Produces:
  - Rust: `pub fn write_u16_file_with_codec(path: &Path, tokens: &[u16], vocab_size: u32, block_tokens: u32, codec: CodecId) -> Result<Header, TokzipError>` and `write_u32_file_with_codec(...)` (existing `write_u16_file` / `write_u32_file` preserved calling `CodecId::RansOrder0` for full backward compatibility).
  - Rust: `TzpReader` holds `enum ReaderModel { Empty, RansOrder0(DecodeTable), BigramLz(BigramLzModel) }` and dispatches cleanly across `read_block_*`, `read_range_*`, `read_all_*`, and `verify_sha256`.
  - Python: `encode_bin(..., codec: Literal["rans_order0", "bigram_lz"] = "bigram_lz")` and `encode_array(..., codec: Literal["rans_order0", "bigram_lz"] = "bigram_lz")`; `TzpShard.codec` property returning `"rans_order0"` or `"bigram_lz"`; CLI `tokzip encode --codec bigram_lz|rans_order0` (default `bigram_lz`) and `tokzip inspect` showing `codec`.

- [ ] **Step 1: Write failing Rust & Python tests**
  - Rust (`reader::tests`): `test_v2_shard_roundtrip_u16_and_partial_block`, `test_v2_shard_roundtrip_u32`, `test_v2_empty_shard_and_tampered_sha256`, verifying v1 `RansOrder0` and v2 `BigramLzRans` coexist seamlessly in `TzpReader::open`.
  - Python (`tests/python/test_tokzip.py`): `test_codec_bigram_lz_roundtrip_u16_u32_and_cli` verifying both `codec="rans_order0"` and `codec="bigram_lz"`, `shard.codec`, `TzpDataset`, CLI `--codec`, and invalid codec raising `ValueError`.
- [ ] **Step 2: Run RED**
- [ ] **Step 3: Implement wiring across `writer.rs`, `reader.rs`, `crates/py/src/lib.rs`, `python/tokzip/__init__.py`, `cli.py`**
  - In `writer.rs` for `BigramLzRans`: compute SHA-256 + unigram counts (`rank_to_tok`, `tok_to_rank`) + `BigramTable` in parallel; run `analyze_block_*` across all blocks in parallel with Rayon; accumulate exact `ev_counts` & `dist_counts` to build `ev_model` (`prob_bits = 13`) and `dist_model` (`prob_bits = 10`); run `encode_analyzed_block` across all blocks in parallel with Rayon; write `[Header | BigramLzModel | Block Payloads | BlockIndex | footer_offset]`.
- [ ] **Step 4: Run GREEN** (`cargo fmt --check`, `cargo test --offline --workspace`, `cargo clippy --offline --workspace --all-targets -- -D warnings`, `maturin develop --release`, `pytest tests/python/test_tokzip.py -v`)
- [ ] **Step 5: Commit** (`feat(core,py): wire CodecId::BigramLzRans through writer, reader, PyO3, and CLI`)

---

### Task 4: Benchmark `tokzip_v2` (`bigram_lz`) vs `zstd_whole_l19` on Real 64 MiB FineWeb & Update `NOTES.md`

**Files:**
- Modify: `benchmarks/bench_layer1.py`
- Modify: `tests/python/test_tokzip.py`
- Modify: `NOTES.md`

**Interfaces:**
- Consumes: `tokzip.encode_bin(..., codec="rans_order0" | "bigram_lz")`, `tokzip.TzpShard`.
- Produces: 8-codec comparison table (`raw_u16`, `lz4`, `snappy`, `zstd_block_4k`, `zstd_whole_l3`, `zstd_whole_l19`, `tokzip_v1` [`rans_order0`], `tokzip_v2` [`bigram_lz`]).

- [ ] **Step 1: Update `test_benchmark_harness_smoke` to verify both `tokzip_v1` and `tokzip_v2` pass SHA-256 and shrink below `raw_u16` and `zstd_block_4k`**
- [ ] **Step 2: Update `benchmarks/bench_layer1.py` to benchmark both `tokzip_v1` (`rans_order0`) and `tokzip_v2` (`bigram_lz`)**
- [ ] **Step 3: Run full pytest suite + real 64 MiB FineWeb benchmark (`/tmp/fineweb_real_64mib.bin`, `block_tokens = 4096`, and also check `16384`)**
  - Verify whether `tokzip_v2` beats `zstd_whole_l19` (`40.45 MB` / `9.64 bits/tok`, `447 MB/s`) on size AND hits `>= 500 MB/s` 1T decode with O(1) random seeks!
  - Record exact numbers honestly in `NOTES.md`.
- [ ] **Step 4: Commit** (`feat(bench): benchmark tokzip_v2 (bigram_lz) vs zstd-19 on real 64 MiB FineWeb`)
