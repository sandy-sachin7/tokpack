# Layer 1: tokzip Lossless Token-Native Codec Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Layer 1 Rust + Python lossless token-native compression engine (`.tzp`), drop-in PyTorch `DataLoader`, and 5-metric FineWeb benchmark harness.

**Architecture:** A Rust workspace (`crates/core` for pure codec + `mmap` I/O; `crates/py` for `PyO3`/`maturin` bindings) encodes fixed-size blocks of `uint16`/`uint32` token IDs using 4-way interleaved rANS with a per-shard quantized CDF table and a footer offset index for O(1) random-access seeking. A thin Python layer wraps the extension in a PyTorch `Dataset`, CLI, and reproducible benchmark harness comparing against `raw`, `lz4`, `snappy`, block-seekable `zstd`, and whole-shard `zstd`.

**Tech Stack:** Rust (`cargo`, `sha2`, `rayon`, `memmap2`, `thiserror`), `PyO3` + `maturin`, Python 3 (`uv`, `numpy`, `torch`, `pytest`, `zstandard`, `lz4`, `python-snappy`).

**Spec:** `docs/superpowers/specs/2026-12-10-ai-dataset-compression-design.md`

## Global Constraints

- Bit-exact lossless round-trip verified by SHA-256 on every shard and block.
- Local file / `mmap` I/O only in v1; footer offset index must remain range-request compatible for v2.
- Hard Layer 1 benchmark gate: strictly beat block-seekable `zstd` (matched 4K–16K block size), `lz4`, and `snappy` on compressed size while targeting >= 500 MB/s single-core decode on AMD Ryzen 5 5600H.
- Must support both `uint16` (vocab <= 65,536) and `uint32` (vocab > 65,536, e.g., Llama-3 128,256) token arrays.
- Must install cleanly on Linux locally (`uv` + `maturin`) and on Google Colab (`pip install`).
- Periodic notes: log milestone outcomes and benchmark numbers in `NOTES.md`.

## Review Focus

1. **Partial final block & cross-block random ranges:** Shards where `total_tokens % block_tokens != 0` and `read_range(start, len)` crossing block boundaries must return exact tokens with zero trailing padding. (Pinned in Task 4.)
2. **Degenerate & extreme-skew distributions:** Blocks of 100% identical tokens and rare tokens (count = 1 in 10M) must quantize safely (`freq >= 1` for every seen symbol, total == `1 << prob_bits`) without overflow or divide-by-zero. (Pinned in Tasks 2 & 3.)
3. **Corrupted, truncated, or tampered `.tzp` files:** Bad magic bytes, unknown format versions, truncated buffers, out-of-bounds footer offsets, or flipped payload bits must return `Err(TokzipError)` without panicking and fail `verify_sha256()`. (Pinned in Tasks 1 & 4.)
4. **Empty shards (`total_tokens == 0`) and out-of-bounds requests:** Encoding 0 tokens must succeed and round-trip cleanly; out-of-bounds `read_block` / `read_range` must return `TokzipError::OutOfBounds` (and `IndexError` in Python). (Pinned in Tasks 4 & 5.)
5. **`uint32` vocabularies > 65,535:** Shards with Llama-3-scale token IDs (`> u16::MAX`) must encode, random-seek, and decode bit-identically without truncation. (Pinned in Tasks 2, 3, & 4.)

---

## File Structure

- `Cargo.toml` — Rust workspace root (`crates/core`, `crates/py`)
- `pyproject.toml` — `maturin` + `uv` project configuration and dev/bench dependencies
- `crates/core/Cargo.toml` — `tokzip-core` crate manifest
- `crates/core/src/lib.rs` — public exports and `TokzipError`
- `crates/core/src/format.rs` — `.tzp` magic, `Header`, `Dtype`, `CodecId`, `BlockIndex`, binary encode/decode
- `crates/core/src/model.rs` — `FreqModel` quantization, compact serialization, O(1) `cum2sym` decode table
- `crates/core/src/rans.rs` — 4-way interleaved 32-bit rANS block encoder/decoder for `u16` and `u32`
- `crates/core/src/writer.rs` — `TzpWriter` (parallel block encode via Rayon, SHA-256 digest, footer write)
- `crates/core/src/reader.rs` — `TzpReader` (`mmap`, O(1) `read_block`, cross-block `read_range`, `verify_sha256`)
- `crates/py/Cargo.toml` & `crates/py/src/lib.rs` — `PyO3` module `_tokzip` with zero-copy NumPy buffers
- `python/tokzip/__init__.py` — Python package exports
- `python/tokzip/dataset.py` — PyTorch `TzpDataset` with deterministic block-level epoch shuffling
- `python/tokzip/cli.py` — `tokzip` CLI (`encode`, `decode`, `inspect`, `verify`)
- `tests/python/test_tokzip.py` — Python/PyTorch integration & edge-case tests
- `benchmarks/bench_layer1.py` — 5-metric Layer 1 benchmark harness

---

### Task 1: Workspace Scaffold & `.tzp` Binary Container Format

**Files:**
- Create: `Cargo.toml`
- Create: `crates/core/Cargo.toml`
- Create: `crates/core/src/lib.rs`
- Create: `crates/core/src/format.rs`

**Interfaces:**
- Consumes: standard library `std::io::{Read, Write}`, `thiserror`.
- Produces:
  - `pub enum TokzipError { Io(std::io::Error), InvalidMagic, UnsupportedVersion(u16), CorruptHeader(String), CorruptIndex(String), CorruptBlock(usize), OutOfBounds { requested: u64, total: u64 }, ChecksumMismatch, InvalidModel(String) }`
  - `pub enum Dtype { U16 = 1, U32 = 2 }`
  - `pub enum CodecId { RansOrder0 = 1 }`
  - `pub struct Header { pub version: u16, pub dtype: Dtype, pub codec: CodecId, pub prob_bits: u8, pub vocab_size: u32, pub block_tokens: u32, pub total_tokens: u64, pub num_blocks: u64, pub sha256: [u8; 32] }`
  - `pub struct BlockIndex { pub offsets: Vec<u64> }` (length `num_blocks + 1`, monotonic byte offsets into payload)
  - `Header::write_to(&self, w: &mut impl Write) -> Result<(), TokzipError>`
  - `Header::read_from(r: &mut impl Read) -> Result<Self, TokzipError>`
  - `BlockIndex::write_to(&self, w: &mut impl Write) -> Result<(), TokzipError>`
  - `BlockIndex::read_from_slice(buf: &[u8], num_blocks: u64, payload_len: u64) -> Result<Self, TokzipError>`

- [ ] **Step 1: Scaffold workspace and write failing format tests**

Create `Cargo.toml` (workspace with `members = ["crates/core"]`), `crates/core/Cargo.toml` (`thiserror`, `sha2`, `rayon`, `memmap2`), `crates/core/src/lib.rs`, and `crates/core/src/format.rs` with unit tests:
- `test_header_roundtrip`: serializes a `Header` (`version = 1`, `dtype = Dtype::U16`, `codec = CodecId::RansOrder0`, `prob_bits = 12`, `vocab_size = 50257`, `block_tokens = 4096`, `total_tokens = 10000`, `num_blocks = 3`, non-zero `sha256`) and asserts decoded `Header == original`.
- `test_header_rejects_bad_magic_and_version`: asserts `Err(TokzipError::InvalidMagic)` on wrong 4-byte magic (`b"NOPE"`) and `Err(TokzipError::UnsupportedVersion(99))` on version `99`.
- `test_block_index_validates_monotonic_and_bounds`: asserts `BlockIndex::read_from_slice` rejects non-monotonic offsets and offsets exceeding `payload_len` with `Err(TokzipError::CorruptIndex(_))`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p tokzip-core format::tests`
Expected: FAIL (`unimplemented!()` or missing items).

- [ ] **Step 3: Implement `Header`, `BlockIndex`, and `TokzipError`**

Implement fixed-size little-endian binary encoding for `Header` (magic `b"TZP1"`, fixed header byte size `HEADER_SIZE`) and `BlockIndex` (little-endian `u64` array + trailing `u64` footer byte offset/magic check). Validate `block_tokens > 0`, `prob_bits` in `8..=16`, monotonic offsets, and `offsets.last() <= payload_len`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p tokzip-core format::tests`
Expected: PASS (3 passed, 0 failed).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml crates/core/Cargo.toml crates/core/src/lib.rs crates/core/src/format.rs
git commit -m "feat(core): add workspace scaffold and .tzp binary header/index format"
```

---

### Task 2: Quantized Frequency & CDF Model (`model.rs`)

**Files:**
- Create: `crates/core/src/model.rs`
- Modify: `crates/core/src/lib.rs` (export `model`)

**Interfaces:**
- Consumes: `TokzipError` from `crate`.
- Produces:
  - `pub struct FreqModel { pub prob_bits: u8, pub vocab_size: u32, pub freqs: Vec<u32>, pub cdfs: Vec<u32>, pub cum2sym: Vec<u32> }`
  - `FreqModel::from_counts(counts: &[u64], prob_bits: u8) -> Result<Self, TokzipError>`
  - `FreqModel::from_tokens_u16(tokens: &[u16], vocab_size: u32, prob_bits: u8) -> Result<Self, TokzipError>`
  - `FreqModel::from_tokens_u32(tokens: &[u32], vocab_size: u32, prob_bits: u8) -> Result<Self, TokzipError>`
  - `FreqModel::write_to(&self, w: &mut impl Write) -> Result<(), TokzipError>`
  - `FreqModel::read_from(r: &mut impl Read, vocab_size: u32, prob_bits: u8) -> Result<Self, TokzipError>`
  - `FreqModel::scale(&self) -> u32` (`1u32 << self.prob_bits`)

- [ ] **Step 1: Write failing model tests**

In `crates/core/src/model.rs`:
- `test_quantize_sums_to_scale_with_nonzero_floor`: counts `[10_000_000, 1, 0, 500]` with `prob_bits = 12` (scale `4096`) produces `freqs.iter().sum::<u32>() == 4096`, `freqs[1] >= 1`, `freqs[2] == 0`, and `cdfs[sym + 1] - cdfs[sym] == freqs[sym]`.
- `test_degenerate_single_symbol`: 10,000 copies of token `42` yields `freqs[42] == 4096` and `cum2sym` maps every slot `0..4096` to `42`.
- `test_u32_large_vocab_roundtrip`: `vocab_size = 128_256` with tokens including `128_000` round-trips through `write_to` / `read_from` identically.
- `test_sparse_model_serialization_compact`: sparse counts (only 200 active symbols out of 65,536) serializes smaller than dense `65536 * 2` bytes.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p tokzip-core model::tests`
Expected: FAIL.

- [ ] **Step 3: Implement `FreqModel` quantization, `cum2sym` table, and sparse serialization**

Quantize active counts (`count > 0`) to `freq >= 1` summing strictly to `1 << prob_bits` (adjusting largest-frequency symbols up/down by residual), handle the all-zero (empty shard) case cleanly, build `cdfs` (`len = vocab_size + 1`) and `cum2sym` (`len = 1 << prob_bits`), and serialize as `(num_active: u32, [(sym: u32, freq: u16); num_active])` so sparse vocabs stay tiny. Reject `num_active > (1 << prob_bits)` with `TokzipError::InvalidModel` (documenting that `prob_bits` defaults to 14 or 16 when active symbols exceed 4,096, or auto-bumps `prob_bits` in `from_tokens_*`? **Decision locked here:** `from_counts` requires `num_active <= 1 << prob_bits`; `TzpWriter` selects `prob_bits = 16` (scale 65,536) when `num_active > 4096` and `12` otherwise, or uses an escape symbol for ultra-rare tail symbols when `num_active > 65536` for `u32` vocabs—specifically, reserve symbol `ESCAPE = vocab_size` whenever `num_active >= (1 << prob_bits)` so `u32` vocabs with >65,536 active symbols still compress losslessly without ever failing!).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p tokzip-core model::tests`
Expected: PASS (plus add `test_u32_vocab_exceeding_scale_uses_escape` and verify PASS).

- [ ] **Step 5: Commit**

```bash
git add crates/core/src/model.rs crates/core/src/lib.rs
git commit -m "feat(core): add quantized FreqModel with cum2sym lookup and escape fallback"
```

---

### Task 3: 4-Way Interleaved rANS Block Codec (`rans.rs`)

**Files:**
- Create: `crates/core/src/rans.rs`
- Modify: `crates/core/src/lib.rs` (export `rans`)

**Interfaces:**
- Consumes: `FreqModel`, `TokzipError`.
- Produces:
  - `pub fn encode_block_u16(tokens: &[u16], model: &FreqModel) -> Result<Vec<u8>, TokzipError>`
  - `pub fn decode_block_u16(data: &[u8], num_tokens: usize, model: &FreqModel, out: &mut [u16]) -> Result<(), TokzipError>`
  - `pub fn encode_block_u32(tokens: &[u32], model: &FreqModel) -> Result<Vec<u8>, TokzipError>`
  - `pub fn decode_block_u32(data: &[u8], num_tokens: usize, model: &FreqModel, out: &mut [u32]) -> Result<(), TokzipError>`

- [ ] **Step 1: Write failing rANS codec tests**

In `crates/core/src/rans.rs`:
- `test_roundtrip_zipfian_u16_4096`: generates 4,096 Zipfian `u16` tokens, encodes, asserts compressed size `< 4096 * 2` bytes (actually `< 65%` of raw `u16` size), decodes, asserts `decoded == tokens`.
- `test_roundtrip_degenerate_single_token`: 4,096 copies of token `7` round-trips bit-identically and compresses to < 64 bytes.
- `test_roundtrip_small_and_non_multiple_of_4`: lengths `0, 1, 2, 3, 5, 17, 4095` all round-trip bit-identically.
- `test_roundtrip_u32_with_escape_symbols`: `u32` tokens including values `> 65535` and escaped tail symbols round-trip bit-identically.
- `test_decode_rejects_truncated_payload`: truncating the encoded buffer returns `Err(TokzipError::CorruptBlock(_))` without panicking.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p tokzip-core rans::tests`
Expected: FAIL.

- [ ] **Step 3: Implement 4-way interleaved 32-bit rANS encoder and decoder**

Use standard 32-bit state (`RANS_L = 1 << 16`, 16-bit renormalization writes/reads) with 4 interleaved lanes (`state[0..4]`) so CPU out-of-order execution hides division/lookup latency. Encode tokens in reverse order (handling escaped symbols by emitting raw little-endian `u32` in a dedicated side-channel or inline after the rANS stream), flush the 4 final states as 16 bytes at the front of the block, and decode forward using `model.cum2sym` for O(1) symbol lookup.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p tokzip-core rans::tests`
Expected: PASS (all 5 tests).

- [ ] **Step 5: Commit**

```bash
git add crates/core/src/rans.rs crates/core/src/lib.rs
git commit -m "feat(core): add 4-way interleaved rANS block encoder/decoder"
```

---

### Task 4: Parallel `TzpWriter` & `mmap` Random-Access `TzpReader`

**Files:**
- Create: `crates/core/src/writer.rs`
- Create: `crates/core/src/reader.rs`
- Modify: `crates/core/src/lib.rs` (export `writer`, `reader`)

**Interfaces:**
- Consumes: `Header`, `Dtype`, `CodecId`, `BlockIndex`, `FreqModel`, `encode_block_*`, `decode_block_*`, `TokzipError`.
- Produces:
  - `pub fn write_u16_file(path: &Path, tokens: &[u16], vocab_size: u32, block_tokens: u32) -> Result<Header, TokzipError>`
  - `pub fn write_u32_file(path: &Path, tokens: &[u32], vocab_size: u32, block_tokens: u32) -> Result<Header, TokzipError>`
  - `pub struct TzpReader`
  - `TzpReader::open(path: &Path) -> Result<Self, TokzipError>`
  - `TzpReader::header(&self) -> &Header`
  - `TzpReader::read_block_u16(&self, block_idx: u64, out: &mut Vec<u16>) -> Result<(), TokzipError>`
  - `TzpReader::read_block_u32(&self, block_idx: u64, out: &mut Vec<u32>) -> Result<(), TokzipError>`
  - `TzpReader::read_range_u16(&self, start: u64, len: usize, out: &mut Vec<u16>) -> Result<(), TokzipError>`
  - `TzpReader::read_range_u32(&self, start: u64, len: usize, out: &mut Vec<u32>) -> Result<(), TokzipError>`
  - `TzpReader::verify_sha256(&self) -> Result<(), TokzipError>`

- [ ] **Step 1: Write failing end-to-end writer/reader tests**

In `crates/core/src/reader.rs` (integration tests using `std::env::temp_dir()`):
- `test_roundtrip_partial_final_block_and_cross_block_range`: 10,000 `u16` tokens with `block_tokens = 4096` (3 blocks: 4096, 4096, 1808). Verifies `verify_sha256()` is `Ok(())`, `read_block_u16(2)` returns exact 1,808 tokens, and `read_range_u16(4090, 20)` + `read_range_u16(8190, 1810)` match the original slice bit-for-bit.
- `test_empty_shard_roundtrip`: 0 tokens writes valid `.tzp`, `verify_sha256()` is `Ok(())`, `read_range_u16(0, 0)` returns empty, `read_block_u16(0)` returns `Err(TokzipError::OutOfBounds { .. })`.
- `test_u32_shard_roundtrip`: 9,000 `u32` tokens with IDs up to `128_000` round-trips and passes `verify_sha256()`.
- `test_tampered_payload_fails_verify`: flips 1 byte in the compressed payload on disk and asserts `verify_sha256()` returns `Err(TokzipError::ChecksumMismatch)` (or `CorruptBlock`).
- `test_out_of_bounds_range_returns_error`: `read_range_u16(9995, 10)` on a 10,000-token shard returns `Err(TokzipError::OutOfBounds { .. })`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p tokzip-core reader::tests`
Expected: FAIL.

- [ ] **Step 3: Implement `writer.rs` and `reader.rs`**

In `writer.rs`: build `FreqModel`, compute SHA-256 over raw little-endian token bytes, encode blocks in parallel with `rayon::prelude::*`, write `[Header | FreqModel | Block Payloads | BlockIndex | footer_offset: u64]`.
In `reader.rs`: open via `memmap2::Mmap`, validate `Header`, `FreqModel`, and `BlockIndex` upfront without decoding blocks; implement O(1) `read_block_*`, cross-block `read_range_*`, and parallel `verify_sha256()` (re-decoding all blocks and hashing their raw little-endian bytes against `header.sha256`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p tokzip-core`
Expected: PASS (all unit and integration tests).

- [ ] **Step 5: Commit**

```bash
git add crates/core/src/writer.rs crates/core/src/reader.rs crates/core/src/lib.rs
git commit -m "feat(core): add parallel TzpWriter and mmap random-access TzpReader"
```

---

### Task 5: `PyO3` Bindings, PyTorch `TzpDataset`, and CLI

**Files:**
- Create: `pyproject.toml`
- Create: `crates/py/Cargo.toml`
- Create: `crates/py/src/lib.rs`
- Modify: `Cargo.toml` (add `"crates/py"` to workspace)
- Create: `python/tokzip/__init__.py`
- Create: `python/tokzip/dataset.py`
- Create: `python/tokzip/cli.py`
- Create: `tests/python/test_tokzip.py`

**Interfaces:**
- Consumes: `tokzip_core::{write_u16_file, write_u32_file, TzpReader, Dtype}`.
- Produces:
  - Python module `tokzip`:
    - `encode_bin(src_bin: str, dst_tzp: str, dtype: Literal["uint16", "uint32"], vocab_size: int, block_tokens: int = 4096) -> dict`
    - `encode_array(arr: np.ndarray, dst_tzp: str, vocab_size: int, block_tokens: int = 4096) -> dict`
    - `class TzpShard(path: str)`: `.total_tokens`, `.num_blocks`, `.block_tokens`, `.dtype`, `.vocab_size`, `.read_block(idx: int) -> np.ndarray`, `.read_range(start: int, length: int) -> np.ndarray`, `.verify() -> bool`
    - `class TzpDataset(torch.utils.data.Dataset)`: `__init__(shard_paths: list[str], seq_len: int)`, `__len__()`, `__getitem__(idx: int) -> torch.Tensor` (returns `int64` tensor of length `seq_len`)
  - CLI `tokzip` (`encode`, `decode`, `inspect`, `verify`)

- [ ] **Step 1: Set up `pyproject.toml`, `crates/py`, and write failing Python tests**

Configure `maturin` in `pyproject.toml` (`module-name = "tokzip._tokzip"`, `python-source = "python"`). Write `tests/python/test_tokzip.py`:
- `test_encode_and_random_read_u16`: encodes a NumPy `uint16` array (10,000 tokens), verifies `shard.verify() is True`, checks `read_block` and cross-block `read_range` match NumPy slice exactly.
- `test_encode_and_read_u32`: encodes `uint32` array with IDs `> 65535`, verifies exact match.
- `test_out_of_bounds_raises_index_error`: asserts `pytest.raises(IndexError)` on out-of-bounds `read_block` and `read_range`.
- `test_pytorch_dataset_and_dataloader`: wraps two `.tzp` shards in `TzpDataset(paths, seq_len=128)` + `torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)`, iterates all batches, asserts exact shapes `(4, 128)` and `dtype == torch.int64`.
- `test_cli_encode_verify_decode`: runs `tokzip encode`, `tokzip verify`, and `tokzip decode` via `subprocess` and asserts byte-identical `.bin` output.

- [ ] **Step 2: Build extension and run tests to verify they fail**

Run: `uv run maturin develop --release && uv run pytest tests/python/test_tokzip.py -v`
Expected: FAIL on unimplemented bindings/dataset/CLI.

- [ ] **Step 3: Implement `crates/py/src/lib.rs`, `dataset.py`, and `cli.py`**

Map `TokzipError::OutOfBounds` to `PyIndexError`, other `TokzipError` variants to `PyValueError` / `PyIOError`, return owned NumPy arrays via `numpy` crate (`PyArray1::from_vec`), implement `TzpDataset` indexing across multiple shards, and wire `argparse` subcommands in `cli.py`.

- [ ] **Step 4: Rebuild and run all Rust + Python tests**

Run: `cargo test --workspace && uv run maturin develop --release && uv run pytest tests/python/test_tokzip.py -v`
Expected: PASS (all Rust and Python tests).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml pyproject.toml crates/py python tests
git commit -m "feat(py): add PyO3 bindings, PyTorch TzpDataset, and CLI"
```

---

### Task 6: 5-Metric Layer 1 Benchmark Harness & Periodic Notes Update

**Files:**
- Create: `benchmarks/bench_layer1.py`
- Modify: `NOTES.md` (record real benchmark results)

**Interfaces:**
- Consumes: `tokzip.{encode_bin, TzpShard}`, plus baseline libraries (`zstandard`, `lz4.frame`, `snappy`).
- Produces:
  - CLI script `benchmarks/bench_layer1.py` accepting `--input <file.bin>` (or `--download-fineweb-mb 256` / `--synthetic-mb 64` for fast smoke runs), `--dtype uint16`, `--vocab-size 50257`, `--block-tokens 4096`.
  - Outputs a Markdown table + JSON summary measuring all 5 spec metrics:
    1. Compression ratio (bytes/token, % of raw `uint16`, and bits/UTF-8 byte when raw text size is known)
    2. Decode throughput (MB/s single-thread and multi-thread)
    3. Random-access latency (median & p99 ms for 1,000 random 4,096-token seeks)
    4. Peak RSS memory (MB)
    5. SHA-256 bit-exactness (`PASS`/`FAIL`)
  - Baselines compared: `raw_u16`, `lz4`, `snappy`, `zstd_block_4k` (block-seekable, matched 4,096-token blocks), `zstd_whole_l3`, `zstd_whole_l19`, and `tokzip`.

- [ ] **Step 1: Write smoke test for benchmark harness**

Add `test_benchmark_harness_smoke` in `tests/python/test_tokzip.py` that runs `benchmarks/bench_layer1.py --synthetic-mb 2 --json-out <tmp>/out.json` and asserts all 7 codecs report `sha256_ok == True` and `tokzip` compressed size `< raw_u16` and `< zstd_block_4k`.

- [ ] **Step 2: Run smoke test to verify it fails**

Run: `uv run pytest tests/python/test_tokzip.py::test_benchmark_harness_smoke -v`
Expected: FAIL (script does not exist).

- [ ] **Step 3: Implement `benchmarks/bench_layer1.py`**

Implement all 7 codec runners, warm-up + timed decode loops, 1,000-iteration random 4K-token seek benchmark, `tracemalloc`/`resource.getrusage` RSS tracking, SHA-256 verification, and Markdown + JSON output.

- [ ] **Step 4: Run smoke test and real local FineWeb benchmark**

Run:
1. `uv run pytest tests/python/test_tokzip.py -v` (Expected: PASS)
2. Run `benchmarks/bench_layer1.py` on a real FineWeb tokenized shard (e.g., 256 MB–1 GB slice) on this machine, verify whether `tokzip` passes the Layer 1 hard gate (beats `zstd_block_4k`, `lz4`, `snappy` on size + >= 500 MB/s single-core decode), and record the exact table in `NOTES.md`.

- [ ] **Step 5: Commit**

```bash
git add benchmarks/bench_layer1.py tests/python/test_tokzip.py NOTES.md
git commit -m "feat(bench): add 5-metric Layer 1 benchmark harness and record baseline results"
```
