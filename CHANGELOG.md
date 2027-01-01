# Changelog

All notable changes to `tokpack` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.1] - 2027-01-02

### Fixed

- **Remote prefetcher fork safety & concurrency (`crates/core/src/remote.rs`)**:
  - Prevented forked-child deadlocks by forgetting parent-owned Tokio `Runtime` and `ObjectStore` instances on both post-fork replacement and `Drop` when `pid != std::process::id()`, with zero `unsafe`.
  - Shared one shard-wide `Semaphore` across overlapping `prefetch_ranges`, `prefetch_ranges_async`, and demand reads (rebuilt after fork), added `InFlightGuard` panic cleanup, and precomputed the increasing offset prefix in O(n) inside `infer_payload_start_from_footer`.
- **Distributed loader checkpointing & packed prefetch (`python/tokpack/engine.py`)**:
  - Fingerprinted loader config (`mode`, `seq_len`, `batch_size`, `eos_token_id`) plus each shard's `[sha256, total_tokens, doc_count, doc_bounds_hash]` in `state_dict()` and enforced it in `load_state_dict()`.
  - Simulated packed-mode `_prefetch_ahead` across `batch_size * seq_len` tokens using O(1) `DOC1` document ranges.
- **Multimodal codec, reference decoder, & WASM hardening (`crates/core/src/multimodal.rs`, `reference/tpk_ref_decode.py`, `crates/wasm/src/lib.rs`)**:
  - Bounded untrusted `num_events` in both Rust (`try_reserve_exact` + `MAX_BLOCK_TOKENS`) and Python (`max_events` check before allocation) to prevent OOM on corrupt v3 blocks.
  - Enforced `MAX_RVQ_TOTAL_MODEL_SYMBOLS = 1 << 22` across groups in both Rust and Python before allocating group frequency tables, and checked `out.len() == num_tokens` in `RvqModel::decode_block_u16`.
  - Added `RvqModel::validate()` (checking group counts, `vocab_bits`, and per-group `freqs`/`cdfs` table lengths) before encoding or decoding.
  - Updated `WasmTpkDecoder::block_sizes` to propagate errors as `Result<Vec<u32>, JsValue>` and avoided `u32` narrowing on `num_blocks` and `doc_count`.
- **CI**: pinned `thiserror 2.0.12` on the Rust `1.80.0` MSRV job and isolated the Linux `os.fork()` test in a clean subprocess.

## [2.0.0] - 2026-12-29

### Added

- Milestone 1 (distributed streaming engine and `DOC1` boundaries):
  - Additive in-file `DOC1` footer TLV extension (`crates/core/src/format.rs`, `writer.rs`, `reader.rs`, `docs/FORMAT.md`, `tests/vectors/v2_u32_docs.tpk`) embedding ULEB128 document boundaries with CRC-32 verification and strict sum/count bounds checks. Exposes `write_u16_file_with_docs`, `write_u32_file_with_docs`, `TpkReader::doc_count`/`doc_range`/`read_doc_u16`/`u32`, `TpkBlockDecoder::doc_count`/`doc_range`, Python `encode_array(..., doc_lengths=...)`, `encode_hf_shards(..., embed_docs=True)`, `TpkShard.doc_count`/`doc_range`/`read_doc`, and `DOC1` support in `reference/tpk_ref_decode.py` and `tokpack.megatron` (`tpk_to_megatron(..., src_idx=None)`).
  - Native Rust async object-store prefetcher (`tokpack-core` optional feature `remote` in `crates/core/src/remote.rs`, backed by `object_store` + `tokio`) supporting `s3://`, `gs://`, `r2://`, `http://`, `https://`, and `file://` with 3-request shard open, coalesced `get_range` reads, `ETag` validation, bounded decoded-block LRU cache, PID-safe lazy Tokio runtime, and GIL-free `_RustRemoteShard` bindings. Added `backend: Literal["auto", "rust", "python"] = "auto"` to `tokpack.open_remote`.
  - Deterministic distributed pretraining data engine (`tokpack.engine`: `TpkMixSource`, `DistributedTpkLoader`) with O(1)-memory Feistel cycle-walking permutation, zero-communication `(rank, world_size)` sharding, weighted multi-source mixing, background `prefetch_ranges`, `fsl` and `DOC1`-backed `packed` (`doc_ids` + `cu_seqlens`) modes, and JSON-serializable `< 1 KB` `state_dict()` / `load_state_dict()` resume. Includes `examples/distributed_zero_disk_training.py` and `tests/python/test_engine.py`.
  - Streaming engine benchmark (`benchmarks/bench_streaming_engine.py`) comparing `backend="rust"`, `backend="python"`, and raw HTTP Range over a local RTT-injected HTTP/1.1 Range server. Results recorded in `docs/BENCHMARKS.md`.
- Milestone 2 (multimodal discrete token codec):
  - `CodecId = 3` (`MultimodalRvqRans`, `crates/core/src/multimodal.rs`) for multi-codebook Audio RVQ and spatio-temporal Video VQ discrete token shards (`uint16` and `uint32`), with golden vectors `tests/vectors/v3_multimodal_rvq_u16.tpk` and `tests/vectors/v3_multimodal_video_u32.tpk`, pure-Python decoder support in `reference/tpk_ref_decode.py`, Python `encode_multimodal` / `read_frames` bindings, `tests/python/test_multimodal.py`, and benchmark `benchmarks/bench_multimodal.py`.
- Milestone 3 (WASM core and browser explorer):
  - `no_std`-compatible / `tokpack-core --no-default-features` build support with zero async/network or filesystem dependencies.
  - `crates/wasm` WebAssembly package (`60.2 KiB` gzipped `tokpack_wasm_bg.wasm`) and static browser explorer in `web/` (`index.html`, `app.js`, `style.css`).
- CI coverage in `.github/workflows/ci.yml` for `cargo check -p tokpack-core --no-default-features`, `cargo test -p tokpack-core --features remote`, `cargo clippy --workspace --all-features --all-targets -- -D warnings`, and `NO_PROXY=127.0.0.1,localhost` for local HTTP tests.

## [1.0.0] - 2026-12-27

### Added

- Frozen `TPK1` v1.0.0 format contract with additive footer extension policy (`docs/FORMAT.md`): appends a 4-byte `metadata_crc32` (IEEE CRC-32 over `header[0..65] || model_bytes`) after the per-block CRC-32 table so every partial and remote read detects 1-bit corruption in the header, model section, or block payloads while keeping all legacy `TPK1` shards readable indefinitely.
- Verified end-to-end across Rust (`tokpack-core` `73/73` unit tests + standalone downstream Cargo consumer smoke test), pure-Python reference decoder (`reference/tpk_ref_decode.py` + 500-case differential fuzzing), and Python `3.10–3.14+` (`cp310` + `cp311-abi3` wheels across Linux `x86_64`/`aarch64`, macOS `arm64`, and Windows `amd64`).

## [1.0.0-rc.2] - 2026-12-27

### Fixed

- Updated `benchmarks/bench_layer1.py` (`_read_tpk_model_bytes`) and `benchmarks/bench_ablation.py` (`_verify_tokpack_shard`) to read `offsets[-1]` at `footer_offset + num_blocks * 8`, supporting both legacy and per-block CRC-32 `TPK1` footers.
- Fixed downstream Rust consumer smoke test in `.github/workflows/ci.yml` (`verify_sha256()` `Result<(), _>` handling and `tests/vectors/v2_u32.tpk` path).

## [1.0.0-rc.1] - 2026-12-16

### Added

- Backward-compatible per-block IEEE CRC-32 checksum table (`num_blocks * 4` little-endian `u32` bytes appended to `BlockIndex` in the `TPK1` footer, `0.0078 bits/token` overhead). Verified on every local and remote partial block decode in both `tokpack-core` (`TpkReader` / `TpkBlockDecoder`) and the pure-Python reference decoder (`reference/tpk_ref_decode.py`), while legacy `TPK1` shards without per-block CRCs remain 100% readable.
- Remote object-consistency and retry contract in `tokpack.open_remote()` (`python/tokpack/remote.py`): captures `ETag` on open, sends `If-Match` on subsequent `Range` requests, fails closed on `412 Precondition Failed` / `ETag` change / `Content-Range` mismatch, and retries transient `429`/`500`/`502`/`503`/`504` responses with bounded exponential backoff.
- Python `3.14` clean-venv `cp311-abi3` wheel verification job and standalone downstream Rust `tokpack-core` consumer smoke test in `.github/workflows/ci.yml`.
- Verified live GCP Colab -> Hugging Face Hub 1–16 thread concurrency (`0.65 M tok/s`, `-62.8%` real egress) and NVIDIA L4 50-step GPU training (`5809b619177b18b3` 50-batch SHA-256 parity, `12.34 -> 7.96` loss) results in `README.md`.

## [0.3.1] - 2026-12-15

### Added

- Lossless two-way `llm.c` / `modded-nanogpt` (`.bin`, 1,024-byte header, magic `20240520` `uint16`/`uint32` and Llama-3 `20240801`) converter and drop-in loader (`tokpack.llmc`: `llmc_to_tpk`, `tpk_to_llmc`, `load_llmc_tokens`) with runnable example (`examples/modded_nanogpt_dropin.py`) and 4 unit tests.
- `abi3-py311` stable-ABI wheel builds (`cp311-abi3`) covering Python `3.11`, `3.12`, `3.13`, and `3.14+` alongside `cp310` wheels across Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`amd64`).
- Public FineWeb `o200k_base` `.tpk` shard on Hugging Face Hub (`SANTHOSHSACHIN/fineweb-tokpack-sample`) linked in `README.md` for zero-download `tokpack.open_remote()` testing (`-62.9%` steady-state egress).
- Live Hugging Face Hub remote GPU training benchmark notebook (`benchmarks/colab_remote_training_hf.ipynb`) and NVIDIA L4 Layer 2 FLOP-matched results recorded in `research/layer2_compressed_training/README.md`.

### Fixed

- `tokpack.open_remote()` (`python/tokpack/remote.py`) now rejects HTTP `200 OK` responses before reading the body by default (preventing unintended full-shard downloads when a server ignores `Range`), with an explicit `allow_full_download=True` opt-in.

## [0.3.0] - 2026-12-11

### Added

- Coalesced HTTP, S3, GCS, and Hugging Face Hub range reader (`tokpack.open_remote` / `RemoteTpkShard` in `python/tokpack/remote.py`, zero mandatory HTTP dependencies, persistent HTTP/1.1 Keep-Alive, redirect handling, bounded LRU decoded-block cache, and `RemoteStats`), backed by a transport-agnostic Rust `TpkBlockDecoder` (`crates/core/src/reader.rs`) and PyO3 `_TpkBlockDecoder`.
- Bandwidth-throttled remote streaming crossover benchmark (`benchmarks/bench_remote_range.py`): on `16K`-token random windows over a `50 MB/s` link, `tokpack_remote` fetches `63.0%` fewer bytes than raw HTTP Range (`2.42 MB` vs `6.55 MB`) and runs `1.53x` faster (`13.45` vs `8.81 M tok/s`); on `100 MB/s`, `1.21x` faster (`16.99` vs `14.05 M tok/s`).
- Parent-directory `fsync` after atomic rename in `crates/core/src/writer.rs` (`sync_parent_dir`) for Unix crash-atomicity.
- Differential fuzzing suite (`tests/python/test_differential_fuzz.py`) verifying 100% accept/reject and bit-exact agreement between Rust `TpkShard` and pure-Python `reference/tpk_ref_decode.py` across 500 mutated `.tpk` inputs.
- Component ablation mode (`benchmarks/bench_ablation.py --components`) isolating `rans_order0` (`16.55 b/tok`) -> log-bucketed literals (`11.47 b/tok`) -> `+tiered bigram` (`10.36 b/tok`) -> `+intra-block LZ77` (`9.75 b/tok`).
- Windows `x86_64` wheel builds and clean-venv install smoke tests (Python `3.10..3.13`) in `.github/workflows/release.yml`.
- Phase 2 compressed-domain LLM training research scaffold and FLOP-matched 3-arm Colab Pro notebook in `research/layer2_compressed_training/`.

## [0.2.0] - 2026-12-10

### Added

- Standalone zero-Rust, stdlib-only reference decoder (`reference/tpk_ref_decode.py`), 5 deterministic golden `.tpk` test vectors (`tests/vectors/`, `58 KB` total, `manifest.json`), 11 cross-verification tests (`tests/python/test_reference_decoder.py`), and formal format governance policy (`docs/COMPATIBILITY.md`).
- Crash-atomic `.tpk` writes in `crates/core/src/writer.rs` (sibling temp file + `flush()` + `sync_all()` + atomic `rename`, with automatic temp cleanup on error).
- Lossless two-way Megatron-LM / GPT-NeoX `MMapIndexedDataset` (`.bin`/`.idx`, `MMIDIDX\x00\x00`) converter in `python/tokpack/megatron.py` (`megatron_to_tpk`, `tpk_to_megatron`, preserving exact `.idx` document boundaries for `uint16` and `int32` corpora) with 9 roundtrip and validation tests.
- Attribution ablation harness (`benchmarks/bench_ablation.py`) comparing `rank_remap + ULEB128 + seekable zstd_dict (l=19)` against `tokpack` across FineWeb `o200k_base` (`-8.7%`), FineWeb `gpt2` (`-9.3%`), and Python/C/C++ code (`+1.0%`).
- Reproducible Google Colab larger-than-RAM cold-cache NVMe and GPU training benchmark notebook (`benchmarks/colab_cold_cache_nvme.ipynb`), verified on a `19.00 GB` (`4.75B` token) corpus on Colab T4 (`5.66 GB` `.tpk`, `+17.7%` faster on first-read cold persistent disk).
- Clean-venv wheel and `sdist` install + pytest verification across Linux `x86_64`, Linux `aarch64`, macOS `arm64` (`3.10..3.13`), and `sdist` in `.github/workflows/release.yml`, and full `pytest tests/python` coverage (48 tests) in `.github/workflows/ci.yml`.

## [0.1.0] - 2026-12-10

### Added

- `.tpk` v1 block-indexed binary container format (`HEADER_SIZE = 65`, magic `TPK1`, range-request-compatible `BlockIndex` footer, global SHA-256 verification) supporting `uint16` and `uint32` token streams up to `MAX_VOCAB_SIZE = 16_777_216`.
- `CodecId::RansOrder0` (`codec = 1`, `"rans_order0"`): 4-way interleaved 32-bit rANS codec with Zipfian-preserving quantized `FreqModel` (`prob_bits` in `8..=14`), escape side-channel, and single-lookup 8-byte `DecodeSlot` table (`589.1 MB/s` 1T and `1531.5 MB/s` MT on 64 MiB real FineWeb at 4K blocks).
- `CodecId::BigramLzRans` (`codec = 2`, `"bigram_lz"`, default in Python and CLI): two-stage token-native codec combining frequency-ranked log-bucketed literals, tiered variable-K bigram tables (rANS-compressed in the header), intra-block token-aligned LZ77 (`2 to 17` tokens), pre-validated `FastV2U16Tables`, and a 64-bit `BitReader`. On a `1.15 GB` real FineWeb `o200k_base` (200k vocab, `uint32`) shard, compresses to `344.60 MB` (`9.55 bits/tok`) at 4K blocks and `341.31 MB` (`9.46 bits/tok`) at 16K blocks, cutting size by `35.1%` versus seekable `zstd_block_4k`, `24.9%` versus dictionary-trained `zstd_dict_block_4k (l=19)`, and `13.2%` versus non-seekable `zstd_whole (l=19)` (and beating non-seekable `xz` on `129.17 MB` `o200k_base`). On `67.11 MB` `gpt2` (`uint16`), compresses to `39.30 MB` (4K) and `38.94 MB` (16K).
- Parallel Rayon writer and `mmap` O(1) random-access reader (`TpkReader::open` and `TpkReader::open_bytes`) with bounded-memory parallel `verify_sha256()`, fallible `try_reserve` untrusted-input bounds checks, a `cargo-fuzz` target (`fuzz/fuzz_targets/fuzz_tpk_reader.rs`), and 2,000-case deterministic mutation tests.
- `PyO3` 0.24 bindings (`maturin`), zero-copy writable NumPy views via `PyByteArray`, PEP 562 lazy `TpkDataset` import (keeping non-PyTorch Peak RSS under `80 MB`), fork- and spawn-safe PyTorch `TpkDataset`, read-only 1-D `TpkMemmap` view with PID- and stat-safe LRU shard caching for `open_memmap`, disk-spooled `encode_hf_dataset`, bounded-RAM multi-shard `encode_hf_shards`, and streaming atomic CLI (`tokpack encode`, `decode`, `inspect`, `verify`) with incremental SHA-256 verification on decode.
- Reproducible benchmark scripts (`benchmarks/bench_layer1.py` and `benchmarks/bench_dataloader.py`) comparing token codecs, seekable UTF-8 text baselines, PyTorch `DataLoader` epochs, and nanoGPT `get_batch` patterns.
- OSS documentation, binary format specification (`docs/FORMAT.md`), CI/release GitHub Actions workflows, and runnable examples (`examples/pytorch_training_loop.py` and `examples/nanogpt_memmap_dropin.py`).
