# Contributing to tokpack

We welcome bug reports, benchmarks on new datasets or hardware, format decoders in other languages, and pull requests for the open roadmap items.

## Development setup

Prerequisites: Rust `1.80+`, Python `3.10+`, and `uv` (or `pip`).

```bash
git clone https://github.com/sandy-sachin7/tokpack.git
cd tokpack
uv venv
source .venv/bin/activate
uv pip install maturin pytest numpy zstandard lz4 cramjam tiktoken requests
uv pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
maturin develop --release
```

## Verification checks

Every pull request must pass all five commands with zero warnings:

```bash
cargo fmt --check
PYO3_PYTHON=.venv/bin/python cargo test --workspace
PYO3_PYTHON=.venv/bin/python cargo clippy --workspace --all-targets -- -D warnings
maturin develop --release
pytest tests/python/test_tokpack.py -v
```

If your system Python matches `.venv/bin/python`, you can omit `PYO3_PYTHON`.

## Engineering standards

- **Zero silent corruption.** Every codec change must prove bit-exact round-trips across `uint16` and `uint32` token streams, partial final blocks, empty shards, and corrupted payload rejection without panicking.
- **Zero `unsafe` in codec logic.** Keep `crates/core/src/{format,model,rans,bigram_model,bigram_lz,writer}.rs` 100% safe Rust. Only `memmap2::Mmap::map` in `reader.rs` uses `unsafe` with an explicit safety comment.
- **Rust MSRV 1.80.** Do not introduce standard library APIs stabilized after Rust 1.80 (such as `slice::as_chunks` or `u64::is_multiple_of`).
- **Honest benchmarks.** Any pull request that claims a compression ratio, throughput, or memory improvement must include before and after output from `benchmarks/bench_layer1.py` on real FineWeb tokens (`--download-fineweb-mb 64` or larger) along with hardware details.
- **Wire compatibility.** Never break existing `CodecId = 1` (`rans_order0`) or `CodecId = 2` (`bigram_lz`) files. Introduce new algorithms under a new `CodecId` and document the exact layout in [docs/FORMAT.md](docs/FORMAT.md).

## High-impact areas to pick up

1. **Async remote streaming:** Implement an HTTP and S3 range-request reader using the `.tpk` footer `BlockIndex` so training jobs stream individual compressed blocks without downloading full shards.
2. **Property-based fuzzing:** Add `cargo-fuzz` targets for `TpkReader::open`, `FreqModel::read_from`, `BigramLzModel::read_from`, and block decoders.
3. **Additional real-world benchmarks:** Benchmark new 128k to 256k tokenizers (Llama-3, Qwen, Gemma) and code/multilingual corpora at 1 GB+ shard scale.
4. **Compressed-domain training research (Layer 2):** Controlled FineWeb training experiments comparing Standard BPE, SuperBPE, and Static 16-bit Equal-Info Windows on exact byte-level bits-per-byte.

## Pull request workflow

1. Open an issue first for large format or API changes so we align on the interface before writing code.
2. Keep commits focused and write tests for every new branch or failure mode.
3. Fill out the pull request template with your verification commands and benchmark numbers if performance changed.
4. All contributions are licensed under the [Apache License, Version 2.0](LICENSE).
