# Changelog

All notable changes to `tokpack` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-10

### Added

- `.tpk` v1 block-indexed binary container format (`HEADER_SIZE = 65`, magic `TPK1`, range-request-compatible `BlockIndex` footer, global SHA-256 verification) supporting `uint16` and `uint32` token streams up to `MAX_VOCAB_SIZE = 16_777_216`.
- `CodecId::RansOrder0` (`codec = 1`, `"rans_order0"`): 4-way interleaved 32-bit rANS codec with Zipfian-preserving quantized `FreqModel` (`prob_bits` in `8..=14`), escape side-channel, and single-lookup 8-byte `DecodeSlot` table (`589.1 MB/s` 1T and `1531.5 MB/s` MT on 64 MiB real FineWeb at 4K blocks).
- `CodecId::BigramLzRans` (`codec = 2`, `"bigram_lz"`, default in Python and CLI): two-stage token-native codec combining frequency-ranked log-bucketed literals, tiered variable-K bigram tables (rANS-compressed in the header), intra-block token-aligned LZ77 (`2 to 17` tokens), pre-validated `FastV2U16Tables`, and a 64-bit `BitReader`. On a `1.15 GB` real FineWeb `o200k_base` (200k vocab, `uint32`) shard, compresses to `344.60 MB` (`9.55 bits/tok`) at 4K blocks and `341.31 MB` (`9.46 bits/tok`) at 16K blocks, cutting size by `35.1%` versus seekable `zstd_block_4k`, `24.9%` versus dictionary-trained `zstd_dict_block_4k (l=19)`, and `13.2%` versus non-seekable `zstd_whole (l=19)` (and beating non-seekable `xz` on `129.17 MB` `o200k_base`). On `67.11 MB` `gpt2` (`uint16`), compresses to `39.30 MB` (4K) and `38.94 MB` (16K).
- Parallel Rayon writer and `mmap` O(1) random-access reader (`TpkReader`) with bounded-memory parallel `verify_sha256()`.
- `PyO3` 0.24 bindings (`maturin`), zero-copy writable NumPy views via `PyByteArray`, PEP 562 lazy `TpkDataset` import (keeping non-PyTorch Peak RSS under `80 MB`), fork- and spawn-safe PyTorch `TpkDataset`, and streaming atomic CLI (`tokpack encode`, `decode`, `inspect`, `verify`) with incremental SHA-256 verification on decode.
- 5-metric benchmark script (`benchmarks/bench_layer1.py`) comparing 8 codecs on real FineWeb or synthetic Zipfian shards.
- OSS documentation, binary format specification (`docs/FORMAT.md`), CI/release GitHub Actions workflows, and runnable PyTorch example (`examples/pytorch_training_loop.py`).
