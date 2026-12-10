# tokzip

[![CI](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml/badge.svg)](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.80](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`tokzip` is a block-indexed, lossless compression engine and PyTorch `Dataset` for pre-tokenized LLM datasets (`uint16` and `uint32` token streams).

On 33.55 million real FineWeb GPT-2 tokens (`67.11 MB` raw `uint16`), `tokzip` compresses to **`38.94 MB`** (`58.03%` of raw, `9.29 bits/tok`) at 16K-token random-access blocks and **`39.30 MB`** (`58.57%`, `9.37 bits/tok`) at 4K blocks. It beats non-seekable `zstd -19` (`40.45 MB`, `9.64 bits/tok`) while encoding 20x faster (`0.84s` versus `16.67s`), decoding at up to `2.23 GB/s` across CPU cores, supporting O(1) random block seeks (`58 us` p50 at 4K blocks), and verifying every shard with SHA-256.

The Rust core uses zero `unsafe` code in its codec logic, targets Rust MSRV 1.80, and loads PyTorch lazily so CLI and non-PyTorch readers stay under `80 MB` peak RSS.

## Benchmark on real FineWeb tokens

Measured on an AMD Ryzen 5 5600H (6 cores, 12 threads, 22 GiB RAM) over `33,554,432` real FineWeb GPT-2 `uint16` tokens (`67.11 MB` raw). All size, throughput, and memory columns use decimal megabytes (`1 MB = 10^6 B`). Every codec passed full-stream SHA-256 verification.

### 4,096-token blocks (`block_tokens = 4096`)

| Codec | Size (MB) | % Raw | bits/tok | Encode (MT) | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u16` | 67.11 | 100.00% | 16.00 | - | 15440.6 | N/A | 0.0012 | 91.3 | PASS |
| `snappy` | 63.98 | 95.33% | 15.25 | - | 1249.5 | N/A | N/A | 158.0 | PASS |
| `lz4` | 61.03 | 90.94% | 14.55 | - | 700.4 | N/A | N/A | 220.0 | PASS |
| `zstd_block_4k` | 49.64 | 73.97% | 11.84 | - | 676.2 | 2074.1 | 0.0265 | 87.1 | PASS |
| `zstd_whole_l3` | 48.63 | 72.46% | 11.59 | - | 688.0 | N/A | N/A | 141.0 | PASS |
| `tokzip` (`rans_order0`) | 48.36 | 72.06% | 11.53 | 0.17s | 589.1 | 1531.5 | 0.0269 | 87.0 | PASS |
| `zstd_whole_l19` | 40.45 | 60.28% | 9.64 | 16.67s | 536.3 | N/A | N/A | 132.9 | PASS |
| **`tokzip` (`bigram_lz`)** | **39.30** | **58.57%** | **9.37** | **0.84s** | **271.1** | **1374.6** | **0.0584** | **78.9** | **PASS** |

### 16,384-token blocks (`block_tokens = 16384`)

| Codec | Size (MB) | % Raw | bits/tok | Encode (MT) | 1T Dec (MB/s) | MT Dec (MB/s) | Seek p50 (ms) | Peak RSS (MB) | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zstd_block_16k` | 49.84 | 74.26% | 11.88 | - | 939.6 | 6362.7 | 0.0746 | 87.5 | PASS |
| `tokzip` (`rans_order0`) | 48.21 | 71.84% | 11.49 | 0.17s | 633.5 | 4098.6 | 0.1038 | 86.8 | PASS |
| `zstd_whole_l19` | 40.45 | 60.28% | 9.64 | 16.22s | 537.6 | N/A | N/A | 132.8 | PASS |
| **`tokzip` (`bigram_lz`)** | **38.94** | **58.03%** | **9.29** | **0.86s** | **281.1** | **2225.1** | **0.2279** | **78.5** | **PASS** |

Tradeoff summary:

- Choose `codec="bigram_lz"` (default) for maximum density. It shrinks shards 20.8% smaller than seekable `zstd_block_4k`, beats non-seekable `zstd -19`, encodes 20x faster than `zstd -19`, and streams at `1.37 to 2.23 GB/s` across threads.
- Choose `codec="rans_order0"` for maximum single-core decode speed (`589 to 633 MB/s` 1T, `27 us` seek p50, `0.17s` encode) while still beating seekable `zstd_block_4k` and non-seekable `zstd_whole_l3` on size.

Reproduce both tables from scratch on your own machine:

```bash
python benchmarks/bench_layer1.py --download-fineweb-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096
```

Full logs, synthetic Zipfian runs, and historical before/after measurements live in [NOTES.md](NOTES.md).

## Why general compressors underperform on token arrays

General-purpose compressors (`lz4`, `snappy`, `zstd`) operate on raw bytes. Pre-tokenized LLM shards are arrays of 16-bit or 32-bit integers (`uint16` or `uint32`). Byte-level sliding windows split each integer across unaligned high and low bytes, which weakens LZ77 match finding and forces byte-level entropy coding instead of token-level entropy coding.

`tokzip` operates natively on token IDs:

1. **`rans_order0` (`CodecId = 1`):** Quantizes the Zipfian token distribution into a 14-bit CDF table and decodes 4 interleaved 32-bit rANS lanes through a single L2-resident 8-byte `DecodeSlot` table (`128 KB`). Rare tail tokens beyond the quantized head route through an escape side-channel.
2. **`bigram_lz` (`CodecId = 2`, default):** Runs a two-stage token-native codec inside each independent block:
   - Stage 1 decodes a frequency-ranked event stream (`<= 1,160` symbols, 64 KB `prob_bits = 13` L2-hot `DecodeTable`) and LZ distance codes (`8 KB` L1-hot `DecodeTable`) using 4-way interleaved rANS.
   - Stage 2 reconstructs the block in L1 cache using a tiered variable-K bigram successor table (up to 64 successors per hot prefix token, stored rANS-compressed in the shard header), intra-block token-aligned LZ77 matches (`2 to 17` tokens), and 4-subdivision log rank-bucketed literals with a 64-bit `BitReader`.

```mermaid
flowchart LR
    H["Header (65 B)\nmagic TZP1, dtype, codec, SHA-256"] --> M["Model Section\nFreqModel (v1) or BigramLzModel (v2)"]
    M --> B["Independent Block Payloads\nBlock 0 | Block 1 | ... | Block N-1"]
    B --> I["Footer BlockIndex\n(N+1) x u64 byte offsets"]
    I --> T["footer_offset (u64)"]
```

Every block decodes independently via `mmap` using the footer offset index, so random shuffling reads only the overlapping block instead of scanning the shard. See [docs/FORMAT.md](docs/FORMAT.md) for the exact wire layout.

## Install

Requires Rust `1.80+` and Python `3.10+`.

```bash
git clone https://github.com/sandy-sachin7/tokzip.git
cd tokzip
uv venv
source .venv/bin/activate
uv pip install maturin numpy
maturin develop --release
```

Install optional extras for PyTorch training, tests, or benchmarks:

```bash
uv pip install ".[torch,dev,bench]"
```

## Quickstart

### Python API

```python
import numpy as np
import tokzip

tokens = np.random.default_rng(0).integers(0, 50257, size=100_000, dtype=np.uint16)

# Encode a NumPy array (or an existing raw .bin shard via tokzip.encode_bin)
meta = tokzip.encode_array(tokens, "shard.tzp", vocab_size=50257, block_tokens=4096)
print(meta["codec"], meta["compressed_bytes"], meta["sha256"][:12])

# O(1) random-access reads over mmap
shard = tokzip.TzpShard("shard.tzp")
assert shard.verify()
block0 = shard.read_block(0)               # np.ndarray (uint16, zero-copy writable view)
window = shard.read_range(4090, 2048)      # crosses block boundaries transparently
```

### PyTorch `DataLoader`

`TzpDataset` opens shards lazily per worker and tracks `os.getpid()` so both `fork` and `spawn` multi-worker DataLoaders stay safe.

```python
from torch.utils.data import DataLoader
from tokzip import TzpDataset

dataset = TzpDataset(["shard_000.tzp", "shard_001.tzp"], seq_len=2048)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

for batch in loader:
    # batch.shape == (16, 2048), batch.dtype == torch.int64
    ...
```

See [examples/pytorch_training_loop.py](examples/pytorch_training_loop.py) for a complete runnable script.

### CLI

```bash
# Compress a raw little-endian token shard (default codec: bigram_lz)
tokzip encode fineweb_000.bin fineweb_000.tzp --dtype uint16 --vocab-size 50257 --block-tokens 4096

# Inspect shard metadata without decoding blocks
tokzip inspect fineweb_000.tzp --json

# Verify bit-exact SHA-256 integrity across all blocks in parallel
tokzip verify fineweb_000.tzp

# Stream-decode back to raw .bin with incremental SHA-256 check and atomic replace
tokzip decode fineweb_000.tzp fineweb_000_restored.bin
```

### Rust crate

```rust
use std::path::Path;
use tokzip_core::{write_u16_file_with_codec, CodecId, TzpReader};

let path = Path::new("shard.tzp");
write_u16_file_with_codec(path, &tokens, 50_257, 4096, CodecId::BigramLzRans)?;

let reader = TzpReader::open(path)?;
reader.verify_sha256()?;

let mut window = Vec::new();
reader.read_range_u16(4090, 2048, &mut window)?;
```

## Development and testing

```bash
# Rust checks (set PYO3_PYTHON to your venv python if system python differs)
cargo fmt --check
PYO3_PYTHON=.venv/bin/python cargo test --workspace
PYO3_PYTHON=.venv/bin/python cargo clippy --workspace --all-targets -- -D warnings

# Python extension and test suite
maturin develop --release
pytest tests/python/test_tokzip.py -v
```

## Roadmap and open areas for contributors

The `.tzp` container format is designed for extensibility via `codec_id` and `dtype` without breaking existing files. High-impact areas open for contribution:

1. **Branchless or multi-stream `CodecId = 3`:** Split literals, bigram hits, and LZ sequences into separate streams to push `bigram_lz` single-core decode from `271 to 281 MB/s` past `500 MB/s`.
2. **CUDA and Triton warp-level GPU decode:** Decompress independent `.tzp` blocks directly in GPU VRAM so PCIe and storage transfer 40% fewer bytes.
3. **Async HTTP and S3 range-request reader:** Fetch the `.tzp` header, model section, footer `BlockIndex`, and arbitrary training blocks directly from cloud object storage without downloading full shards.
4. **Multimodal tensor codecs (`bf16` and `fp16`):** Add exponent/mantissa plane splitting for embeddings, vision tokens, and audio latents.
5. **Layer 2 compressed-domain training benchmarks:** Run controlled FineWeb training comparisons (Standard BPE versus SuperBPE versus Static 16-bit Equal-Info Windows) evaluated on exact byte-level bits-per-byte.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

- Binary container specification: [docs/FORMAT.md](docs/FORMAT.md)
- Engineering and benchmark log: [NOTES.md](NOTES.md)
- System design spec: [docs/superpowers/specs/2026-12-10-ai-dataset-compression-design.md](docs/superpowers/specs/2026-12-10-ai-dataset-compression-design.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
