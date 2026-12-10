# tokzip

[![CI](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml/badge.svg)](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.80](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Pre-tokenized LLM datasets stored as `uint32` or `uint16` arrays waste disk capacity and cloud egress bandwidth under byte-level compressors like `zstd`. On a `1.15 GB` real FineWeb shard tokenized with `o200k_base` (200k vocab, `uint32`), `tokzip` shrinks compressed storage by **35.1%** compared to seekable `zstd` (`344.60 MB` versus `530.83 MB` at 4,096-token blocks) and **24.9%** compared to dictionary-trained `zstd -19` (`458.70 MB`), with O(1) random block access and bit-exact SHA-256 verification.

`tokzip` is written in safe Rust (zero `unsafe` in codec logic, MSRV 1.80) with `PyO3` Python bindings, a fork- and spawn-safe PyTorch `TzpDataset`, and a streaming CLI.

## Why storage and egress matter (not dataloader GB/s)

A GPU training run consumes tens of thousands of tokens per second per GPU, which is under `1 MB/s` of `uint32` tokens per GPU. Any modern CPU decoder (`tokzip` decodes `uint32` at `482 to 509 MB/s` on a single core) is orders of magnitude faster than training needs.

The real cost at pre-training scale is storing, replicating, and pulling multi-terabyte tokenized corpora across object storage, regions, and local NVMe caches while keeping random-access shuffling intact. `tokzip` cuts those stored and transferred bytes directly with zero accuracy loss.

## Benchmarks on real FineWeb tokens

Measured on an AMD Ryzen 5 5600H (6 cores, 12 threads, 22 GiB RAM). All sizes use decimal megabytes (`1 MB = 10^6 B`). Every codec passed full-stream SHA-256 verification against the uncompressed `.bin` file.

### Modern 200k-vocab `uint32` (`o200k_base`, `1.15 GB` raw, `288,522,240` tokens, `1.34 GB` UTF-8)

Modern frontier tokenizers (GPT-4o `o200k_base`, Llama-3 128k, Qwen 152k, Gemma 256k) exceed 65,536 tokens and require `uint32` storage.

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode (12t) | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 1154.09 | 100.00% | 32.00 | 6.88 | - | - | Yes |
| `zstd_block_4k (l=3)` | 530.83 | 46.00% | 14.72 | 3.17 | 0.92s | 580.2 | Yes |
| `byte_shuffle + zstd_block_4k (l=3)` | 528.89 | 45.83% | 14.66 | 3.16 | 0.90s | 393.5 | Yes |
| `zstd_block_4k (l=19)` | 508.74 | 44.08% | 14.11 | 3.03 | 30.74s | 594.2 | Yes |
| `zstd_whole (l=3)` | 498.21 | 43.17% | 13.81 | 2.97 | 2.19s | 803.6 | No |
| `brotli_block_4k (l=6)` | 489.39 | 42.40% | 13.57 | 2.92 | 18.61s | 161.4 | Yes |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 458.70 | 39.75% | 12.72 | 2.74 | 43.04s | 516.0 | Yes |
| `order0_shannon_bound` (ideal) | 407.67 | 35.32% | 11.30 | 2.43 | - | - | - |
| `zstd_whole (l=19)` | 397.04 | 34.40% | 11.01 | 2.37 | 123.58s | 521.4 | No |
| **`tokzip` (`bigram_lz`, 4K blocks)** | **344.60** | **29.86%** | **9.55** | **2.06** | **11.04s** | **481.7** | **Yes** |
| **`tokzip` (`bigram_lz`, 16K blocks)** | **341.31** | **29.57%** | **9.46** | **2.04** | **11.48s** | **509.2** | **Yes** |

On a `129.17 MB` (`32.29M` tokens) `o200k_base` slice that also includes `xz_whole (preset=6)` (LZMA2), `tokzip` (`bigram_lz`) reached **`39.34 MB`** (4K) and **`38.98 MB`** (16K) in `0.94s`, beating non-seekable `xz_whole` (`40.02 MB`, `71.11s` encode, `103.4 MB/s` decode).

### Legacy 50k-vocab `uint16` (`gpt2`, `67.11 MB` raw, `33,554,432` tokens)

| Codec | Size (MB) | % Raw `u16` | bits/tok | Encode | 1T Dec (MB/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `byte_shuffle + zstd_block_4k (l=3)` | 53.99 | 80.45% | 12.87 | 0.34s | 298.1 | Yes |
| `byte_shuffle + zstd_block_4k (l=19)` | 52.91 | 78.84% | 12.61 | 4.97s | 269.2 | Yes |
| `zstd_block_4k (l=3)` | 49.64 | 73.97% | 11.84 | 0.39s | 688.9 | Yes |
| `brotli_block_4k (l=6)` | 49.57 | 73.86% | 11.82 | 2.28s | 112.9 | Yes |
| `zstd_block_4k (l=19)` | 48.84 | 72.78% | 11.65 | 5.53s | 656.1 | Yes |
| `tokzip` (`rans_order0`, 4K) | 48.36 | 72.06% | 11.53 | 0.17s | 589.1 | Yes |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 46.47 | 69.24% | 11.08 | 6.86s | 616.2 | Yes |
| `order0_shannon_bound` (ideal) | 46.35 | 69.07% | 11.05 | - | - | - |
| `brotli_whole (l=9)` | 43.90 | 65.41% | 10.47 | 21.21s | 131.8 | No |
| `zstd_whole (l=19)` | 40.45 | 60.28% | 9.64 | 16.67s | 536.3 | No |
| **`tokzip` (`bigram_lz`, 4K blocks)** | **39.30** | **58.57%** | **9.37** | **0.84s** | **271.1** | **Yes** |
| **`tokzip` (`bigram_lz`, 16K blocks)** | **38.94** | **58.03%** | **9.29** | **0.86s** | **281.1** | **Yes** |
| `xz_whole (preset=6)` | 38.25 | 57.00% | 9.12 | 33.38s | 57.9 | No |

Reproduce the full hostile baseline suite on your own machine:

```bash
python benchmarks/bench_layer1.py --download-fineweb-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --include-hostile
```

Full logs, RSS numbers, and seek-latency measurements live in [NOTES.md](NOTES.md).

## Why byte-plane splitting plus `zstd` fails on tokens

Byte-plane transposing (Blosc or Bitshuffle style) works on smooth numeric arrays where adjacent integers share high bytes. BPE token IDs are arbitrary discrete indices. Splitting a `uint16` or `uint32` token across separate byte planes breaks the joint token identity and breaks cross-token phrase matches.

On real FineWeb tokens, byte-plane splitting plus `zstd_block_4k` made `uint16` 8.8% worse (`53.99 MB` versus `49.64 MB`) and barely changed `uint32` (`528.89 MB` versus `530.83 MB`).

`tokzip` (`bigram_lz`, `CodecId = 2`) compresses token IDs directly inside each independent block:

1. **Frequency-ranked log-bucketed literals:** Maps the active vocabulary by descending unigram frequency. The top 1,024 tokens code directly; rare tokens code as `(sub_bucket, extra_bits)` in `10 to 23` bits rather than 32-bit `u32` escapes.
2. **Tiered variable-K bigram table:** Stores up to 64 common successors for hot prefix tokens (`<= 590 KB` raw, rANS-compressed in the shard model section, amortizing to `< 0.01 bits/tok` on 1 GB shards).
3. **Token-aligned intra-block LZ77:** Matches repeated `2 to 17`-token phrases inside each 4K or 16K block.
4. **4-way interleaved rANS:** Encodes the event stream (`<= 1,160` symbols, 64 KB `DecodeTable`) and LZ distance codes (`8 KB` `DecodeTable`) into independent blocks indexed by a footer `BlockIndex`.

```mermaid
flowchart LR
    H["Header (65 B)\nmagic TZP1, dtype, codec, SHA-256"] --> M["Model Section\nFreqModel (v1) or BigramLzModel (v2)"]
    M --> B["Independent Block Payloads\nBlock 0 | Block 1 | ... | Block N-1"]
    B --> I["Footer BlockIndex\n(N+1) x u64 byte offsets"]
    I --> T["footer_offset (u64)"]
```

See [docs/FORMAT.md](docs/FORMAT.md) for the exact binary specification.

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

tokens = np.random.default_rng(0).integers(0, 200_019, size=100_000, dtype=np.uint32)

# Encode a NumPy array (or a raw .bin shard via tokzip.encode_bin)
meta = tokzip.encode_array(tokens, "shard.tzp", vocab_size=200_019, block_tokens=4096)
print(meta["codec"], meta["compressed_bytes"], meta["sha256"][:12])

# O(1) random-access reads over mmap
shard = tokzip.TzpShard("shard.tzp")
assert shard.verify()
block0 = shard.read_block(0)               # zero-copy writable np.ndarray
window = shard.read_range(4090, 2048)      # crosses block boundaries transparently
```

### PyTorch `DataLoader`

`TzpDataset` loads PyTorch lazily (so non-PyTorch callers stay under `80 MB` peak RSS), opens shards per worker, and checks `os.getpid()` for both `fork` and `spawn` workers.

```python
from torch.utils.data import DataLoader
from tokzip import TzpDataset

dataset = TzpDataset(["shard_000.tzp", "shard_001.tzp"], seq_len=2048)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

for batch in loader:
    # batch.shape == (16, 2048), batch.dtype == torch.int64
    ...
```

See [examples/pytorch_training_loop.py](examples/pytorch_training_loop.py) for a runnable script.

### CLI

```bash
# Compress a raw little-endian token shard (default codec: bigram_lz)
tokzip encode fineweb_000.bin fineweb_000.tzp --dtype uint32 --vocab-size 200019 --block-tokens 4096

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
use tokzip_core::{write_u32_file_with_codec, CodecId, TzpReader};

let path = Path::new("shard.tzp");
write_u32_file_with_codec(path, &tokens, 200_019, 4096, CodecId::BigramLzRans)?;

let reader = TzpReader::open(path)?;
reader.verify_sha256()?;

let mut window = Vec::new();
reader.read_range_u32(4090, 2048, &mut window)?;
```

## Development and testing

```bash
cargo fmt --check
PYO3_PYTHON=.venv/bin/python cargo test --workspace
PYO3_PYTHON=.venv/bin/python cargo clippy --workspace --all-targets -- -D warnings
maturin develop --release
pytest tests/python/test_tokzip.py -v
```

## Roadmap

Two focused next steps:

1. **Async HTTP and S3 range-request reader:** Use the `.tzp` footer `BlockIndex` (see [docs/FORMAT.md](docs/FORMAT.md)) to stream individual blocks directly from object storage so distributed training clusters realize the 25 to 35% egress savings without downloading full shards.
2. **Compressed-domain training research (Layer 2):** Run controlled FineWeb training comparisons (Standard BPE versus SuperBPE versus Static 16-bit Equal-Info Windows) evaluated on exact byte-level bits-per-byte to test whether sequence lengths and activation VRAM can shrink without degrading model accuracy.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

- Binary container specification: [docs/FORMAT.md](docs/FORMAT.md)
- Engineering and benchmark log: [NOTES.md](NOTES.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
