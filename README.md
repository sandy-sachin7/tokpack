# tokzip

[![CI](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml/badge.svg)](https://github.com/sandy-sachin7/tokzip/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.80](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`tokzip` is a block-indexed, lossless compression format for pre-tokenized LLM datasets stored as `uint32` or `uint16` arrays. On a `1.15 GB` real FineWeb shard tokenized with `o200k_base` (200k vocabulary, `uint32`), `tokzip` cuts stored size by **70.1%** compared to raw `uint32` (`344.60 MB` versus `1,154.09 MB`), by **35.1%** compared to seekable `zstd` (`530.83 MB` at 4,096-token blocks), and by **24.9%** compared to dictionary-trained `zstd -19` (`458.70 MB`). Every shard supports O(1) block lookup plus single-block decode and bit-exact SHA-256 verification.

`tokzip` is written in safe Rust (zero `unsafe` in codec logic, MSRV 1.80) with `PyO3` Python bindings, a fork- and spawn-safe PyTorch `TzpDataset`, and a streaming CLI.

## Why storage and egress matter

A GPU training run consumes tens of thousands of tokens per second per GPU, which is under `1 MB/s` of `uint32` tokens per GPU. Single-core `tokzip` decoding reaches `120 to 127 M tok/s` (`482 to 509 MB/s` raw `uint32`) and `136 to 141 M tok/s` (`271 to 281 MB/s` raw `uint16`), which is far above training consumption.

The real cost at pre-training scale is storing, replicating, and moving multi-terabyte tokenized corpora across object storage, regions, and local NVMe caches while keeping random-access shuffling intact. `tokzip` shrinks those stored and transferred bytes with bit-exact output.

## Benchmarks

Measured on an AMD Ryzen 5 5600H (6 cores, 12 threads, 22 GiB RAM). All sizes use decimal megabytes (`1 MB = 10^6 B`). Every codec passed full-stream SHA-256 verification against the uncompressed input. Stored file sizes include all headers, block indexes, dictionaries, and models.

### 1.15 GB FineWeb `o200k_base` (`uint32`, `288,522,240` tokens, `1.34 GB` UTF-8)

Modern frontier tokenizers (GPT-4o `o200k_base`, Llama-3 128k, Qwen 152k, Gemma 256k) exceed 65,536 tokens and store raw arrays as `uint32`.

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | Encode (12t) | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 1154.09 | 100.00% | 32.00 | 6.88 | - | - | - | Yes |
| `zstd_block_4k (l=3)` | 530.83 | 46.00% | 14.72 | 3.17 | 0.92s | 580.2 | 145.05 | Yes |
| `byte_shuffle + zstd_block_4k (l=3)` | 528.89 | 45.83% | 14.66 | 3.16 | 0.90s | 393.5 | 98.38 | Yes |
| `zstd_block_4k (l=19)` | 508.74 | 44.08% | 14.11 | 3.03 | 30.74s | 594.2 | 148.55 | Yes |
| `zstd_whole (l=3)` | 498.21 | 43.17% | 13.81 | 2.97 | 2.19s | 803.6 | 200.90 | No |
| `brotli_block_4k (l=6)` | 489.39 | 42.40% | 13.57 | 2.92 | 18.61s | 161.4 | 40.35 | Yes |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 458.70 | 39.75% | 12.72 | 2.74 | 43.04s | 516.0 | 129.00 | Yes |
| `order0_shannon_bound` (ideal) | 407.67 | 35.32% | 11.30 | 2.43 | - | - | - | - |
| `zstd_whole (l=19)` | 397.04 | 34.40% | 11.01 | 2.37 | 123.58s | 521.4 | 130.35 | No |
| **`tokzip` (`bigram_lz`, 4K blocks)** | **344.60** | **29.86%** | **9.55** | **2.06** | **11.04s** | **481.7** | **120.43** | **Yes** |
| **`tokzip` (`bigram_lz`, 16K blocks)** | **341.31** | **29.57%** | **9.46** | **2.04** | **11.48s** | **509.2** | **127.30** | **Yes** |

### Full adversarial baselines: 18-bit packing, matched dictionary, compressed UTF-8 text, seek, and RSS

Measured on a `129.18 MB` (`32,294,297` tokens, `150.30 MB` raw UTF-8) FineWeb `o200k_base` `uint32` shard at 4K blocks. `tokzip` stores a `961.8 KB` compressed model section in the shard; `zstd_dict_block_4k` uses a `604.2 KB` (`590 KiB`) trained dictionary (and a `1,024 KiB` dictionary in the block-size sweep below).

| Codec | Size (MB) | % Raw `u32` | bits/tok | bits/UTF8-B | 1T Dec (M tok/s) | Seek p50 (ms) | Peak RSS (MB) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_u32` | 129.18 | 100.00% | 32.00 | 6.876 | 4400.09 | 0.0018 | 155.2 | Yes |
| `bitpack_raw` (18-bit) | 72.66 | 56.25% | 18.00 | 3.868 | 54.85 | 0.0756 | 111.3 | Yes |
| `zstd_block_4k (l=3)` | 59.42 | 46.00% | 14.72 | 3.163 | 201.92 | 0.0436 | 98.7 | Yes |
| `utf8_zstd_l3` (raw text) | 57.95 | 44.86% | 14.36 | 3.085 | 5.21 (retok) | N/A | - | No |
| `zstd_block_4k (l=19)` | 56.95 | 44.08% | 14.11 | 3.031 | 207.70 | 0.0429 | 96.2 | Yes |
| `zstd_dict_block_4k (l=19)` (590 KiB dict) | 49.87 | 38.60% | 12.35 | 2.654 | 178.07 | 0.0501 | 90.3 | Yes |
| `utf8_zstd_l19` (raw text) | 44.63 | 34.55% | 11.06 | 2.376 | 5.21 (retok) | N/A | - | No |
| `zstd_whole (l=19)` | 44.50 | 34.45% | 11.02 | 2.368 | 140.95 | N/A | 200.2 | No |
| `utf8_xz` (raw text, preset=6) | 44.04 | 34.09% | 10.91 | 2.344 | 5.21 (retok) | N/A | - | No |
| `xz_whole` (tokens, preset=6) | 40.02 | 30.98% | 9.91 | 2.130 | 25.19 | N/A | 332.5 | No |
| **`tokzip` (`bigram_lz`, 4K blocks)** | **39.34** | **30.46%** | **9.75** | **2.094** | **119.36** | **0.0670** | **81.8** | **Yes** |

On this FineWeb shard, `tokzip` is `45.9%` smaller than 18-bit packing, `21.1%` smaller than 590 KiB-dictionary `zstd -19`, and `10.7%` smaller than non-seekable `xz`-compressed raw UTF-8 text. Single-core `tokzip` decoding (`119.36 M tok/s`) is `22.9x` faster than single-core `tiktoken` `o200k_base` retokenization (`5.21 M tok/s`), and `tokzip` uses the lowest peak RSS (`81.8 MB`) of every tested codec.

### Block-size sweep (`4K` to `256K` tokens) with a 1 MB `zstd` dictionary

Measured on the `129.18 MB` FineWeb `o200k_base` shard. `zstd_dict` receives a `1,024 KiB` dictionary (larger than `tokzip`'s `939.2 KiB` stored model).

| Block tokens | `zstd` l=3 (MB) | `zstd` l=19 (MB) | `zstd` dict 1 MB l=19 (MB) | `tokzip` `bigram_lz` (MB) | vs `zstd` l=3 | vs `zstd` dict 1 MB | `tokzip` Seek p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 59.42 | 56.95 | 49.47 | 39.34 | -33.8% | -20.5% | 0.0675 |
| 16,384 | 57.67 | 54.20 | 48.28 | 38.98 | -32.4% | -19.3% | 0.1263 |
| 65,536 | 56.59 | 51.98 | 48.01 | 39.02 | -31.1% | -18.7% | 0.4775 |
| 262,144 | 55.98 | 49.66 | 47.68 | 39.04 | -30.3% | -18.1% | 1.9104 |

`tokzip` reaches its best size at 16K blocks (`38.98 MB`). Even at 256K-token (`1.05 MB`) blocks with a 1 MB `zstd` dictionary, `tokzip` stays `30.3%` smaller than `zstd` level 3 and `18.1%` smaller than `zstd` level 19 with a dictionary.

### Multi-domain results (`o200k_base`, `uint32`, 4K blocks)

| Corpus | Raw `u32` (MB) | 18-bit pack (MB) | `zstd_4k` l=3 (MB) | `zstd_dict_4k` 590 KiB l=19 (MB) | `zstd_whole` l=19 (MB) | `utf8_zstd` l=19 (MB) | **`tokzip` 4K (MB)** | `tokzip` 1T (M tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb English (`32.29M` tok) | 129.18 | 72.66 | 59.42 | 49.87 | 44.50 | 44.63 | **39.34** | 119.36 |
| Python and C/C++ code (`12.84M` tok) | 51.36 | 28.89 | 13.35 | 10.35 | 8.39 | 7.83 | **9.22** | 183.40 |
| Multilingual Wiki (`7.24M` tok, 6 langs) | 28.97 | 16.29 | 14.90 | 11.87 | 9.79 | 9.34 | **9.45** | 102.46 |

On all three domains, `tokzip` beats every seekable baseline (including 18-bit packing and 590 KiB-dictionary `zstd -19`). On highly repetitive source code, cross-file boilerplate lets non-seekable whole-shard `zstd -19` (`8.39 MB`) and compressed UTF-8 text (`7.83 MB`) beat 4K-seekable `tokzip` (`9.22 MB`) by 9 to 15%, while `tokzip` remains seekable (`0.0457 ms` p50), encodes 55x faster (`0.22s` versus `12.28s`), and decodes 35.5x faster than single-core `o200k_base` retokenization (`183.40` versus `5.17 M tok/s`).

### Shard-size scaling (FineWeb `o200k_base`, `uint32`, 4K blocks)

Each `.tzp` shard stores its own model section (~`850 to 960 KB` compressed on 200k-vocab `uint32` shards). Model overhead is significant on tiny shards and amortizes on standard training shards (`>= 10M` tokens).

| Tokens | Raw `u32` (MB) | `tokzip` (MB) | bits/tok | Stored model (KiB) | Model share | `zstd_4k` l=3 (MB) | vs `zstd_4k` l=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 4.00 | 1.50 | 11.96 | 254.3 | 17.42% | 1.83 | -18.2% |
| 5,000,000 | 20.00 | 6.69 | 10.71 | 830.9 | 12.71% | 9.18 | -27.1% |
| 10,000,000 | 40.00 | 12.71 | 10.17 | 876.7 | 7.06% | 18.38 | -30.9% |
| 32,294,297 | 129.18 | 39.34 | 9.75 | 939.2 | 2.44% | 59.42 | -33.8% |
| 288,522,240 | 1154.09 | 344.60 | 9.55 | ~960 | ~0.28% | 530.83 | -35.1% |

### Legacy 50k-vocab `uint16` (`gpt2`, `67.11 MB` raw, `33,554,432` tokens)

| Codec | Size (MB) | % Raw `u16` | bits/tok | Encode | 1T Dec (MB/s) | 1T Dec (M tok/s) | Seekable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `byte_shuffle + zstd_block_4k (l=3)` | 53.99 | 80.45% | 12.87 | 0.34s | 298.1 | 149.05 | Yes |
| `zstd_block_4k (l=3)` | 49.64 | 73.97% | 11.84 | 0.39s | 688.9 | 344.45 | Yes |
| `brotli_block_4k (l=6)` | 49.57 | 73.86% | 11.82 | 2.28s | 112.9 | 56.45 | Yes |
| `zstd_block_4k (l=19)` | 48.84 | 72.78% | 11.65 | 5.53s | 656.1 | 328.05 | Yes |
| `tokzip` (`rans_order0`, 4K) | 48.36 | 72.06% | 11.53 | 0.17s | 589.1 | 294.55 | Yes |
| `zstd_dict_block_4k (l=19)` (112 KB dict) | 46.47 | 69.24% | 11.08 | 6.86s | 616.2 | 308.10 | Yes |
| `order0_shannon_bound` (ideal) | 46.35 | 69.07% | 11.05 | - | - | - | - |
| `zstd_whole (l=19)` | 40.45 | 60.28% | 9.64 | 16.67s | 536.3 | 268.15 | No |
| **`tokzip` (`bigram_lz`, 4K blocks)** | **39.30** | **58.57%** | **9.37** | **0.84s** | **271.1** | **135.55** | **Yes** |
| **`tokzip` (`bigram_lz`, 16K blocks)** | **38.94** | **58.03%** | **9.29** | **0.86s** | **281.1** | **140.55** | **Yes** |
| `xz_whole (preset=6)` | 38.25 | 57.00% | 9.12 | 33.38s | 57.9 | 28.95 | No |

Reproduce the full hostile suite on your own machine:

```bash
python benchmarks/bench_layer1.py --download-fineweb-mb 64 --dtype uint16 --vocab-size 50257 --block-tokens 4096 --include-hostile
```

Full logs, RSS numbers, seek-latency measurements, and multi-domain runs live in [NOTES.md](NOTES.md).

## Why byte-plane splitting plus `zstd` fails on tokens

Byte-plane transposing (Blosc or Bitshuffle style) works on smooth numeric arrays where adjacent integers share high bytes. BPE token IDs are arbitrary discrete indices. Splitting a `uint16` or `uint32` token across separate byte planes breaks the joint token identity and breaks cross-token phrase matches.

On real FineWeb tokens, byte-plane splitting plus `zstd_block_4k` made `uint16` 8.8% worse (`53.99 MB` versus `49.64 MB`) and barely changed `uint32` (`528.89 MB` versus `530.83 MB`). On Python and C/C++ code, it made `uint32` 15.9% worse (`15.47 MB` versus `13.35 MB`).

`tokzip` (`bigram_lz`, `CodecId = 2`) compresses token IDs directly inside each independent block:

1. **Frequency-ranked log-bucketed literals:** Maps the active vocabulary by descending unigram frequency. The top 1,024 tokens code directly; rare tokens code as `(sub_bucket, extra_bits)` in `10 to 23` bits rather than 32-bit `u32` escapes.
2. **Tiered variable-K bigram table:** Stores up to 64 common successors for hot prefix tokens. Together with the frequency-ranked vocabulary map, the compressed model section is `~940 to 980 KB` on 200k-vocab `uint32` shards, amortizing to `2.4%` at 32M tokens and `< 0.3%` on 1 GB shards.
3. **Token-aligned intra-block LZ77:** Matches repeated `2 to 17`-token phrases inside each block.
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

Prebuilt Linux (`x86_64`, `aarch64`) and macOS (`arm64`) wheels for Python `3.10 to 3.13` are built and published from tagged releases by [.github/workflows/release.yml](.github/workflows/release.yml).

```bash
pip install tokzip
```

Install optional PyTorch support:

```bash
pip install "tokzip[torch]"
```

To build from source on `main` (requires Rust `1.80+` and Python `3.10+`):

```bash
git clone https://github.com/sandy-sachin7/tokzip.git
cd tokzip
uv venv
source .venv/bin/activate
uv pip install maturin numpy
maturin develop --release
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

# O(1) block lookup + single-block decode over mmap
shard = tokzip.TzpShard("shard.tzp")
assert shard.verify()
block0 = shard.read_block(0)               # zero-copy writable np.ndarray
window = shard.read_range(4090, 2048)      # crosses block boundaries transparently
```

### Drop-in integrations

#### nanoGPT `np.memmap` drop-in

Replace `np.memmap("train.bin", dtype=np.uint16, mode="r")` with `tokzip.open_memmap("train.tzp")`. Slices decode only the blocks they touch and return standard NumPy arrays:

```python
import numpy as np
import torch
import tokzip

data = tokzip.open_memmap("train.tzp")  # drop-in for np.memmap(..., mode="r")
ix = torch.randint(len(data) - 1024, (16,))
x = torch.stack([torch.from_numpy((data[int(i) : int(i) + 1024]).astype(np.int64)) for i in ix])
```

See [examples/nanogpt_memmap_dropin.py](examples/nanogpt_memmap_dropin.py) for a runnable bit-exact comparison against `np.memmap`.

#### Hugging Face `datasets` and `Trainer`

Pack any pre-tokenized Hugging Face `Dataset` or `IterableDataset` into a `.tzp` shard, then pass `TzpDataset(..., return_dict=True)` directly to `Trainer` without creating an uncompressed Arrow cache on disk:

```python
import tokzip
from tokzip import TzpDataset

tokzip.encode_hf_dataset(
    tokenized_hf_dataset,
    "train_000.tzp",
    vocab_size=200_019,
    column="input_ids",
    eos_token_id=199_999,
)

train_ds = TzpDataset(["train_000.tzp"], seq_len=2048, return_dict=True)
# Each item is {"input_ids": LongTensor(2048), "labels": LongTensor(2048)}
```

### PyTorch `DataLoader`

`TzpDataset` loads PyTorch lazily (so non-PyTorch callers stay under `85 MB` peak RSS), opens shards per worker, and checks `os.getpid()` for both `fork` and `spawn` workers.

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

1. **Publish PyPI wheels (`v0.1.0`):** Cut the first tagged release via PyPI Trusted Publishing so `pip install tokzip` works without a Rust toolchain.
2. **Coalesced HTTP and S3 range reader:** Stream multi-block ranges from object storage using the footer `BlockIndex` (see [docs/FORMAT.md](docs/FORMAT.md)) once external training pipelines adopt `.tzp`.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

- Binary container specification: [docs/FORMAT.md](docs/FORMAT.md)
- Engineering and benchmark log: [NOTES.md](NOTES.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
