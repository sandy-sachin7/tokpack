# tokpack

[![CI](https://github.com/sandy-sachin7/tokpack/actions/workflows/ci.yml/badge.svg)](https://github.com/sandy-sachin7/tokpack/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tokpack.svg)](https://pypi.org/project/tokpack/)
[![crates.io](https://img.shields.io/crates/v/tokpack-core.svg)](https://crates.io/crates/tokpack-core)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.80](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`tokpack` is a seekable, lossless storage and streaming engine for text BPE and multimodal discrete token shards (`.tpk`; Audio RVQ, Video VQ; unrelated to the npm package of the same name). Implemented in Rust with zero `unsafe` in codec logic, it ships with Python bindings, native async `s3://`, `gs://`, `r2://`, `http://`, `https://`, and `file://` prefetching, optional in-file `DOC1` document boundaries, and a `60 KiB` WASM browser explorer.

Live browser explorer: [sandy-sachin7.github.io/tokpack](https://sandy-sachin7.github.io/tokpack/).

## Install

Prebuilt `cp310` and `cp311-abi3` wheels cover Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64`) on Python `3.10` to `3.14+`:

```bash
pip install tokpack
pip install "tokpack[torch]"
cargo add tokpack-core
```

## Try it (zero local download)

```python
import tokpack

url = "https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample/resolve/main/fineweb_o200k_32m.tpk"
with tokpack.open_remote(url, cache_blocks=64) as shard:
    window = shard[1_000_000 : 1_016_384]  # 16K-token slice via coalesced HTTP Range
```

## Results

| Benchmark | Result |
| --- | --- |
| FineWeb `o200k_base` (`4.75B` tokens) | `19.00 GB` -> `5.66 GB` (`-70.2%` vs raw, `-35.2%` vs seekable `zstd -3`) |
| FineWeb `o200k_base` (`32.29M` tokens) | `129.18 MB` -> `39.34 MB` (`-21.1%` vs dict `zstd -19`, `-8.7%` vs `rank_remap+ULEB128+zstd_dict`) |
| AllenAI OLMo-2 DCLM `dolma2` (`32M` tokens) | `128.00 MB` -> `38.20 MB` (`-70.2%` vs raw, `-21.9%` vs dict `zstd -19`) |
| Live HF Hub HTTP Range (`16` concurrent readers) | `0 MB` disk, `-62.8%` egress, `0.65 M tok/s`, flat `215 ms` p50 |
| Native Rust async prefetcher (`40 ms` RTT, `32 MB` shard) | `0.698 M tok/s` (`1.59 ms` p50, `37.3%` steady egress vs raw), bit-exact |
| Audio RVQ `uint32` (`[100K, 8]`, `vocab=2048`, `CodecId=3`) | `11.42 b/tok` (`2.80x` vs raw, `-20.0%` vs seekable `zstd -19`, `352.3 M tok/s` decode) |
| Video VQ `uint32` (`[2K, 16, 16]`, `vocab=16384`, `CodecId=3`) | `2.74 b/tok` (`11.68x` vs raw, `-15.2%` vs seekable `zstd -19`, `496.8 M tok/s` decode) |
| NVIDIA L4 training (`121.8M` GPT, `50` steps, `bf16`) | Local `11.96s` vs raw `12.00s`, bit-exact batch SHA-256 |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full adversarial suites, block-size and UTF-8 chunk sweeps, ablations, OLMo-2 results, and reproduction commands.

## When not to use `tokpack`

- Warm-cache local NVMe with spare space: raw `np.memmap` is faster (`66.13` vs `52.13 M tok/s` in `DataLoader`).
- Tiny shards under `10M` tokens: each shard embeds a `~250 to 960 KB` model section.
- Repetitive code when exact token-offset seeking is not needed: `64 to 256 KiB` seekable UTF-8 `zstd -19` matches `tokpack` size, and whole-file `utf8_zstd` l=19 is smaller.

## Usage

### Local encode and `TpkMemmap`

```python
import numpy as np
import tokpack

tokens = np.random.default_rng(0).integers(0, 200_019, size=100_000, dtype=np.uint32)
tokpack.encode_array(tokens, "shard.tpk", vocab_size=200_019, block_tokens=4096)

data = tokpack.open_memmap("shard.tpk")  # read-only 1-D np.memmap-compatible view
window = data[4090 : 6138]               # decodes only intersecting blocks
```

`open_memmap` caches opened `TpkShard` readers by path and stat metadata (clearing across `fork()`). See [examples/nanogpt_memmap_dropin.py](examples/nanogpt_memmap_dropin.py).

### PyTorch `TpkDataset` and Hugging Face shards

```python
from torch.utils.data import DataLoader
import tokpack
from tokpack import TpkDataset

shards = tokpack.encode_hf_shards(
    tokenized_hf_dataset, "shards/", vocab_size=200_019, shard_tokens=100_000_000
)
dataset = TpkDataset([s["path"] for s in shards], seq_len=2048)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)
```

Pass `return_dict=True` to `TpkDataset` for Hugging Face `Trainer` (`input_ids` and `labels`). See [examples/pytorch_training_loop.py](examples/pytorch_training_loop.py).

### Distributed streaming (`DistributedTpkLoader`)

```python
from tokpack.engine import DistributedTpkLoader, TpkMixSource

sources = [TpkMixSource(name="web", urls=["s3://bucket/web_000.tpk"], weight=1.0)]
with DistributedTpkLoader(sources, seq_len=4096, batch_size=4, rank=0, world_size=8, mode="packed") as loader:
    batch = next(loader)  # {"input_ids", "doc_ids", "cu_seqlens"}
    ckpt = loader.state_dict()
```

### Multimodal RVQ and Video VQ (`CodecId = 3`)

```python
import tokpack

tokpack.encode_multimodal(tokens_3d, "video.tpk", vocab_size=16_384, block_frames=32)
shard = tokpack.TpkShard("video.tpk")
clip = shard.read_frames(100, 116)  # decodes only intersecting blocks
```

### Browser WASM Explorer (`web/`)

Serve `web/` over HTTP to inspect headers, models, `DOC1` boundaries, and decoded token windows locally in the browser using `web/pkg/tokpack_wasm_bg.wasm` (`60.2 KiB` gzipped):

```bash
python -m http.server -d web 8080
```

### Converters (`tokpack.megatron` and `tokpack.llmc`)

```python
from tokpack.megatron import megatron_to_tpk, tpk_to_megatron
from tokpack.llmc import llmc_to_tpk, tpk_to_llmc, load_llmc_tokens

megatron_to_tpk("fineweb_text_document", "fineweb.tpk", vocab_size=200_019)
tpk_to_megatron("fineweb.tpk", "restored_document", src_idx="fineweb_text_document.idx")

llmc_to_tpk("fineweb_train_000001.bin", "fineweb_train_000001.tpk")
tokens = load_llmc_tokens("fineweb_train_000001.tpk")
tpk_to_llmc("fineweb_train_000001.tpk", "restored.bin")
```

See [examples/modded_nanogpt_dropin.py](examples/modded_nanogpt_dropin.py).

### CLI

```bash
tokpack encode train.bin train.tpk --dtype uint32 --vocab-size 200019 --block-tokens 4096
tokpack inspect train.tpk --json
tokpack verify train.tpk
tokpack decode train.tpk restored.bin
```

### Rust (`tokpack-core`)

```rust
use std::path::Path;
use tokpack_core::{write_u32_file_with_codec, CodecId, TpkReader};

let path = Path::new("shard.tpk");
write_u32_file_with_codec(path, &tokens, 200_019, 4096, CodecId::BigramLzRans)?;

let reader = TpkReader::open(path)?;
reader.verify_sha256()?;

let mut window = Vec::new();
reader.read_range_u32(4090, 2048, &mut window)?;
```

## Format

`TPK1` v1.0 stores a 65-byte header (magic, version, dtype, codec, SHA-256), a self-contained model section, independent block payloads, and a footer `BlockIndex` with `u64` byte offsets, per-block IEEE CRC-32 checksums, and a `metadata_crc32` over `header || model`. Optional additive TLV extension records follow `metadata_crc32`; `DOC1` stores ULEB128 document lengths directly inside the `.tpk` shard without sidecar `.idx` files. Legacy `TPK1` footers without CRCs or TLV extensions remain readable indefinitely.

The default `bigram_lz` codec (`CodecId = 2`) combines frequency-ranked log-bucketed literals, a tiered variable-K bigram table, intra-block token-aligned LZ77 (`2 to 17` tokens), and 4-way interleaved rANS. Writes are crash-atomic (`temp + sync_all + rename + dir fsync`).

```mermaid
flowchart LR
    H["Header (65 B)\nTPK1, v1, dtype, codec, SHA-256"] --> M["Model Section\nFreqModel or BigramLzModel"]
    M --> B["Block Payloads\nBlock 0 | ... | Block N-1"]
    B --> I["Footer BlockIndex\noffsets + block CRC-32s + metadata CRC-32"]
    I --> T["footer_offset (u64)"]
```

See [docs/FORMAT.md](docs/FORMAT.md), [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md), and [reference/tpk_ref_decode.py](reference/tpk_ref_decode.py).

## Documentation

- Benchmarks and ablations: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- Binary container specification: [docs/FORMAT.md](docs/FORMAT.md)
- Compatibility and security policy: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)
- Engineering log: [NOTES.md](NOTES.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
