# Design: Two-Layer Lossless AI Dataset Compression & Compressed-Domain Training

**Date:** 2026-12-10
**Project Size:** Multi-phase project (Layer 1 systems library + Layer 2 research benchmark)
**Status:** Ready for Approval (builder-checked)

---

## 1. Intent & Why

Modern LLM training pipelines waste storage, network bandwidth, and RAM on massive pre-tokenized datasets, while training itself is bottlenecked by sequence length ($O(N^2)$ attention FLOPs and activation VRAM).

This project tackles both bottlenecks as one unified, two-layer lossless system:
1. **Layer 1 (Storage & Streaming Codec):** Compress pre-tokenized LLM datasets losslessly on disk, over the network, and in RAM, with fast O(1) random-access decoding directly into PyTorch training batches. Zero accuracy loss is guaranteed because the model receives bit-identical token IDs.
2. **Layer 2 (Compressed-Domain Training):** Compress text further into shorter, structure-preserving lossless token sequences so the model itself trains on fewer tokens—cutting activation VRAM, attention FLOPs, and generation steps—and rigorously test whether byte-level accuracy holds against standard BPE.

The project is designed to satisfy three goals simultaneously:
- A working, end-to-end technical prototype.
- A clean, installable drop-in library (`pip install`) usable in real PyTorch training pipelines.
- Rigorous, reproducible, publishable benchmarks for both layers.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Layer 1 — Lossless Token-Native Codec & Container:**
  - **Bit-exactness:** Every encoded shard and block round-trips bit-identically, verified by SHA-256 checksums.
  - **Compression ratio (hard v1 gate):** Strictly beat raw `uint16`/`uint32` `.bin`, `.bin.lz4`, `.bin.snappy`, and **block-seekable `zstd`** (at matched 4K–16K block size) on compressed size, while reporting the exact size gap against whole-shard `zstd -3` / `zstd -19` (which cannot random-seek). Only add a hybrid LZ/bigram layer if pure interleaved rANS leaves a material gap without breaking the decode speed target.
  - **Random access:** O(1) seek and decode of any fixed-size token block (e.g., 4,096–16,384 tokens) for epoch shuffling without decompressing full shards.
  - **Throughput:** Fast enough that CPU decoding never starves a GPU (target: >= 500 MB/s single-core, multi-GB/s multi-core on local 6-core Ryzen 5 5600H).
  - **Drop-in ergonomics:** Rust core library with `PyO3`/`maturin` Python bindings and a PyTorch `Dataset`/`DataLoader` interface that works locally and on Google Colab.
- **Layer 2 — Compressed-Domain Training Benchmark:**
  - Train head-to-head small language models (50M–124M parameters) on FineWeb using Google Colab Pro GPUs (L4/A100).
  - Compare standard BPE against two lossless, structure-preserving compressed representations (all emitting standard discrete `uint16` token IDs):
    - **Arm A (SuperBPE / Multi-word BPE):** Cross-boundary BPE with the same vocab size (e.g., 65,536) that merges across whitespace to raise bytes-per-token while preserving learnable subword structure.
    - **Arm B (Block-Structured Static Equal-Info Windows):** Fixed-16-bit-window entropy coding driven by a fast static n-gram/byte model, packing each 16-bit window into a discrete `uint16` token (65,536 vocab). Chosen over raw block-LZ `(offset, length)` backreferences because invalid backreferences during autoregressive generation break exact byte-level BPB accounting.
  - **Fair multi-axis evaluation:** Train all arms to a **matched training-FLOPs / token budget** on non-repeating FineWeb text (so higher-compression arms see more unique UTF-8 bytes for the same compute, avoiding multi-epoch overfitting). Log held-out **exact bits-per-byte (BPB)** checkpoints aligned along all three axes—**UTF-8 bytes seen**, **training FLOPs**, and **wall-clock time**—alongside peak GPU VRAM and UTF-8 MB/s throughput.
- **Reproducibility:** Single-command benchmark scripts that regenerate all Layer 1 and Layer 2 tables from scratch.

### Non-Goals (v1)
- Not a general-purpose compressor for arbitrary non-AI files (video, PDFs, executables).
- Not a GPU-side CUDA/Triton decompression kernel in v1. CPU multi-threaded Rust decoding comes first; the container format keeps blocks independent so a CUDA/Triton decoder can plug in later without changing the file format.
- Not a remote HTTP/S3 streaming client in v1. v1 targets local files and `mmap` with a range-request-compatible footer index; async HTTP/S3 object-store streaming is deferred to v2 so v1 stays lean and free of async runtime/auth/retry complexity.
- Not multimodal (vision/audio/embeddings) in v1. The container header reserves `dtype` and `codec_id` fields so `bf16`/`fp16` tensor codecs can be added in v2 cleanly.
- Not training >1B parameter models in v1; 50M–124M parameters on Colab Pro is the validation scale.

### Anti-Goals (Failure modes even if the code runs)
- **Silent data loss or invalid comparisons:** Any non-exact round-trip in Layer 1, or comparing Layer 2 models by token-level perplexity (invalid across different vocabularies/compressions) instead of byte-level bits-per-byte.
- **Slow decode that starves training:** Beating `zstd` by 5% in size while decoding at 10 MB/s (e.g., naive neural arithmetic coding) fails the practical goal.
- **Throwaway scripts for Layer 1:** Layer 1 must be a clean, tested Rust + Python package, not ad-hoc notebook scripts.
- **Hiding negative research results in Layer 2:** If a compressed representation degrades bits-per-byte at matched compute, we report the exact tradeoff honestly rather than cherry-picking metrics.

---

## 3. Constraints & Environment

- **Local development & Layer 1 benchmarking:**
  - CPU: AMD Ryzen 5 5600H (6 cores / 12 threads)
  - RAM: 22 GiB
  - Local GPU: NVIDIA GeForce GTX 1650 (4 GiB VRAM) — suitable for smoke-testing PyTorch pipelines, not full LM training
  - Toolchains installed: Rust (`rustc`/`cargo`), `gcc`/`g++`, Python 3, `uv`
- **Cloud training & Layer 2 benchmarking:**
  - Google Colab (Google AI Pro plan — L4 / A100 GPUs)
- **Data:**
  - Public FineWeb shards: ~1 GB slice locally for Layer 1 codec benchmarks; 1B–3B token slice on Colab for Layer 2 training runs.
  - All data and code must be easily installable/runnable in Colab (`pip install` wheel or `maturin` build).

---

## 4. Approaches Considered

### Approach 1: Rust Core Codec + PyTorch DataLoader + Structure-Preserving Super-Tokenizer *(Selected)*
- **How:** Build Layer 1 in Rust with `PyO3`/`maturin` bindings using block-indexed rANS entropy coding over `uint16`/`uint32` token streams, plus a PyTorch `DataLoader`. Build Layer 2 on Colab Pro comparing SuperBPE-style multi-word tokenization and block-structured LZ/Equal-Info coding against standard BPE on 50M–124M parameter models.
- **Why selected:** Matches the exact hardware split (fast CPU/Rust development locally; GPU training proofs on Colab Pro), guarantees a genuinely useful zero-loss tool in Layer 1, and gives Layer 2 a clean, reproducible testbed.

### Approach 2: GPU-First Codec (CUDA/Triton) + Neural Equal-Info Compression *(Rejected)*
- **How:** Build a GPU-native parallel rANS decoder (like NVIDIA `nvCOMP` `gANS`) and train a small neural compressor ($M_1$) with Equal-Info Windows to feed $M_2$.
- **Why rejected:** Hard to iterate locally on a 4 GB GTX 1650; neural encoding/decoding is orders of magnitude slower than static entropy coding; prior literature (Lester et al., DeepMind/Anthropic) shows Equal-Info AC still lags BPE perplexity at equal parameter count, making "zero accuracy loss" much harder to achieve.

### Approach 3: Pure Python Research Prototype First, Systems Rewrite Later *(Rejected)*
- **How:** Prototype both layers in Python using existing wrappers (`zstd`, `constriction`) and only write a Rust engine afterward.
- **Why rejected:** Leaves benchmark scripts instead of a fast, drop-in library and forces a full rewrite to reach GB/s decode throughput.

---

## 5. System Architecture & Decisions

### Workspace Layout (Standalone Repo)
- `crates/core/` — Pure Rust library: container format, rANS encoder/decoder, block index, SHA-256 verification, Rayon parallel block decoding.
- `crates/py/` — `PyO3` bindings built via `maturin` exposing zero-copy NumPy/Torch-compatible buffers.
- `python/` — Drop-in PyTorch `Dataset` / `IterableDataset`, prefetching reader, and CLI (`encode`, `decode`, `inspect`, `bench`).
- `benchmarks/` — Layer 1 5-metric harness comparing `raw uint16`, `lz4`, `snappy`, `zstd` (levels 3, 19, and dictionary-trained), and our codec on a 1 GB FineWeb shard.
- `research/` — Layer 2 Colab-ready training & evaluation suite: tokenizer builders (BPE, SuperBPE, block-LZ/Equal-Info), 50M–124M decoder-only Transformer trainer (`bf16`, SDPA/FlashAttention), exact byte-level BPB evaluator, and VRAM/throughput profiler.

### Layer 1: Container Format & Codec Design
- **Header:** Magic bytes, format version, `vocab_size`, `dtype` (`uint16` / `uint32`), `block_tokens` (fixed per file, e.g., 4,096–16,384), `codec_id`, `total_tokens`, global SHA-256 hash.
- **Model Table:** Compact quantized frequency/CDF table stored once per shard (or per shard group).
- **Compressed Blocks:** Fixed token count per block, independently decodable using interleaved rANS streams (for CPU instruction-level parallelism / SIMD and future GPU parallelism).
- **Footer Index:** Array of `[u64; num_blocks + 1]` byte offsets enabling O(1) random block seeks via `mmap` in v1 (and ready for HTTP/S3 range requests in v2).
- **Validation Gate (First Milestone):** Before optimizing exotic entropy models, build and run the 5-metric benchmark harness (ratio, CPU single/multi-thread GB/s, random 4K-window seek latency, peak RAM, SHA-256 exactness) on a 1 GB FineWeb shard against `raw`, `lz4`, `snappy`, block-seekable `zstd`, and whole-shard `zstd -3`/`-19`.

### Layer 2: Experimental Protocol (Colab Pro)
- **Integration with Layer 1:** Layer 2 dogfoods Layer 1's container and PyTorch `DataLoader` end-to-end (built sequentially: Layer 1 ships first, then Layer 2 runs on top of it). Because Baseline BPE, Arm A (SuperBPE), and Arm B (16-bit Static Equal-Info Windows) all emit standard `uint16` discrete token IDs, Layer 1 stores and streams all three arms natively with zero format changes.
- **Model:** Clean decoder-only Transformer (~50M–124M params, `bf16`, cosine LR schedule, FlashAttention/SDPA) trained to a matched training-FLOPs budget on non-repeating FineWeb text, with eval checkpoints logged by UTF-8 bytes seen, FLOPs, and wall-clock time.
- **Controlled Comparisons:**
  1. **Baseline:** Standard BPE (65,536 vocab, `uint16`).
  2. **Arm A (SuperBPE / Multi-word BPE):** Same 65,536 vocab (`uint16`), allowing merges across whitespace boundaries to increase bytes-per-token.
  3. **Arm B (Static Equal-Info Windows):** Fast static n-gram entropy coder reset at fixed 16-bit windows, emitting 65,536-vocab `uint16` tokens.
- **Metrics:**
  - Compression factor (bytes per token)
  - Held-out **bits-per-byte (BPB)** on identical UTF-8 validation text (plotted vs. bytes seen, FLOPs, and wall-clock time)
  - Peak GPU VRAM during training (MB)
  - Training throughput (UTF-8 MB/s and wall-clock time to target BPB)

---

## 6. Calls Made During Design (Verify or Override)

1. **Layer 1 v1 I/O scope:** Local file / `mmap` only in v1, with a footer index ready for HTTP/S3 range requests in v2.
2. **Layer 1 compression gate:** Must strictly beat block-seekable `zstd` (matched 4K–16K blocks), `lz4`, and `snappy` on size while hitting >= 500 MB/s single-core decode; whole-shard `zstd` is tracked as a reference baseline.
3. **Layer 2 Arm B algorithm:** Static 16-bit Equal-Info Windows (`uint16` tokens) rather than raw block-LZ pointers, so autoregressive generation and byte-level BPB remain exact.
4. **Layer 2 compute vs. data budget:** Train to matched training FLOPs on non-repeating FineWeb text, and log BPB checkpoints along all three axes (bytes seen, FLOPs, wall-clock).
5. **Layer 1 → Layer 2 coupling:** Build Layer 1 first and dogfood its codec + `DataLoader` in Layer 2's Colab runs.

---

## 6. What's Left to the Builder

- **Package & repo name** (working placeholder: `tokzip` or `tzip` under `/home/sachin/Code/`).
- **Exact rANS variant:** Order-0 rANS vs. byte-plane split rANS vs. order-1 top-K bigram conditioning, rANS precision bits (e.g., 12-bit vs. 14-bit), and stream interleaving factor (4-way vs. 8-way)—to be chosen empirically via the Layer 1 benchmark harness.
- **Default block size:** Exact sweet spot (4,096 vs. 8,192 vs. 16,384 tokens) determined by the ratio vs. seek-latency benchmark curve.
- **PyTorch DataLoader internals:** Prefetch queue sizing, worker sharding, and deterministic seed-based block shuffling.
- **Layer 2 training hyperparameters:** Exact batch size, learning rate, warmup, and token budget scaled to fit cleanly within a single Colab Pro session (e.g., 1–3 hours per arm on L4/A100).
