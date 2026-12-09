# tokzip

Two-layer lossless compression engine and compressed-domain training benchmark suite for AI/LLM datasets.

- **Layer 1:** Block-indexed, token-native lossless compression in Rust (`PyO3`/`maturin`) with O(1) random-access seeking and a drop-in PyTorch `DataLoader`.
- **Layer 2:** Head-to-head compressed-domain LLM training benchmarks on FineWeb (Standard BPE vs. SuperBPE vs. Static 16-bit Equal-Info Windows), evaluated on exact byte-level bits-per-byte (BPB), VRAM, and throughput.

## Docs

- Design spec: `docs/superpowers/specs/2026-12-10-ai-dataset-compression-design.md`
- Implementation plans: `docs/superpowers/plans/`
- Periodic engineering notes: `NOTES.md`
