# Engineering & Research Notes

Periodic log of decisions, benchmarks, dead ends, and milestones for `tokzip`.

## 2026-12-10 — Project Kickoff & Architecture Lock

- **Problem split:** Separated lossless dataset compression into two distinct layers:
  - **Layer 1 (Storage & Streaming):** Compress pre-tokenized `uint16`/`uint32` streams on disk/RAM and decode on the fly. Strictly zero accuracy loss (SHA-256 verified).
  - **Layer 2 (Compressed-Domain Training):** Shorten training sequences directly using learnable lossless representations to cut activation VRAM and $O(N^2)$ attention FLOPs.
- **Hardware split:** Local AMD Ryzen 5 5600H (6c/12t, 22 GiB RAM, GTX 1650 4 GB) for Rust codec dev and CPU benchmarks; Google Colab Pro (L4/A100) for Layer 2 50M–124M training runs.
- **Approach selected:** Approach 1 — Rust core codec (`PyO3`/`maturin`) + PyTorch `DataLoader` first, then Layer 2 experiments dogfooding Layer 1.
- **Key v1 decisions (post builder-review):**
  - Local/`mmap` I/O in v1 with a range-request-compatible footer index for v2 HTTP/S3 streaming.
  - Hard Layer 1 gate: beat block-seekable `zstd` (4K–16K blocks), `lz4`, and `snappy` on size at >= 500 MB/s single-core decode; track whole-shard `zstd` as reference.
  - Layer 2 Arm B locked to Static 16-bit Equal-Info Windows (`uint16` tokens) so autoregressive generation and exact byte-level BPB remain valid.
  - Layer 2 trains all arms to matched training FLOPs on non-repeating FineWeb text, logging held-out BPB along bytes seen, FLOPs, and wall-clock time.
- **Next:** Finalize Layer 1 implementation plan and run the 5-metric baseline benchmark harness on a 1 GB FineWeb shard before tuning the rANS model.
