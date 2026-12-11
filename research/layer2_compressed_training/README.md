# Layer 2: Compressed-Domain LLM Training

Reproducible Google Colab Pro benchmark comparing three token representations at matched training FLOPs on non-repeating FineWeb `.tpk` shards.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sandy-sachin7/tokpack/blob/main/research/layer2_compressed_training/colab_layer2_bpb_vs_flops.ipynb)

## Experimental arms

All three arms train from scratch on identical FineWeb (`kjj0/fineweb10B-gpt2`) UTF-8 bytes stored in `tokpack` `.tpk` shards and read through `tokpack.open_memmap` and `tokpack.TpkShard`:

- **Arm A (Baseline BPE):** Standard `gpt2` BPE tokens (`vocab=50,257`, `seq_len=1024`) on a causal pre-norm RoPE + SwiGLU transformer (`51.4M` parameters at default `50m` scale; `123.6M` at `124m` scale).
- **Arm B (Lossless Bigram Super-Tokens):** Mines the top `16,384` adjacent token bigrams strictly on the training split (`vocab=66,641`, zero validation leakage) and stores compressed shards in `.tpk`. At `seq_len=1024`, each window covers ~20-25% more UTF-8 bytes.
- **Arm C (2-Token Patch Transformer):** Packs pairs `(t_{2i}, t_{2i+1})` into one main-transformer patch (`seq_len` halved `1024 -> 512`), cutting main attention $O(N^2)$ by 4x and pairing it with a 2-step causal local decoder head (`54.0M` parameters at `50m` scale) so every token still receives an exact conditional probability.

## Evaluation invariants

1. **Exact byte-level BPB:** Cross-entropy across vocabularies is normalized by the identical held-out validation UTF-8 byte count:
   $$\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{\text{total\_val\_utf8\_bytes} \cdot \ln 2}$$
2. **Bit-exact losslessness:** Validation streams are verified with SHA-256 against the raw `gpt2` UTF-8 bytes and `.tpk` shard digests before training.
3. **Matched FLOPs:** Every arm accounts for dense matmuls (`6 * N_non_emb * tokens_or_patches`, including `lm_head` and Arm C's local decoder head) plus quadratic attention (`12 * L * H * Q * T^2`), stopping at the same `TARGET_FLOPS` budget (`2e16` by default).

## Running the notebook

1. Open [colab_layer2_bpb_vs_flops.ipynb](https://colab.research.google.com/github/sandy-sachin7/tokpack/blob/main/research/layer2_compressed_training/colab_layer2_bpb_vs_flops.ipynb) in Colab Pro.
2. Select an **L4** (`50m` default) or **A100** (`50m` or set `MODEL_SCALE = "124m"` in Cell 5).
3. Run all cells to log BPB against FLOPs, peak CUDA VRAM, wall-clock seconds, UTF-8 bytes/sec, and export `/content/layer2_results.json`.
