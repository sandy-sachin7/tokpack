# Layer 2: Compressed-Domain Training Research

Isolated research directory (excluded from the `tokpack` PyPI wheel) for testing whether compressed, shorter `uint16` token representations reduce attention FLOPs and activation VRAM at matched held-out **bits per UTF-8 byte (BPB)** while dogfooding `tokpack` `.tpk` shards.

## Research question

Can a lossless `uint16` representation with shorter sequences (more UTF-8 bytes per token) reach equal or better held-out byte-level BPB than standard BPE at **matched training FLOPs** and **matched GPU wall-clock time**?

## Experimental arms (all `uint16`, all stored in `.tpk`)

- **Arm A (Control):** Standard BPE (`gpt2`, `50,257` vocab, plus matched-65k BPE in Phase 1).
- **Arm B (Static 16-bit Equal-Info Windows):** Empirical Variable-to-Fixed (Tunstall-with-fallback) trie (`65,536` `uint16` vocab) built by iteratively splitting the highest-frequency leaf so tokens equalize toward uniform information content while remaining strictly lossless and prefix-decodable in O(1).
- **Arm C (SuperBPE, Phase 1):** Byte-level BPE with whitespace-crossing merges up to `65,536` `uint16` vocab.

## Evaluation invariants

1. **Bit-exact losslessness:** Every arm must roundtrip held-out validation bytes with identical SHA-256 (`decode(encode(raw_utf8)) == raw_utf8`).
2. **Exact byte-level BPB:** Every model evaluates validation cross-entropy normalized by exact UTF-8 byte count:
   $$\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{\text{total\_utf8\_bytes} \cdot \ln 2}$$
3. **Matched compute, not matched steps:** Log held-out BPB against training FLOPs, GPU wall-clock seconds, UTF-8 bytes seen, and peak activation VRAM at matched UTF-8 context length.
4. **Zero leakage:** Train all tokenizers/trees strictly on the train split; evaluate compression and BPB strictly on a disjoint held-out validation split.

## Roadmap

- **Phase 0 (Offline CPU gate — DONE):** Implemented Arm B (`equal_info.py`), verified SHA-256 roundtrip, and ran `bench_phase0.py` on FineWeb (`20 MB` train, `10 MB` disjoint val). Result: `eiw_65k` tightened information std-dev (`1.84` vs `4.25` bits) but failed the sequence-length gate (`3.965` vs `4.417` UTF-8 B/tok, `+11.4%` longer sequences, `1.241x` attention FLOPs) because an unaligned static byte-prefix tree fragments vocab budget across phase-shifted substrings.
- **Phase 1 (Matched-65k tokenizer suite + FineWeb gate — DONE):** Implemented `phase1_tokenizers.py` (`BPECodec`, `SuperBPECodec`, `EIWv2Codec`), unit tests (`test_phase1.py`), and `bench_phase1.py` on disjoint FineWeb (`20.00 MB` train, `10.00 MB` val, SHA-256 `33c6e31ef92c`). All arms passed 100% SHA-256 roundtrip and `uint16` bounds; `.tpk` shards verified via `tokpack.TpkShard.verify()`.

| Arm | Vocab | SHA-256 | Val tokens | UTF-8 B/tok | Seq len vs Arm A | Attn FLOPs | Info std (b/tok) | `.tpk` MB | `.tpk` B/tok | Gate (`<= -10%`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Ref: `gpt2` | 50,257 | PASS | 2,244,106 | 4.456 | +2.28% | 1.046x | 4.28 | 3.00 | 1.337 | REF |
| Arm A: `bpe_65k` (control) | 65,536 | PASS | 2,194,059 | 4.558 | baseline | 1.000x | 4.34 | 2.99 | 1.363 | CONTROL |
| Arm C: `superbpe_65k` (s1=45,000) | 65,536 | PASS | 1,655,074 | 6.042 | -24.57% | 0.569x | 2.90 | 2.82 | 1.704 | PASS |
| Arm B-v2 (word): `eiw_v2_word_65k` | 65,536 | PASS | 2,334,033 | 4.284 | +6.38% | 1.132x | 4.22 | 3.05 | 1.308 | FAIL |
| Arm B-v2 (cross): `eiw_v2_cross_65k` | 65,536 | PASS | 3,361,072 | 2.975 | +53.19% | 2.347x | 3.74 | 4.02 | 1.196 | FAIL |

  - **Gate outcome:** **Arm C (`superbpe_65k`)** passed decisively (`-24.57%` shorter sequences, `0.569x` implied O(N^2) attention FLOPs, lower info std-dev `2.90` vs `4.34` b/tok, smaller `.tpk` shard `2.82 MB` vs `2.99 MB`, `90.7%` active vocab utilization vs `78.8%`). **Arm B-v2 (word)** improved over Phase 0 (`4.284` vs `3.965` B/tok) by eliminating phase-shifted roots, but still trailed `bpe_65k` (`+6.38%`) because prefix-tree tries reserve slots for intermediate prefixes. **Arm B-v2 (cross)** degraded (`2.975` B/tok, `+53.19%`) because greedy matching falls out of word-boundary phase after mid-word mismatches.
  - **Next (Phase 2):** Emit non-repeating FineWeb train/val `.tpk` shards for the surviving arms (`bpe_65k` control vs `superbpe_65k`) and run the local GTX 1650 ~10M-param GPT smoke train.
- **Phase 2 (Local GTX 1650 smoke train — DONE):** Added `prepare_phase2_shards.py`, `train_gpt_bpb.py` (causal GPT with RMSNorm, RoPE, `F.scaled_dot_product_attention(..., is_causal=True)`, weight-tied `tok_emb`/`lm_head`, `AdamW`, cosine LR, AMP fp16/bf16, exact analytical FLOPs `6*N + 12*L*D*T` per token, and exact byte-level BPB via `val_token_bytes.npy`), and `test_phase2.py`. Verified 100% SHA-256 roundtrip on both FineWeb train (`20.00 MB`, SHA-256 `f4a4232610c0`) and disjoint val (`10.00 MB`, SHA-256 `33c6e31ef92c`), dogfooding `tokpack.TpkShard.verify()` and `tokpack.open_memmap()`. Ran `smoke_10m` (`15,239,616` unique weight-tied params / `2,656,704` non-embedding, `d_model=192, n_layers=6, n_heads=6`) on **NVIDIA GeForce GTX 1650 (4 GB VRAM)** with `amp=torch.float16`, `bs=4x4`, `lr=1e-3`, `val_bytes_limit=1,000,001`, matched `120 TF` budget:

| Arm | `seq_len` (~UTF-8 B) | FLOPs (TF) | Steps | Wall (s) | Tokens seen | UTF-8 MB seen | Final `train_loss` | Final `val_bpb` | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm A: `bpe_65k` | 512 (~2,371 B) | 120.249 | 149 | 388.80 | 1,220,608 | 5.65 | 6.9280 | 2.3459 | 2,003.6 |
| Arm C: `superbpe_65k` | 384 (~2,409 B) | 120.070 | 202 | 392.42 | 1,241,088 | 7.79 | 9.7132 | 2.3459 | 1,572.3 |

  - **Key observations:** Both arms landed at the exact same held-out byte-level BPB (`2.3459`) at `120 TF` despite `superbpe_65k`'s higher per-token loss (`9.7132` vs `6.9280`), confirming exact byte-level BPB is required for cross-tokenizer comparison. At matched UTF-8 context length, `superbpe_65k` (`seq_len=384`) reduced peak VRAM by **`-21.5%`** (`1,572.3` vs `2,003.6 MB`) and processed **`+37.9%` more UTF-8 bytes** (`7.79` vs `5.65 MB`) in nearly identical wall-clock time (`392.42s` vs `388.80s`). Note: `bs=8` OOM'd on the 4 GB GTX 1650 due to the `8×512×65536` fp32 cross-entropy logits buffer; `bs=4x4` fits comfortably at half the card's VRAM.
  - **Checkpoints (val BPB at ~24 TF intervals):** `bpe_65k` `3.5783 → 2.5794 → 2.4480 → 2.3909 → 2.3602 → 2.3459`; `superbpe_65k` `2.7158 → 2.3967 → 2.3756 → 2.3638 → 2.3531 → 2.3463 → 2.3459`.
- **Phase 3 (Colab L4/A100 controlled 50M–124M run — READY):** Prepared `colab_phase3_train.ipynb` (validated JSON) to clone `sandy-sachin7/tokpack`, stream a larger non-repeating FineWeb split (`200 MB` train / `20 MB` val), build SHA-256-verified `.tpk` shards, run `train_gpt_bpb.py --preset 50m` (or `124m`) at matched FLOPs, and plot BPB vs FLOPs, wall-clock seconds, UTF-8 bytes seen, and peak VRAM.
