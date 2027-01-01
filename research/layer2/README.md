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
- **Phase 2 (Local GTX 1650 smoke train):** Run a ~10M-parameter GPT smoke train across surviving arms (`bpe_65k` vs `superbpe_65k`) to verify exact byte-level BPB accounting, VRAM instrumentation, and FLOP logging end-to-end before spending Colab GPU hours.
- **Phase 3 (Colab L4/A100 controlled 50M–124M run):** Train surviving arms to matched FLOPs on non-repeating FineWeb `.tpk` shards and log held-out BPB vs FLOPs, wall-clock seconds, UTF-8 bytes seen, and peak activation VRAM.
