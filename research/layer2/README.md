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
- **Phase 1 (Matched-65k tokenizer suite + `.tpk` shard prep — NEXT):** Build matched `65,536`-vocab `uint16` Standard BPE (Arm A), SuperBPE cross-whitespace BPE (Arm C), and context-conditioned 16-bit Equal-Info Windows (Arm B-v2). Gate: `>= 10%` shorter held-out sequences with SHA-256 bit-exactness, then emit non-repeating FineWeb train/val `.tpk` shards.
- **Phase 2 (Local GTX 1650 smoke train):** Run a ~10M-parameter GPT smoke train across surviving arms to verify exact byte-level BPB accounting, VRAM instrumentation, and FLOP logging end-to-end before spending Colab GPU hours.
- **Phase 3 (Colab L4/A100 controlled 50M–124M run):** Train surviving arms to matched FLOPs on non-repeating FineWeb `.tpk` shards and log held-out BPB vs FLOPs, wall-clock seconds, UTF-8 bytes seen, and peak activation VRAM.
