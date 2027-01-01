#!/usr/bin/env python3
"""Phase 1 matched-65k uint16 tokenizer benchmark gate for Layer 2.

Evaluates on a disjoint FineWeb train/val split:
- Reference: ``gpt2`` (50,257 BPE, Phase 0 baseline)
- Arm A (Control): ``bpe_65k`` (65,536 pre-tokenized Byte-Level BPE)
- Arm C: ``superbpe_65k`` (two-stage SuperBPE crossing whitespace in Stage 2)
- Arm B-v2 (word): ``eiw_v2_word_65k`` (word-aligned 16-bit Equal-Info Windows)
- Arm B-v2 (cross): ``eiw_v2_cross_65k`` (cross-word boundary-aligned 16-bit EIW)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tiktoken
import tokpack

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_tokenizers import BPECodec, EIWv2Codec, SuperBPECodec


def _token_stats(tokens: np.ndarray, raw_utf8_bytes: int, vocab_size: int) -> dict[str, float]:
    n = len(tokens)
    counts = np.bincount(tokens.astype(np.int64), minlength=vocab_size)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(n)
    info_bits = -np.log2(probs)
    h0 = float(np.sum(probs * info_bits))
    var = float(np.sum(probs * (info_bits - h0) ** 2))
    info_std = math.sqrt(max(0.0, var))
    return {
        "num_tokens": float(n),
        "utf8_bytes_per_token": raw_utf8_bytes / float(n),
        "h0_bits_per_token": h0,
        "h0_bits_per_utf8_byte": (h0 * n) / float(raw_utf8_bytes),
        "info_std_bits": info_std,
        "active_vocab": float(len(nz)),
        "active_vocab_pct": 100.0 * len(nz) / float(vocab_size),
        "single_byte_tok_pct": 100.0 * float(counts[:256].sum()) / float(n),
    }


def _tpk_size(tokens: np.ndarray, vocab_size: int, name: str, td: Path) -> tuple[int, float]:
    out_path = td / f"{name}.tpk"
    meta = tokpack.encode_array(tokens, out_path, vocab_size=vocab_size, block_tokens=4096)
    assert tokpack.TpkShard(out_path).verify(), f".tpk verify failed for {name}"
    comp_bytes = int(meta["compressed_bytes"])
    return comp_bytes, comp_bytes / float(len(tokens))


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer 2 Phase 1 matched-65k tokenizer gate.")
    parser.add_argument(
        "--utf8-corpus",
        type=Path,
        default=Path("/tmp/fineweb_real_utf8.txt"),
        help="Path to raw UTF-8 FineWeb text corpus.",
    )
    parser.add_argument("--train-mb", type=float, default=20.0, help="MB of train prefix.")
    parser.add_argument("--val-mb", type=float, default=10.0, help="MB of disjoint tail val split.")
    parser.add_argument("--vocab-size", type=int, default=65536, help="Matched uint16 vocab size.")
    parser.add_argument("--stage1-vocab", type=int, default=45000, help="SuperBPE Stage 1 split.")
    parser.add_argument("--min-pair-count", type=int, default=2, help="BPE/SuperBPE min pair count.")
    parser.add_argument("--min-child-count", type=int, default=4, help="EIW-v2 min child count.")
    parser.add_argument("--max-token-bytes", type=int, default=24, help="EIW-v2 max token bytes.")
    args = parser.parse_args()

    corpus_bytes = args.utf8_corpus.read_bytes()
    train_len = int(args.train_mb * 1_000_000)
    val_len = int(args.val_mb * 1_000_000)
    if train_len + val_len > len(corpus_bytes):
        raise ValueError(
            f"corpus too small ({len(corpus_bytes):,} B) for train={train_len:,} B + val={val_len:,} B"
        )

    # Trim boundaries cleanly to valid UTF-8 so every arm sees identical bytes.
    train_text = corpus_bytes[:train_len].decode("utf-8", errors="ignore")
    train_bytes = train_text.encode("utf-8")
    val_text = corpus_bytes[-val_len:].decode("utf-8", errors="ignore")
    val_bytes = val_text.encode("utf-8")
    val_sha = hashlib.sha256(val_bytes).hexdigest()

    print(
        f"Layer 2 Phase 1 Gate — train={len(train_bytes)/1e6:.2f} MB, "
        f"held-out val={len(val_bytes)/1e6:.2f} MB (SHA-256 {val_sha[:12]}), "
        f"vocab={args.vocab_size:,}, stage1={args.stage1_vocab:,}"
    )

    results: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="tokpack_l2_p1_") as td_str:
        td = Path(td_str)

        # Reference: GPT-2 (50,257)
        gpt2 = tiktoken.get_encoding("gpt2")
        t0 = time.perf_counter()
        g_tokens = np.asarray(gpt2.encode(val_text, disallowed_special=()), dtype="<u2")
        g_enc_s = time.perf_counter() - t0
        g_dec = gpt2.decode(g_tokens.tolist()).encode("utf-8")
        g_ok = hashlib.sha256(g_dec).hexdigest() == val_sha
        assert g_ok, "gpt2 failed SHA-256 roundtrip"
        g_tpk_bytes, g_tpk_bpt = _tpk_size(g_tokens, 50257, "gpt2", td)
        results.append(
            {
                "name": "Ref: `gpt2`",
                "vocab": 50257,
                "sha_ok": g_ok,
                "stats": _token_stats(g_tokens, len(val_bytes), 50257),
                "tpk_bytes": g_tpk_bytes,
                "tpk_bpt": g_tpk_bpt,
                "train_s": 0.0,
                "enc_s": g_enc_s,
                "dec_s": 0.0,
            }
        )

        # Arm A (Control): BPE 65k
        t0 = time.perf_counter()
        bpe = BPECodec.train(
            train_bytes, vocab_size=args.vocab_size, min_pair_count=args.min_pair_count
        )
        a_train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        a_tokens = bpe.encode(val_bytes)
        a_enc_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        a_dec = bpe.decode(a_tokens)
        a_dec_s = time.perf_counter() - t0
        a_ok = hashlib.sha256(a_dec).hexdigest() == val_sha
        assert a_ok, "Arm A (bpe_65k) failed SHA-256 roundtrip"
        assert int(a_tokens.max()) < 65536
        a_tpk_bytes, a_tpk_bpt = _tpk_size(a_tokens, bpe.vocab_size, "bpe_65k", td)
        results.append(
            {
                "name": "Arm A: `bpe_65k` (control)",
                "vocab": bpe.vocab_size,
                "sha_ok": a_ok,
                "stats": _token_stats(a_tokens, len(val_bytes), bpe.vocab_size),
                "tpk_bytes": a_tpk_bytes,
                "tpk_bpt": a_tpk_bpt,
                "train_s": a_train_s,
                "enc_s": a_enc_s,
                "dec_s": a_dec_s,
            }
        )
        print(f"  trained Arm A (`bpe_65k`, {bpe.vocab_size:,}) in {a_train_s:.2f}s", flush=True)

        # Arm C: SuperBPE 65k (reuses exact Stage 1 merges from Arm A)
        s1_needed = args.stage1_vocab - 256
        t0 = time.perf_counter()
        sbpe = SuperBPECodec.train(
            train_bytes,
            vocab_size=args.vocab_size,
            stage1_vocab=args.stage1_vocab,
            min_pair_count=args.min_pair_count,
            stage1_merges=bpe.merges[:s1_needed],
        )
        c_train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        c_tokens = sbpe.encode(val_bytes)
        c_enc_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        c_dec = sbpe.decode(c_tokens)
        c_dec_s = time.perf_counter() - t0
        c_ok = hashlib.sha256(c_dec).hexdigest() == val_sha
        assert c_ok, "Arm C (superbpe_65k) failed SHA-256 roundtrip"
        assert int(c_tokens.max()) < 65536
        c_tpk_bytes, c_tpk_bpt = _tpk_size(c_tokens, sbpe.vocab_size, "superbpe_65k", td)
        results.append(
            {
                "name": "Arm C: `superbpe_65k`",
                "vocab": sbpe.vocab_size,
                "sha_ok": c_ok,
                "stats": _token_stats(c_tokens, len(val_bytes), sbpe.vocab_size),
                "tpk_bytes": c_tpk_bytes,
                "tpk_bpt": c_tpk_bpt,
                "train_s": c_train_s,
                "enc_s": c_enc_s,
                "dec_s": c_dec_s,
            }
        )
        print(
            f"  trained Arm C (`superbpe_65k`, s1={sbpe.stage1_vocab:,}, {sbpe.vocab_size:,}) "
            f"Stage 2 in {c_train_s:.2f}s",
            flush=True,
        )

        # Arm B-v2 (word-aligned & cross-word boundary-aligned)
        for label, key, allow_cross in [
            ("Arm B-v2 (word): `eiw_v2_word_65k`", "eiw_v2_word_65k", False),
            ("Arm B-v2 (cross): `eiw_v2_cross_65k`", "eiw_v2_cross_65k", True),
        ]:
            t0 = time.perf_counter()
            eiw2 = EIWv2Codec.train(
                train_bytes,
                vocab_size=args.vocab_size,
                min_child_count=args.min_child_count,
                max_token_bytes=args.max_token_bytes,
                allow_cross_word=allow_cross,
            )
            b_train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            b_tokens = eiw2.encode(val_bytes)
            b_enc_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            b_dec = eiw2.decode(b_tokens)
            b_dec_s = time.perf_counter() - t0
            b_ok = hashlib.sha256(b_dec).hexdigest() == val_sha
            assert b_ok, f"{key} failed SHA-256 roundtrip"
            assert int(b_tokens.max()) < 65536
            b_tpk_bytes, b_tpk_bpt = _tpk_size(b_tokens, eiw2.vocab_size, key, td)
            results.append(
                {
                    "name": label,
                    "vocab": eiw2.vocab_size,
                    "sha_ok": b_ok,
                    "stats": _token_stats(b_tokens, len(val_bytes), eiw2.vocab_size),
                    "tpk_bytes": b_tpk_bytes,
                    "tpk_bpt": b_tpk_bpt,
                    "train_s": b_train_s,
                    "enc_s": b_enc_s,
                    "dec_s": b_dec_s,
                }
            )
            print(f"  trained {key} ({eiw2.vocab_size:,}) in {b_train_s:.2f}s", flush=True)

    arm_a_toks = results[1]["stats"]["num_tokens"]

    print(
        "\n| Arm | Vocab | SHA-256 | Val tokens | UTF-8 B/tok | Seq len vs Arm A | "
        "Attn FLOPs | Info std (b/tok) | `.tpk` MB | `.tpk` B/tok | Gate (<= -10%) |"
    )
    print(
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    )
    for r in results:
        s = r["stats"]
        rel_pct = ((s["num_tokens"] / arm_a_toks) - 1.0) * 100.0
        attn = (s["num_tokens"] / arm_a_toks) ** 2
        if r["name"].startswith("Arm A"):
            seq_str = "baseline"
            gate = "CONTROL"
        elif r["name"].startswith("Ref"):
            seq_str = f"{rel_pct:+.2f}%"
            gate = "REF"
        else:
            seq_str = f"{rel_pct:+.2f}%"
            gate = "PASS" if rel_pct <= -10.0 else "FAIL"
        print(
            f"| {r['name']} | {r['vocab']:,} | {'PASS' if r['sha_ok'] else 'FAIL'} | "
            f"{int(s['num_tokens']):,} | {s['utf8_bytes_per_token']:.3f} | {seq_str} | "
            f"{attn:.3f}x | {s['info_std_bits']:.2f} | {r['tpk_bytes']/1e6:.2f} | "
            f"{r['tpk_bpt']:.3f} | {gate} |"
        )

    print("\nTimings and utilization:")
    for r in results:
        s = r["stats"]
        print(
            f"- {r['name']}: train={r['train_s']:.2f}s, enc={r['enc_s']:.2f}s "
            f"({len(val_bytes)/1e6/max(r['enc_s'], 1e-6):.1f} MB/s), dec={r['dec_s']:.3f}s, "
            f"active_vocab={s['active_vocab_pct']:.1f}%, 1B_fallback={s['single_byte_tok_pct']:.2f}%, "
            f"H0={s['h0_bits_per_token']:.2f} b/tok ({s['h0_bits_per_utf8_byte']:.3f} b/UTF8-B)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
