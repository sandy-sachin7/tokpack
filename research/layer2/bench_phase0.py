#!/usr/bin/env python3
"""Phase 0 offline gate for Layer 2: compare Standard BPE vs Static 16-bit Equal-Info Windows."""

from __future__ import annotations

import argparse
import hashlib
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import tiktoken
import tokpack

from equal_info import EqualInfoCodec


def _token_stats(tokens: np.ndarray, raw_utf8_bytes: int, vocab_size: int) -> dict[str, float]:
    n = len(tokens)
    counts = np.bincount(tokens.astype(np.int64), minlength=vocab_size)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(n)
    info_bits = -np.log2(probs)
    h0 = float(np.sum(probs * info_bits))
    # Weighted std-dev of per-token surprisal (-log2 p(t)): lower = more equal-info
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer 2 Phase 0 offline tokenization gate.")
    parser.add_argument(
        "--utf8-corpus",
        type=Path,
        default=Path("/tmp/fineweb_real_utf8.txt"),
        help="Path to raw UTF-8 text corpus (split cleanly into disjoint train/val).",
    )
    parser.add_argument("--train-mb", type=float, default=20.0, help="MB of train prefix for EIW training.")
    parser.add_argument("--val-mb", type=float, default=10.0, help="MB of disjoint tail val split.")
    parser.add_argument("--eiw-vocab", type=int, default=65536, help="Equal-Info vocab size (<= 65536).")
    parser.add_argument("--min-child-count", type=int, default=4, help="Min count to split a leaf.")
    parser.add_argument("--max-token-bytes", type=int, default=16, help="Max UTF-8 bytes per EIW token.")
    args = parser.parse_args()

    corpus_bytes = args.utf8_corpus.read_bytes()
    train_len = int(args.train_mb * 1_000_000)
    val_len = int(args.val_mb * 1_000_000)
    if train_len + val_len > len(corpus_bytes):
        raise ValueError(
            f"corpus too small ({len(corpus_bytes):,} B) for train={train_len:,} B + val={val_len:,} B"
        )

    train_bytes = corpus_bytes[:train_len]
    # Take val from the disjoint tail of the corpus
    val_bytes = corpus_bytes[-val_len:]
    # Trim leading/trailing partial UTF-8 multibyte chars cleanly so both BPE and byte codecs see identical bytes
    val_text = val_bytes.decode("utf-8", errors="ignore")
    val_bytes = val_text.encode("utf-8")
    val_sha = hashlib.sha256(val_bytes).hexdigest()

    print(
        f"Layer 2 Phase 0 Gate — train={len(train_bytes)/1e6:.2f} MB, "
        f"held-out val={len(val_bytes)/1e6:.2f} MB (SHA-256 {val_sha[:12]})"
    )

    # Arm A: Standard BPE (gpt2, uint16)
    gpt2 = tiktoken.get_encoding("gpt2")
    t0 = time.perf_counter()
    a_tokens = np.asarray(gpt2.encode(val_text, disallowed_special=()), dtype="<u2")
    a_enc_s = time.perf_counter() - t0
    a_decoded = gpt2.decode(a_tokens.tolist()).encode("utf-8")
    a_sha_ok = hashlib.sha256(a_decoded).hexdigest() == val_sha
    assert a_sha_ok, "Arm A (gpt2) failed SHA-256 roundtrip"

    # Arm B: Static 16-bit Equal-Info Windows (trained strictly on disjoint train split)
    t0 = time.perf_counter()
    eiw = EqualInfoCodec.train(
        train_bytes,
        vocab_size=args.eiw_vocab,
        min_child_count=args.min_child_count,
        max_token_bytes=args.max_token_bytes,
    )
    b_train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_tokens = eiw.encode(val_bytes)
    b_enc_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_decoded = eiw.decode(b_tokens)
    b_dec_s = time.perf_counter() - t0
    b_sha_ok = hashlib.sha256(b_decoded).hexdigest() == val_sha
    assert b_sha_ok, "Arm B (equal_info) failed SHA-256 roundtrip"

    # Dogfood Layer 1: store both val arms as .tpk shards
    with tempfile.TemporaryDirectory(prefix="tokpack_l2_p0_") as td:
        p_a = Path(td) / "val_arm_a_gpt2.tpk"
        p_b = Path(td) / "val_arm_b_eiw.tpk"
        meta_a = tokpack.encode_array(a_tokens, p_a, vocab_size=50257, block_tokens=4096)
        meta_b = tokpack.encode_array(b_tokens, p_b, vocab_size=eiw.vocab_size, block_tokens=4096)
        assert tokpack.TpkShard(p_a).verify()
        assert tokpack.TpkShard(p_b).verify()

    sa = _token_stats(a_tokens, len(val_bytes), 50257)
    sb = _token_stats(b_tokens, len(val_bytes), eiw.vocab_size)
    seq_delta_pct = (1.0 - sb["num_tokens"] / sa["num_tokens"]) * 100.0
    attn_flop_ratio = (sb["num_tokens"] / sa["num_tokens"]) ** 2

    print("\n| Arm | Vocab | Val tokens | UTF8 B/tok | Seq len vs Arm A | H0 (b/tok) | Info std (bits) | H0 (b/UTF8-B) | `.tpk` size (MB) | SHA-256 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    print(
        f"| Arm A: `gpt2` BPE | 50,257 | {int(sa['num_tokens']):,} | "
        f"{sa['utf8_bytes_per_token']:.3f} | baseline | {sa['h0_bits_per_token']:.2f} | "
        f"{sa['info_std_bits']:.2f} | {sa['h0_bits_per_utf8_byte']:.3f} | "
        f"{meta_a['compressed_bytes']/1e6:.2f} | PASS |"
    )
    print(
        f"| Arm B: `eiw_65k` | {eiw.vocab_size:,} | {int(sb['num_tokens']):,} | "
        f"{sb['utf8_bytes_per_token']:.3f} | {-seq_delta_pct:+.1f}% | {sb['h0_bits_per_token']:.2f} | "
        f"{sb['info_std_bits']:.2f} | {sb['h0_bits_per_utf8_byte']:.3f} | "
        f"{meta_b['compressed_bytes']/1e6:.2f} | PASS |"
    )
    print(
        f"\nTimings: EIW train={b_train_s:.2f}s ({len(train_bytes)/1e6/b_train_s:.1f} MB/s), "
        f"Arm A enc={a_enc_s:.2f}s, Arm B enc={b_enc_s:.2f}s ({len(val_bytes)/1e6/b_enc_s:.1f} MB/s), "
        f"Arm B dec={b_dec_s:.3f}s ({len(val_bytes)/1e6/b_dec_s:.1f} MB/s)."
    )
    print(
        f"Vocab utilization (val): Arm A={sa['active_vocab_pct']:.1f}%, "
        f"Arm B={sb['active_vocab_pct']:.1f}% (1-byte fallback tokens={sb['single_byte_tok_pct']:.2f}%)."
    )
    print(f"Implied O(N^2) attention FLOPs ratio at matched UTF-8 context: {attn_flop_ratio:.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
