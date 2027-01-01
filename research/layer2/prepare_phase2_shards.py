#!/usr/bin/env python3
"""Prepare verified uint16 .tpk shards for Layer 2 Phase 2/3 training.

Trains Arm A (``bpe_65k``) and Arm C (``superbpe_65k``) strictly on a disjoint
FineWeb train split, verifies 100% SHA-256 bit-exact roundtrip on both train
and validation splits, and emits ``train.tpk``, ``val.tpk``, ``val_token_bytes.npy``,
``codec.json``, and ``meta.json`` per arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import tokpack

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_tokenizers import BPECodec, SuperBPECodec


def _fetch_fineweb_utf8(dst: Path, target_bytes: int) -> None:
    """Stream raw UTF-8 text from HuggingFaceFW/fineweb (sample-10BT)."""
    from datasets import load_dataset

    print(f"Streaming ~{target_bytes / 1e6:.1f} MB from HuggingFaceFW/fineweb to {dst} ...")
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    written = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            chunk = (text + "\n\n").encode("utf-8")
            f.write(chunk)
            written += len(chunk)
            if written >= target_bytes:
                break
    print(f"Fetched {written / 1e6:.2f} MB to {dst}")


def _verify_and_write_arm(
    *,
    arm_name: str,
    codec: BPECodec | SuperBPECodec,
    train_bytes: bytes,
    val_bytes: bytes,
    train_sha: str,
    val_sha: str,
    out_dir: Path,
    block_tokens: int,
    stage1_vocab: int | None = None,
    train_s: float = 0.0,
) -> dict[str, object]:
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train_tokens = codec.encode(train_bytes)
    train_enc_s = time.perf_counter() - t0
    train_dec = codec.decode(train_tokens)
    train_roundtrip_ok = hashlib.sha256(train_dec).hexdigest() == train_sha
    assert train_roundtrip_ok, f"{arm_name} failed train SHA-256 roundtrip"
    assert int(train_tokens.max()) < 65536, f"{arm_name} train token overflow uint16"

    t0 = time.perf_counter()
    val_tokens = codec.encode(val_bytes)
    val_enc_s = time.perf_counter() - t0
    val_dec = codec.decode(val_tokens)
    val_roundtrip_ok = hashlib.sha256(val_dec).hexdigest() == val_sha
    assert val_roundtrip_ok, f"{arm_name} failed val SHA-256 roundtrip"
    assert int(val_tokens.max()) < 65536, f"{arm_name} val token overflow uint16"

    # Per-token exact UTF-8 byte lengths on val enable zero-bias BPB on any prefix.
    vocab = codec.vocab
    val_tok_lens = np.fromiter(
        (len(vocab[int(t)]) for t in val_tokens),
        dtype=np.uint16,
        count=len(val_tokens),
    )
    assert int(val_tok_lens.sum(dtype=np.int64)) == len(val_bytes), (
        f"{arm_name} val_token_bytes sum mismatch"
    )

    train_tpk = arm_dir / "train.tpk"
    val_tpk = arm_dir / "val.tpk"
    train_meta = tokpack.encode_array(
        train_tokens, train_tpk, vocab_size=codec.vocab_size, block_tokens=block_tokens
    )
    val_meta = tokpack.encode_array(
        val_tokens, val_tpk, vocab_size=codec.vocab_size, block_tokens=block_tokens
    )
    assert tokpack.TpkShard(train_tpk).verify(), f"{arm_name} train.tpk verify failed"
    assert tokpack.TpkShard(val_tpk).verify(), f"{arm_name} val.tpk verify failed"

    np.save(arm_dir / "val_token_bytes.npy", val_tok_lens)
    codec.save(arm_dir / "codec.json")

    meta: dict[str, object] = {
        "arm": arm_name,
        "vocab_size": int(codec.vocab_size),
        "stage1_vocab": int(stage1_vocab) if stage1_vocab is not None else None,
        "block_tokens": int(block_tokens),
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "train_utf8_bytes": int(len(train_bytes)),
        "val_utf8_bytes": int(len(val_bytes)),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "roundtrip_ok": bool(train_roundtrip_ok and val_roundtrip_ok),
        "train_tpk_bytes": int(train_meta["compressed_bytes"]),
        "val_tpk_bytes": int(val_meta["compressed_bytes"]),
        "utf8_bytes_per_token_train": len(train_bytes) / float(len(train_tokens)),
        "utf8_bytes_per_token_val": len(val_bytes) / float(len(val_tokens)),
        "train_s": round(train_s, 3),
        "train_enc_s": round(train_enc_s, 3),
        "val_enc_s": round(val_enc_s, 3),
    }
    (arm_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _slice_utf8_exact(buf: bytes, start: int, end: int) -> bytes:
    """Slice ``buf[start:end]`` aligned to exact UTF-8 codepoint boundaries (strict decode)."""
    n = len(buf)
    s = max(0, min(start, n))
    e = max(s, min(end, n))
    while s < e and (buf[s] & 0xC0) == 0x80:
        s += 1
    if e < n and (buf[e] & 0xC0) == 0x80:
        while e > s and (buf[e - 1] & 0xC0) == 0x80:
            e -= 1
        if e > s:
            e -= 1
    sliced = buf[s:e]
    sliced.decode("utf-8", errors="strict")
    return sliced


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Layer 2 Phase 2/3 .tpk shards.")
    parser.add_argument(
        "--utf8-corpus",
        type=Path,
        default=Path("/tmp/fineweb_real_utf8.txt"),
        help="Path to raw UTF-8 FineWeb text corpus.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/tokpack_layer2_phase2"),
        help="Output directory for per-arm .tpk shards and metadata.",
    )
    parser.add_argument("--train-mb", type=float, default=20.0, help="MB of train prefix.")
    parser.add_argument("--val-mb", type=float, default=10.0, help="MB of disjoint tail val.")
    parser.add_argument("--vocab-size", type=int, default=65536, help="Matched uint16 vocab size.")
    parser.add_argument("--stage1-vocab", type=int, default=45000, help="SuperBPE Stage 1 split.")
    parser.add_argument("--min-pair-count", type=int, default=2, help="BPE/SuperBPE min pair count.")
    parser.add_argument("--block-tokens", type=int, default=4096, help=".tpk block size in tokens.")
    parser.add_argument(
        "--fetch-if-missing",
        action="store_true",
        help="Stream from HuggingFaceFW/fineweb if --utf8-corpus does not exist or is too small.",
    )
    args = parser.parse_args()

    train_len = int(args.train_mb * 1_000_000)
    val_len = int(args.val_mb * 1_000_000)
    needed = train_len + val_len

    if not args.utf8_corpus.exists() or args.utf8_corpus.stat().st_size < needed:
        if args.fetch_if_missing or not args.utf8_corpus.exists():
            _fetch_fineweb_utf8(args.utf8_corpus, target_bytes=int(needed * 1.05))
        else:
            raise ValueError(
                f"corpus {args.utf8_corpus} is too small ({args.utf8_corpus.stat().st_size:,} B) "
                f"for train={train_len:,} B + val={val_len:,} B (pass --fetch-if-missing to stream)"
            )

    corpus_bytes = args.utf8_corpus.read_bytes()
    train_bytes = _slice_utf8_exact(corpus_bytes, 0, train_len)
    val_bytes = _slice_utf8_exact(corpus_bytes, len(corpus_bytes) - val_len, len(corpus_bytes))
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    val_sha = hashlib.sha256(val_bytes).hexdigest()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Preparing Phase 2 shards in {args.out_dir} — "
        f"train={len(train_bytes) / 1e6:.2f} MB (sha {train_sha[:12]}), "
        f"val={len(val_bytes) / 1e6:.2f} MB (sha {val_sha[:12]}), "
        f"vocab={args.vocab_size:,}, stage1={args.stage1_vocab:,}",
        flush=True,
    )

    t0 = time.perf_counter()
    bpe = BPECodec.train(
        train_bytes, vocab_size=args.vocab_size, min_pair_count=args.min_pair_count
    )
    bpe_train_s = time.perf_counter() - t0
    print(f"  trained bpe_65k ({bpe.vocab_size:,}) in {bpe_train_s:.2f}s", flush=True)

    bpe_meta = _verify_and_write_arm(
        arm_name="bpe_65k",
        codec=bpe,
        train_bytes=train_bytes,
        val_bytes=val_bytes,
        train_sha=train_sha,
        val_sha=val_sha,
        out_dir=args.out_dir,
        block_tokens=args.block_tokens,
        train_s=bpe_train_s,
    )
    print(
        f"  wrote bpe_65k: train={bpe_meta['train_tokens']:,} tok "
        f"({bpe_meta['utf8_bytes_per_token_train']:.3f} B/tok), "
        f"val={bpe_meta['val_tokens']:,} tok "
        f"({bpe_meta['utf8_bytes_per_token_val']:.3f} B/tok), "
        f"SHA-256 roundtrip=PASS",
        flush=True,
    )

    s1_needed = args.stage1_vocab - 256
    t0 = time.perf_counter()
    sbpe = SuperBPECodec.train(
        train_bytes,
        vocab_size=args.vocab_size,
        stage1_vocab=args.stage1_vocab,
        min_pair_count=args.min_pair_count,
        stage1_merges=bpe.merges[:s1_needed],
    )
    sbpe_train_s = time.perf_counter() - t0
    print(
        f"  trained superbpe_65k (s1={sbpe.stage1_vocab:,}, {sbpe.vocab_size:,}) "
        f"Stage 2 in {sbpe_train_s:.2f}s",
        flush=True,
    )

    sbpe_meta = _verify_and_write_arm(
        arm_name="superbpe_65k",
        codec=sbpe,
        train_bytes=train_bytes,
        val_bytes=val_bytes,
        train_sha=train_sha,
        val_sha=val_sha,
        out_dir=args.out_dir,
        block_tokens=args.block_tokens,
        stage1_vocab=sbpe.stage1_vocab,
        train_s=sbpe_train_s,
    )
    print(
        f"  wrote superbpe_65k: train={sbpe_meta['train_tokens']:,} tok "
        f"({sbpe_meta['utf8_bytes_per_token_train']:.3f} B/tok), "
        f"val={sbpe_meta['val_tokens']:,} tok "
        f"({sbpe_meta['utf8_bytes_per_token_val']:.3f} B/tok), "
        f"SHA-256 roundtrip=PASS",
        flush=True,
    )

    # Compute exact shared validation UTF-8 byte boundaries across both arms so BPB
    # evaluation always scores the identical [start_byte, end_byte) UTF-8 byte slice.
    bpe_vtb = np.load(args.out_dir / "bpe_65k" / "val_token_bytes.npy").astype(np.int64)
    sbpe_vtb = np.load(args.out_dir / "superbpe_65k" / "val_token_bytes.npy").astype(np.int64)
    bpe_prefix = np.concatenate(([0], np.cumsum(bpe_vtb)))
    sbpe_prefix = np.concatenate(([0], np.cumsum(sbpe_vtb)))
    common = np.intersect1d(bpe_prefix, sbpe_prefix)
    pos_common = common[common > 0]
    if len(pos_common) < 2:
        raise RuntimeError("fewer than 2 common UTF-8 token boundaries between arms")
    shared_start = int(pos_common[0])
    shared_end = int(pos_common[-1])
    one_mb_candidates = pos_common[pos_common <= shared_start + 1_000_000]
    shared_1mb_end = int(one_mb_candidates[-1]) if len(one_mb_candidates) > 0 and int(one_mb_candidates[-1]) > shared_start else shared_end

    for arm_name, arm_meta in (("bpe_65k", bpe_meta), ("superbpe_65k", sbpe_meta)):
        arm_meta["shared_val_start_byte"] = shared_start
        arm_meta["shared_val_end_byte"] = shared_end
        arm_meta["shared_val_1mb_end_byte"] = shared_1mb_end
        (args.out_dir / arm_name / "meta.json").write_text(
            json.dumps(arm_meta, indent=2) + "\n", encoding="utf-8"
        )

    summary = {"bpe_65k": bpe_meta, "superbpe_65k": sbpe_meta}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
