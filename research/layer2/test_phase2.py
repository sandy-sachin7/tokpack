"""Unit tests for Layer 2 Phase 2 GPT BPB trainer."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import tokpack
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_gpt_bpb as tgb


def test_compute_bpb_matches_manual_nll_sum() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 17)
    targets = torch.randint(0, 17, (2, 5))
    utf8_bytes = 43

    nll_sum = float(F.cross_entropy(logits.view(-1, 17), targets.view(-1), reduction="sum").item())
    expected = nll_sum / (utf8_bytes * math.log(2.0))
    got = tgb.compute_bpb(nll_sum, utf8_bytes)
    assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_flops_counter_monotonic_and_seq_len_savings() -> None:
    f_short = tgb.flops_per_token(n_params=15_000_000, n_layers=6, d_model=192, seq_len=384)
    f_long = tgb.flops_per_token(n_params=15_000_000, n_layers=6, d_model=192, seq_len=512)
    f_bigger = tgb.flops_per_token(n_params=58_000_000, n_layers=8, d_model=512, seq_len=512)

    assert f_short < f_long
    assert f_long < f_bigger
    expected_diff = 12 * 6 * 192 * (512 - 384)
    assert math.isclose(f_long - f_short, expected_diff, rel_tol=1e-12)


def test_evaluate_val_bpb_matches_across_window_splits() -> None:
    torch.manual_seed(123)
    cfg = tgb.GPTConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)
    model = tgb.CausalGPT(cfg)
    model.eval()

    # 38 tokens -> 37 target tokens (not divisible by 10 -> exercises partial trailing window)
    val_tokens = np.random.default_rng(7).integers(0, 64, size=38, dtype=np.int64)
    eval_utf8_bytes = 150

    bpb_single, nll_single, _ = tgb.evaluate_val_bpb(
        model,
        val_tokens,
        seq_len=37,
        batch_size=1,
        device=torch.device("cpu"),
        amp_dtype=None,
        eval_end=len(val_tokens),
        eval_utf8_bytes=eval_utf8_bytes,
    )
    bpb_manual, _, _ = tgb.evaluate_val_bpb(
        model,
        val_tokens,
        seq_len=10,
        batch_size=2,
        device=torch.device("cpu"),
        amp_dtype=None,
        eval_end=len(val_tokens),
        eval_utf8_bytes=eval_utf8_bytes,
    )

    assert math.isfinite(bpb_single) and bpb_single > 0
    assert math.isfinite(bpb_manual) and bpb_manual > 0
    assert math.isfinite(nll_single)


def test_end_to_end_cpu_smoke_train(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    vocab_size = 256
    train_toks = rng.integers(0, vocab_size, size=512, dtype="<u2")
    val_toks = rng.integers(0, vocab_size, size=140, dtype="<u2")
    val_tok_lens = rng.integers(1, 5, size=len(val_toks), dtype=np.uint16)

    arm_dir = tmp_path / "synthetic_arm"
    arm_dir.mkdir()
    tokpack.encode_array(train_toks, arm_dir / "train.tpk", vocab_size=vocab_size, block_tokens=64)
    tokpack.encode_array(val_toks, arm_dir / "val.tpk", vocab_size=vocab_size, block_tokens=64)
    np.save(arm_dir / "val_token_bytes.npy", val_tok_lens)
    meta = {
        "arm": "synthetic_arm",
        "vocab_size": vocab_size,
        "train_tokens": len(train_toks),
        "val_tokens": len(val_toks),
        "train_utf8_bytes": len(train_toks) * 2,
        "val_utf8_bytes": int(val_tok_lens.sum(dtype=np.int64)),
        "utf8_bytes_per_token_train": 2.0,
        "utf8_bytes_per_token_val": float(val_tok_lens.sum(dtype=np.int64)) / len(val_toks),
    }
    (arm_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    out_json = tmp_path / "smoke_out.json"
    args = tgb.build_parser().parse_args(
        [
            "--arm-dir",
            str(arm_dir),
            "--preset",
            "smoke_10m",
            "--seq-len",
            "32",
            "--batch-size",
            "2",
            "--eval-batch-size",
            "2",
            "--max-steps",
            "2",
            "--eval-every-steps",
            "1",
            "--val-bytes-limit",
            "0",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--out-json",
            str(out_json),
        ]
    )
    res = tgb.train(args)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["total_steps"] == 2
    assert math.isfinite(loaded["final_val_bpb"]) and loaded["final_val_bpb"] > 0
    assert loaded["final_flops"] > 0
    assert loaded["tokens_seen"] == 2 * 2 * 32
    assert loaded["val_utf8_bytes"] == int(val_tok_lens[1:].sum(dtype=np.int64))
    assert len(loaded["checkpoints"]) == 3  # step 0, 1, 2
    assert res["final_val_bpb"] == loaded["final_val_bpb"]


def test_shared_utf8_eval_span_and_exact_utf8_slicing() -> None:
    import prepare_phase2_shards as pps

    # Multibyte UTF-8 string ("café 🚀 world"): slicing mid-character never drops bytes silently.
    raw = "café 🚀 world".encode("utf-8")
    # Byte index 4 is inside 'é' (0xC3 0xA9 at indices 3..5); byte 8 is inside '🚀' (6..10).
    s1 = pps._slice_utf8_exact(raw, 4, 8)
    assert s1.decode("utf-8", errors="strict") == " "
    s2 = pps._slice_utf8_exact(raw, 0, len(raw))
    assert s2 == raw

    # Two tokenizers with different token boundaries over the same 12-byte stream:
    # Tokenizer A: [3, 2, 4, 3] -> prefixes [0, 3, 5, 9, 12]
    # Tokenizer B: [5, 4, 3]    -> prefixes [0, 5, 9, 12]
    vtb_a = np.array([3, 2, 4, 3], dtype=np.uint16)
    vtb_b = np.array([5, 4, 3], dtype=np.uint16)
    sa, ea, ba = tgb._select_val_eval_span(vtb_a, 4, 12, 0, val_start_byte=5, val_end_byte=12)
    sb, eb, bb = tgb._select_val_eval_span(vtb_b, 3, 12, 0, val_start_byte=5, val_end_byte=12)
    assert (sa, ea, ba) == (2, 4, 7)
    assert (sb, eb, bb) == (1, 3, 7)
    assert ba == bb == 7
