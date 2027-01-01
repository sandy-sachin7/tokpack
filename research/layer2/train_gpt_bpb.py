#!/usr/bin/env python3
"""Causal GPT trainer with exact byte-level BPB and matched-FLOP accounting.

Dogfoods ``tokpack`` ``.tpk`` shards (``TpkShard.verify()`` + ``open_memmap``)
and compares tokenization arms on identical held-out UTF-8 validation bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tokpack
import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS: dict[str, dict[str, int]] = {
    "smoke_10m": {"d_model": 192, "n_layers": 6, "n_heads": 6, "d_ff": 768},
    "50m": {"d_model": 512, "n_layers": 8, "n_heads": 8, "d_ff": 2048},
    "124m": {"d_model": 768, "n_layers": 12, "n_heads": 12, "d_ff": 3072},
}


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 65536
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 768
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(
    max_seq_len: int, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    t = x.size(2)
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.ln2(x))
        return x


class CausalGPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight-tie embedding table and output projection.
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = _build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.ln_f(x)
        return self.lm_head(x)

    def count_params(self) -> tuple[int, int]:
        """Return (unique_total_params, non_embedding_params)."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return total, total - emb


def flops_per_token(n_params: int, n_layers: int, d_model: int, seq_len: int) -> float:
    """Analytical forward+backward FLOPs per training token.

    Uses ``6 * N_params + 12 * n_layers * d_model * seq_len`` per token.
    """
    return float(6 * n_params + 12 * n_layers * d_model * seq_len)


def compute_bpb(nll_sum_nats: float, utf8_bytes: int) -> float:
    """Exact byte-level bits per UTF-8 byte: sum(NLL_nats) / (utf8_bytes * ln(2))."""
    if utf8_bytes <= 0:
        raise ValueError(f"utf8_bytes must be > 0, got {utf8_bytes}")
    return float(nll_sum_nats / (utf8_bytes * math.log(2.0)))


def _select_amp_dtype(requested: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if requested == "none":
        return None
    if requested == "float16":
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    raise ValueError(f"unsupported --amp-dtype: {requested!r}")


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _load_tpk_stream(path: Path) -> tuple[np.ndarray, int]:
    """Verify .tpk integrity via TpkShard and read via tokpack.open_memmap."""
    shard = tokpack.TpkShard(path)
    if not shard.verify():
        raise RuntimeError(f".tpk integrity check failed: {path}")
    mm = tokpack.open_memmap(path, cache=False)
    tokens = np.asarray(mm[:], dtype=np.int64)
    return tokens, int(shard.vocab_size)


def _select_val_eval_span(
    val_token_bytes: np.ndarray | None,
    val_len: int,
    val_utf8_bytes_meta: int,
    val_bytes_limit: int,
    *,
    val_start_byte: int | None = None,
    val_end_byte: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(eval_start_tok, eval_end_tok_exclusive, exact_target_utf8_bytes)``.

    Evaluated targets are ``val_tokens[eval_start_tok:eval_end_tok_exclusive]`` (so
    ``eval_start_tok >= 1``). When ``val_start_byte`` / ``val_end_byte`` are provided
    with ``val_token_bytes``, both boundaries are checked to land on exact UTF-8 token
    boundaries so different tokenizers score the identical UTF-8 byte slice.
    """
    if val_len < 2:
        raise ValueError(f"validation shard needs at least 2 tokens, got {val_len}")
    if val_token_bytes is not None:
        if len(val_token_bytes) != val_len:
            raise ValueError(
                f"val_token_bytes length ({len(val_token_bytes)}) != val tokens ({val_len})"
            )
        prefix = np.concatenate(([0], np.cumsum(val_token_bytes.astype(np.int64))))
        if val_start_byte is not None:
            start_tok = int(np.searchsorted(prefix, val_start_byte, side="left"))
            if start_tok < 1 or start_tok >= val_len or int(prefix[start_tok]) != val_start_byte:
                raise ValueError(
                    f"val_start_byte={val_start_byte} is not an exact token boundary >= 1"
                )
        else:
            start_tok = 1

        if val_end_byte is not None:
            end_tok = int(np.searchsorted(prefix, val_end_byte, side="left"))
            if end_tok <= start_tok or end_tok > val_len or int(prefix[end_tok]) != val_end_byte:
                raise ValueError(
                    f"val_end_byte={val_end_byte} is not an exact token boundary > start"
                )
        elif val_bytes_limit > 0:
            target_end_byte = int(prefix[start_tok]) + val_bytes_limit
            end_tok = int(np.searchsorted(prefix, target_end_byte, side="left"))
            end_tok = min(val_len, max(start_tok + 1, end_tok))
        else:
            end_tok = val_len

        exact_bytes = int(prefix[end_tok] - prefix[start_tok])
        return start_tok, end_tok, exact_bytes

    if val_start_byte is not None or val_end_byte is not None:
        raise ValueError("val_start_byte/val_end_byte require val_token_bytes.npy")
    if val_bytes_limit > 0 and val_bytes_limit < val_utf8_bytes_meta:
        ratio = val_bytes_limit / float(val_utf8_bytes_meta)
        n_target = max(1, min(val_len - 1, int(round((val_len - 1) * ratio))))
        est_bytes = int(round(val_utf8_bytes_meta * (n_target / float(val_len - 1))))
        return 1, 1 + n_target, est_bytes
    return 1, val_len, int(val_utf8_bytes_meta)


@torch.no_grad()
def evaluate_val_bpb(
    model: CausalGPT,
    val_tokens: np.ndarray,
    *,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    eval_end: int,
    eval_utf8_bytes: int,
    eval_start: int = 1,
) -> tuple[float, float, int]:
    """Evaluate exact byte-level BPB over non-overlapping windows covering tokens[eval_start:eval_end].

    Includes a final partial window if ``eval_end - eval_start`` is not divisible by ``seq_len``,
    so 100% of ``eval_utf8_bytes`` is accounted for with zero boundary bias.
    """
    model.eval()
    if eval_start < 1 or eval_end <= eval_start:
        raise ValueError(f"invalid eval span [{eval_start}, {eval_end})")
    n_targets = eval_end - eval_start
    nll_sum = 0.0
    pos = 0
    window_starts = list(range(eval_start - 1, eval_end - 1, seq_len))

    i = 0
    while i < len(window_starts):
        # Full windows can be batched together; a trailing partial window runs alone.
        full_end = min(len(window_starts), i + batch_size)
        is_last_partial = window_starts[full_end - 1] + seq_len > (eval_end - 1)
        if is_last_partial and full_end - i > 1:
            full_end -= 1

        chunk_starts = window_starts[i:full_end]
        wlen = min(seq_len, (eval_end - 1) - chunk_starts[0])
        xs = np.empty((len(chunk_starts), wlen), dtype=np.int64)
        ys = np.empty((len(chunk_starts), wlen), dtype=np.int64)
        for bi, st in enumerate(chunk_starts):
            xs[bi] = val_tokens[st : st + wlen]
            ys[bi] = val_tokens[st + 1 : st + 1 + wlen]

        x_t = torch.from_numpy(xs).to(device, non_blocking=True)
        y_t = torch.from_numpy(ys).to(device, non_blocking=True)

        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x_t)
        else:
            logits = model(x_t)

        loss_sum = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            reduction="sum",
        )
        nll_sum += float(loss_sum.item())
        pos += len(chunk_starts) * wlen
        i = full_end

    assert pos == n_targets, f"evaluated {pos} target tokens, expected {n_targets}"
    bpb = compute_bpb(nll_sum, eval_utf8_bytes)
    mean_nll = nll_sum / float(n_targets)
    model.train()
    return bpb, mean_nll, eval_utf8_bytes


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = _select_amp_dtype(args.amp_dtype, device)
    use_scaler = amp_dtype == torch.float16

    arm_dir: Path = args.arm_dir
    meta_path = arm_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"missing shard metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    train_tokens, train_vocab = _load_tpk_stream(arm_dir / "train.tpk")
    val_tokens, val_vocab = _load_tpk_stream(arm_dir / "val.tpk")
    vocab_size = int(args.vocab_size or meta.get("vocab_size") or max(train_vocab, val_vocab))
    if train_tokens.max() >= vocab_size or val_tokens.max() >= vocab_size:
        raise ValueError(f"token id exceeds vocab_size={vocab_size}")

    val_tok_bytes_path = arm_dir / "val_token_bytes.npy"
    val_token_bytes = np.load(val_tok_bytes_path) if val_tok_bytes_path.exists() else None
    val_utf8_meta = int(meta["val_utf8_bytes"])
    val_start_byte = args.val_start_byte if args.val_start_byte is not None else meta.get("shared_val_start_byte")
    if args.val_end_byte is not None:
        val_end_byte = args.val_end_byte
    elif args.val_bytes_limit == 0 and "shared_val_end_byte" in meta:
        val_end_byte = int(meta["shared_val_end_byte"])
    elif args.val_bytes_limit == 1_000_000 and "shared_val_1mb_end_byte" in meta:
        val_end_byte = int(meta["shared_val_1mb_end_byte"])
    else:
        val_end_byte = None
    eval_start, eval_end, eval_utf8_bytes = _select_val_eval_span(
        val_token_bytes,
        len(val_tokens),
        val_utf8_meta,
        args.val_bytes_limit,
        val_start_byte=val_start_byte,
        val_end_byte=val_end_byte,
    )

    utf8_bpt_train = float(meta.get("utf8_bytes_per_token_train") or (int(meta["train_utf8_bytes"]) / len(train_tokens)))

    preset = PRESETS[args.preset]
    cfg = GPTConfig(
        vocab_size=vocab_size,
        d_model=preset["d_model"],
        n_layers=preset["n_layers"],
        n_heads=preset["n_heads"],
        d_ff=preset["d_ff"],
        max_seq_len=max(args.seq_len, 1024),
        dropout=args.dropout,
    )
    model = CausalGPT(cfg).to(device)
    n_total, n_non_emb = model.count_params()

    fpt = flops_per_token(n_total, cfg.n_layers, cfg.d_model, args.seq_len)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    flops_per_step = fpt * tokens_per_step

    if args.max_steps > 0:
        total_steps = args.max_steps
        flop_budget = total_steps * flops_per_step
    else:
        flop_budget = float(args.flop_budget)
        total_steps = max(1, int(math.ceil(flop_budget / flops_per_step)))

    if args.eval_every_steps > 0:
        eval_steps = set(range(args.eval_every_steps, total_steps + 1, args.eval_every_steps))
    elif args.eval_every_flops > 0:
        step_interval = max(1, int(round(args.eval_every_flops / flops_per_step)))
        eval_steps = set(range(step_interval, total_steps + 1, step_interval))
    else:
        eval_steps = set()
    eval_steps.add(total_steps)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(args.seed)
    max_start = len(train_tokens) - args.seq_len - 1
    if max_start <= 0:
        raise ValueError(f"train shard too short ({len(train_tokens)}) for seq_len={args.seq_len}")

    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    min_lr = args.lr * args.min_lr_ratio
    checkpoints: list[dict[str, Any]] = []

    print(
        f"Training {meta.get('arm', arm_dir.name)} | preset={args.preset} "
        f"| params={n_total:,} (non_emb={n_non_emb:,}) "
        f"| seq_len={args.seq_len} (~{args.seq_len * utf8_bpt_train:,.0f} UTF-8 B) "
        f"| bs={args.batch_size}x{args.grad_accum} | steps={total_steps} "
        f"| flops/tok={fpt / 1e6:.2f}M | budget={flop_budget / 1e12:.3f} TF "
        f"| val_bytes={eval_utf8_bytes:,} | device={device} amp={amp_dtype}",
        flush=True,
    )

    # Step 0 baseline eval
    t_start = time.perf_counter()
    bpb0, nll0, _ = evaluate_val_bpb(
        model,
        val_tokens,
        seq_len=args.seq_len,
        batch_size=max(1, args.eval_batch_size),
        device=device,
        amp_dtype=amp_dtype,
        eval_end=eval_end,
        eval_utf8_bytes=eval_utf8_bytes,
        eval_start=eval_start,
    )
    peak_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    checkpoints.append(
        {
            "step": 0,
            "flops": 0.0,
            "wall_secs": 0.0,
            "tokens_seen": 0,
            "utf8_bytes_seen": 0.0,
            "train_loss": None,
            "val_bpb": round(bpb0, 6),
            "val_loss_nats": round(nll0, 6),
            "val_utf8_bytes": eval_utf8_bytes,
            "peak_vram_mb": round(peak_mb, 2),
        }
    )
    print(f"  step    0 |    0.000 TF | val_bpb={bpb0:.4f} | vram={peak_mb:.1f} MB", flush=True)

    train_wall = 0.0
    tokens_seen = 0
    flops_seen = 0.0
    last_train_loss = float("nan")

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        lr = _cosine_lr(step - 1, total_steps, warmup_steps, args.lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            starts = rng.integers(0, max_start, size=args.batch_size)
            offsets = np.arange(args.seq_len + 1)
            batch_np = train_tokens[starts[:, None] + offsets[None, :]]
            x = torch.from_numpy(np.ascontiguousarray(batch_np[:, :-1])).to(device, non_blocking=True)
            y = torch.from_numpy(np.ascontiguousarray(batch_np[:, 1:])).to(device, non_blocking=True)

            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))

            scaled = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += float(loss.item()) / args.grad_accum

        if args.grad_clip > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall += time.perf_counter() - t_step
        tokens_seen += tokens_per_step
        flops_seen += flops_per_step
        last_train_loss = step_loss

        if step in eval_steps:
            val_bpb, val_nll, _ = evaluate_val_bpb(
                model,
                val_tokens,
                seq_len=args.seq_len,
                batch_size=max(1, args.eval_batch_size),
                device=device,
                amp_dtype=amp_dtype,
                eval_end=eval_end,
                eval_utf8_bytes=eval_utf8_bytes,
            )
            peak_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
            utf8_seen = tokens_seen * utf8_bpt_train
            rec = {
                "step": step,
                "flops": flops_seen,
                "wall_secs": round(train_wall, 3),
                "tokens_seen": tokens_seen,
                "utf8_bytes_seen": round(utf8_seen, 1),
                "train_loss": round(last_train_loss, 6),
                "val_bpb": round(val_bpb, 6),
                "val_loss_nats": round(val_nll, 6),
                "val_utf8_bytes": eval_utf8_bytes,
                "peak_vram_mb": round(peak_mb, 2),
            }
            checkpoints.append(rec)
            print(
                f"  step {step:4d} | {flops_seen / 1e12:7.3f} TF | "
                f"t={train_wall:6.2f}s | tok={tokens_seen:9,d} | "
                f"utf8={utf8_seen / 1e6:6.2f} MB | loss={last_train_loss:.4f} | "
                f"val_bpb={val_bpb:.4f} | vram={peak_mb:.1f} MB",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    result: dict[str, Any] = {
        "arm": meta.get("arm", arm_dir.name),
        "preset": args.preset,
        "config": asdict(cfg),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "seed": args.seed,
        "seq_len": args.seq_len,
        "approx_context_utf8_bytes": round(args.seq_len * utf8_bpt_train, 1),
        "utf8_bytes_per_token_train": utf8_bpt_train,
        "utf8_bytes_per_token_val": float(meta.get("utf8_bytes_per_token_val", utf8_bpt_train)),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "tokens_per_step": tokens_per_step,
        "total_params": n_total,
        "non_embedding_params": n_non_emb,
        "flops_per_token": fpt,
        "flop_budget": flop_budget,
        "final_flops": flops_seen,
        "total_steps": total_steps,
        "train_wall_secs": round(train_wall, 3),
        "total_wall_secs": round(total_wall, 3),
        "tokens_seen": tokens_seen,
        "utf8_bytes_seen": round(tokens_seen * utf8_bpt_train, 1),
        "val_utf8_bytes": eval_utf8_bytes,
        "final_train_loss": round(last_train_loss, 6),
        "final_val_bpb": checkpoints[-1]["val_bpb"],
        "peak_vram_mb": checkpoints[-1]["peak_vram_mb"],
        "checkpoints": checkpoints,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved results to {args.out_json}", flush=True)

    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Layer 2 causal GPT trainer with exact byte-level BPB.")
    p.add_argument("--arm-dir", type=Path, required=True, help="Directory with train.tpk, val.tpk, meta.json.")
    p.add_argument("--preset", choices=sorted(PRESETS), default="smoke_10m")
    p.add_argument("--vocab-size", type=int, default=0, help="Override vocab size (0 = read from meta.json).")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--flop-budget", type=float, default=5e14, help="Total training FLOP budget.")
    p.add_argument("--max-steps", type=int, default=0, help="If >0, overrides --flop-budget.")
    p.add_argument("--eval-every-flops", type=float, default=1e14, help="Evaluate val BPB every N FLOPs.")
    p.add_argument("--eval-every-steps", type=int, default=0, help="If >0, overrides --eval-every-flops.")
    p.add_argument(
        "--val-bytes-limit",
        type=int,
        default=1_000_000,
        help="Target held-out UTF-8 bytes to evaluate (0 = full val shard).",
    )
    p.add_argument("--val-start-byte", type=int, default=None, help="Exact shared UTF-8 start byte offset.")
    p.add_argument("--val-end-byte", type=int, default=None, help="Exact shared UTF-8 end byte offset.")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp-dtype", choices=["auto", "none", "float16", "bfloat16"], default="auto")
    p.add_argument("--out-json", type=Path, default=None)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
