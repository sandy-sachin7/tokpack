"""Runnable example of multi-source distributed pretraining with tokpack.engine.

Runs a self-contained synthetic demo when invoked with no arguments. Pass
local `.tpk` paths or remote URLs via `--source name=weight:url1,url2`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

import tokpack
from tokpack.engine import DistributedTpkLoader, TpkMixSource


def _build_synthetic_sources(root: Path) -> list[TpkMixSource]:
    rng = np.random.default_rng(7)
    specs = [
        ("web", 0.60, [37, 64, 15, 192, 48, 96, 25, 110, 53]),
        ("code", 0.25, [80, 44, 128, 72, 32, 64, 96, 40]),
        ("math", 0.15, [50, 90, 40, 130, 60, 70]),
    ]
    sources: list[TpkMixSource] = []
    for idx, (name, weight, doc_lengths) in enumerate(specs):
        total = sum(doc_lengths)
        tokens = rng.integers(
            idx * 2000,
            (idx + 1) * 2000,
            size=total,
            dtype=np.uint32,
        )
        dst = root / f"{name}.tpk"
        tokpack.encode_array(
            tokens,
            dst,
            vocab_size=32768,
            block_tokens=256,
            doc_lengths=doc_lengths,
        )
        sources.append(TpkMixSource(name=name, urls=[str(dst)], weight=weight))
    return sources


def _parse_source_arg(spec: str) -> TpkMixSource:
    # Format: name=weight:url1,url2
    name_part, rest = spec.split("=", 1)
    weight_str, urls_str = rest.split(":", 1)
    urls = [u for u in urls_str.split(",") if u]
    return TpkMixSource(name=name_part, urls=urls, weight=float(weight_str))


def _run_demo(sources: list[TpkMixSource]) -> None:
    print("=== FSL mode + exact mid-epoch resume ===")
    with DistributedTpkLoader(
        sources,
        seq_len=32,
        batch_size=2,
        rank=0,
        world_size=2,
        seed=42,
        mode="fsl",
    ) as loader:
        uninterrupted = [next(loader) for _ in range(6)]

    with DistributedTpkLoader(
        sources,
        seq_len=32,
        batch_size=2,
        rank=0,
        world_size=2,
        seed=42,
        mode="fsl",
    ) as loader:
        for _ in range(3):
            next(loader)
        ckpt = json.loads(json.dumps(loader.state_dict()))
        print(f"Checkpoint ({len(json.dumps(ckpt))} bytes): {ckpt}")

    with DistributedTpkLoader(
        sources,
        seq_len=32,
        batch_size=2,
        rank=0,
        world_size=2,
        seed=42,
        mode="fsl",
    ) as resumed:
        resumed.load_state_dict(ckpt)
        tail = [next(resumed) for _ in range(3)]

    for i, (a, b) in enumerate(zip(uninterrupted[3:], tail), start=3):
        assert torch.equal(a["input_ids"], b["input_ids"]), f"step {i} mismatch"
    print("FSL resume check passed (bit-exact across steps 3..5).")

    print("\n=== Packed mode (DOC1 boundaries + cu_seqlens) ===")
    with DistributedTpkLoader(
        sources,
        seq_len=64,
        batch_size=2,
        rank=0,
        world_size=1,
        seed=42,
        mode="packed",
        eos_token_id=2,
    ) as packed_loader:
        batch = next(packed_loader)
        print(f"input_ids shape: {tuple(batch['input_ids'].shape)}")
        print(f"doc_ids shape:   {tuple(batch['doc_ids'].shape)}")
        print(f"cu_seqlens[0]:   {batch['cu_seqlens'][0].tolist()}")
        print(f"cu_seqlens[1]:   {batch['cu_seqlens'][1].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Source spec in the form name=weight:url1,url2",
    )
    args = parser.parse_args()

    if args.source:
        sources = [_parse_source_arg(s) for s in args.source]
        _run_demo(sources)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            sources = _build_synthetic_sources(Path(tmp))
            _run_demo(sources)


if __name__ == "__main__":
    main()
