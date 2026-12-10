"""Minimal end-to-end example: encode token shards with tokpack and train in PyTorch."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import tokpack
from tokpack import TpkDataset


def main() -> None:
    vocab_size = 4096
    seq_len = 64
    num_tokens = 32_768

    rng = np.random.default_rng(42)
    # Zipfian token stream mimicking pre-tokenized text
    ranks = rng.zipf(1.2, size=num_tokens)
    tokens = np.clip(ranks - 1, 0, vocab_size - 1).astype(np.uint16)

    with tempfile.TemporaryDirectory(prefix="tokpack_example_") as tmp:
        shard_path = Path(tmp) / "train_000.tpk"
        meta = tokpack.encode_array(
            tokens,
            str(shard_path),
            vocab_size=vocab_size,
            block_tokens=4096,
            codec="bigram_lz",
        )
        raw_bytes = tokens.nbytes
        pct = 100.0 * meta["compressed_bytes"] / raw_bytes
        print(
            f"Encoded {meta['total_tokens']:,} tokens ({meta['codec']}): "
            f"{raw_bytes:,} B -> {meta['compressed_bytes']:,} B ({pct:.1f}% of raw)"
        )

        dataset = TpkDataset([str(shard_path)], seq_len=seq_len + 1)
        loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

        model = nn.Sequential(
            nn.Embedding(vocab_size, 64),
            nn.Linear(64, vocab_size),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        for step, batch in enumerate(loader):
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step < 3:
                print(f"step {step}: batch={tuple(inputs.shape)} loss={loss.item():.4f}")
            else:
                break


if __name__ == "__main__":
    main()
