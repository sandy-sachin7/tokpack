"""Drop-in nanoGPT-style ``get_batch`` example comparing ``np.memmap`` and ``tokzip.open_memmap``."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

import tokzip


def get_batch(
    data: np.memmap | tokzip.TzpMemmap,
    batch_size: int,
    block_size: int,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=rng)
    x = torch.stack(
        [torch.from_numpy((data[int(i) : int(i) + block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[int(i) + 1 : int(i) + 1 + block_size]).astype(np.int64))
            for i in ix
        ]
    )
    return x, y


def main() -> None:
    vocab_size = 50_257
    num_tokens = 65_536
    batch_size = 8
    block_size = 256

    np_rng = np.random.default_rng(7)
    tokens = np.clip(np_rng.zipf(1.2, size=num_tokens) - 1, 0, vocab_size - 1).astype("<u2")

    with tempfile.TemporaryDirectory(prefix="tokzip_nanogpt_") as tmp:
        bin_path = Path(tmp) / "train.bin"
        tzp_path = Path(tmp) / "train.tzp"
        tokens.tofile(bin_path)
        meta = tokzip.encode_bin(bin_path, tzp_path, "uint16", vocab_size=vocab_size)

        raw_mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        tzp_mm = tokzip.open_memmap(tzp_path)

        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        x_raw, y_raw = get_batch(raw_mm, batch_size, block_size, g1)
        x_tzp, y_tzp = get_batch(tzp_mm, batch_size, block_size, g2)

        assert torch.equal(x_raw, x_tzp), "input batch mismatch"
        assert torch.equal(y_raw, y_tzp), "target batch mismatch"
        print(
            f"Bit-exact nanoGPT batch match: raw={bin_path.stat().st_size:,} B, "
            f"tzp={meta['compressed_bytes']:,} B, batch={tuple(x_tzp.shape)}"
        )


if __name__ == "__main__":
    main()
