"""Drop-in modded-nanogpt / llm.c shard conversion and bit-exact batch verification."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tokpack.llmc import (
    LLMC_HEADER_INTS,
    LLMC_MAGIC_GPT2,
    LLMC_VERSION_U16,
    llmc_to_tpk,
    load_llmc_tokens,
)


def main() -> None:
    rng = np.random.default_rng(0)
    # Zipf-like token stream mimicking GPT-2 fineweb10B shards
    tokens = np.clip(rng.zipf(1.25, size=200_000), 1, 50256).astype("<u2")

    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "fineweb_train_000001.bin"
        tpk_path = Path(tmp) / "fineweb_train_000001.tpk"

        header = np.zeros(LLMC_HEADER_INTS, dtype="<i4")
        header[0] = LLMC_MAGIC_GPT2
        header[1] = LLMC_VERSION_U16
        header[2] = len(tokens)
        with open(bin_path, "wb") as f:
            f.write(header.tobytes())
            f.write(tokens.tobytes())

        llmc_to_tpk(bin_path, tpk_path)
        raw_bytes = bin_path.stat().st_size
        tpk_bytes = tpk_path.stat().st_size

        raw_view = load_llmc_tokens(bin_path)
        tpk_view = load_llmc_tokens(tpk_path)

        # Simulate modded-nanogpt sequential batch windows
        seq_len = 2048
        for step in range(5):
            pos = step * seq_len
            x_raw = raw_view[pos : pos + seq_len]
            y_raw = raw_view[pos + 1 : pos + seq_len + 1]
            x_tpk = tpk_view[pos : pos + seq_len]
            y_tpk = tpk_view[pos + 1 : pos + seq_len + 1]
            assert np.array_equal(x_raw, x_tpk)
            assert np.array_equal(y_raw, y_tpk)

        print(
            f"Verified 5 sequential batches bit-exact: "
            f"{raw_bytes:,} B (.bin) -> {tpk_bytes:,} B (.tpk, {tpk_bytes / raw_bytes:.1%})"
        )


if __name__ == "__main__":
    main()
