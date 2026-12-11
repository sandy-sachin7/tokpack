"""Tests for llm.c / modded-nanogpt .bin <-> .tpk converter and drop-in loader."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from tokpack.llmc import (
    LLMC_HEADER_BYTES,
    LLMC_HEADER_INTS,
    LLMC_MAGIC_GPT2,
    LLMC_MAGIC_LLAMA3,
    LLMC_VERSION_LLAMA3_U32,
    LLMC_VERSION_U16,
    LLMC_VERSION_U32,
    llmc_to_tpk,
    load_llmc_tokens,
    read_llmc_header,
    tpk_to_llmc,
)


def _write_llmc_bin(path: Path, tokens: np.ndarray, magic: int, version: int) -> None:
    header = np.zeros(LLMC_HEADER_INTS, dtype=np.dtype("<i4"))
    header[0] = magic
    header[1] = version
    header[2] = len(tokens)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.ascontiguousarray(tokens).tobytes())


def test_llmc_gpt2_u16_roundtrip_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, 50257, size=10_000, dtype=np.dtype("<u2"))
    src_bin = tmp_path / "fineweb_train_000001.bin"
    tpk = tmp_path / "fineweb_train_000001.tpk"
    dst_bin = tmp_path / "restored.bin"
    _write_llmc_bin(src_bin, tokens, LLMC_MAGIC_GPT2, LLMC_VERSION_U16)

    hdr = read_llmc_header(src_bin)
    assert hdr.magic == LLMC_MAGIC_GPT2
    assert hdr.version == LLMC_VERSION_U16
    assert hdr.num_tokens == 10_000
    assert hdr.dtype == "uint16"

    enc = llmc_to_tpk(src_bin, tpk)
    assert enc["total_tokens"] == 10_000
    assert enc["llmc_magic"] == LLMC_MAGIC_GPT2
    assert enc["llmc_version"] == LLMC_VERSION_U16

    dec = tpk_to_llmc(tpk, dst_bin)
    assert dec["total_tokens"] == 10_000
    assert dec["dtype"] == "uint16"
    assert dst_bin.read_bytes() == src_bin.read_bytes()


def test_llmc_u32_and_llama3_roundtrip_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    tokens = rng.integers(0, 128256, size=9_000, dtype=np.dtype("<u4"))

    for magic, version, name in (
        (LLMC_MAGIC_GPT2, LLMC_VERSION_U32, "u32_v2"),
        (LLMC_MAGIC_LLAMA3, LLMC_VERSION_LLAMA3_U32, "llama3_v7"),
    ):
        src_bin = tmp_path / f"{name}.bin"
        tpk = tmp_path / f"{name}.tpk"
        dst_bin = tmp_path / f"{name}_restored.bin"
        _write_llmc_bin(src_bin, tokens, magic, version)

        llmc_to_tpk(src_bin, tpk)
        tpk_to_llmc(tpk, dst_bin, magic=magic, version=version)
        assert dst_bin.read_bytes() == src_bin.read_bytes()


def test_load_llmc_tokens_dropin_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, 50257, size=12_345, dtype=np.dtype("<u2"))
    src_bin = tmp_path / "shard.bin"
    tpk = tmp_path / "shard.tpk"
    _write_llmc_bin(src_bin, tokens, LLMC_MAGIC_GPT2, LLMC_VERSION_U16)
    llmc_to_tpk(src_bin, tpk)

    raw_view = load_llmc_tokens(src_bin)
    tpk_view = load_llmc_tokens(tpk)
    assert len(raw_view) == len(tpk_view) == 12_345
    assert raw_view.dtype == tpk_view.dtype
    for start, length in ((0, 1024), (4090, 2048), (11_000, 1345)):
        np.testing.assert_array_equal(
            raw_view[start : start + length],
            tpk_view[start : start + length],
        )


def test_llmc_rejects_corrupt_headers(tmp_path: Path) -> None:
    short = tmp_path / "short.bin"
    short.write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError, match="truncated"):
        read_llmc_header(short)

    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(struct.pack("<3i", 12345, 1, 0) + b"\x00" * (LLMC_HEADER_BYTES - 12))
    with pytest.raises(ValueError, match="unsupported llm.c"):
        read_llmc_header(bad_magic)

    bad_size = tmp_path / "bad_size.bin"
    bad_size.write_bytes(struct.pack("<3i", LLMC_MAGIC_GPT2, 1, 10) + b"\x00" * (LLMC_HEADER_BYTES - 12))
    with pytest.raises(ValueError, match="byte size"):
        read_llmc_header(bad_size)
