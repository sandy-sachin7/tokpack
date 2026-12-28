from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

import tokpack
from tokpack.megatron import (
    DTYPE_CODE_INT32,
    DTYPE_CODE_INT64,
    DTYPE_CODE_UINT16,
    MEGATRON_IDX_MAGIC,
    MegatronIndex,
    megatron_to_tpk,
    read_megatron_index,
    tpk_to_megatron,
    write_megatron_index,
)

_IDX_HEADER_STRUCT = struct.Struct("<9sQBQQ")


def _write_raw_megatron_dataset(
    prefix: Path,
    sequences: list[np.ndarray],
    doc_boundaries: list[int],
    dtype_code: int,
    np_dtype: np.dtype,
) -> tuple[Path, Path]:
    bin_path = Path(f"{prefix}.bin")
    idx_path = Path(f"{prefix}.idx")

    seq_lengths = np.array([seq.size for seq in sequences], dtype=np.dtype("<i4"))
    seq_pointers = np.zeros(len(sequences), dtype=np.dtype("<i8"))
    if len(sequences) > 1:
        np.cumsum(
            seq_lengths[:-1].astype(np.int64) * np_dtype.itemsize,
            out=seq_pointers[1:],
        )
    doc_indices = np.array(doc_boundaries, dtype=np.dtype("<i8"))

    bin_bytes = (
        b"".join(np.ascontiguousarray(seq, dtype=np_dtype).tobytes() for seq in sequences)
        if sequences
        else b""
    )
    bin_path.write_bytes(bin_bytes)

    idx_bytes = b"".join(
        (
            _IDX_HEADER_STRUCT.pack(
                MEGATRON_IDX_MAGIC,
                1,
                dtype_code,
                len(sequences),
                len(doc_boundaries),
            ),
            seq_lengths.tobytes(),
            seq_pointers.tobytes(),
            doc_indices.tobytes(),
        )
    )
    idx_path.write_bytes(idx_bytes)
    return bin_path, idx_path


def _assert_no_temp_files(directory: Path) -> None:
    leftovers = [
        p.name for p in directory.iterdir() if ".tokpack_tmp_" in p.name or "tokpack_megatron_spool_" in p.name
    ]
    assert leftovers == []


def test_roundtrip_uint16_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    vocab_size = 50257
    seq_lens = [17, 513, 4096, 129, 2500, 1, 888]
    sequences = [
        rng.integers(0, vocab_size, size=n, dtype=np.dtype("<u2")) for n in seq_lens
    ]
    # 3 documents spanning [0,2), [2,5), [5,7)
    doc_boundaries = [0, 2, 5, 7]

    src_prefix = tmp_path / "gpt2_corpus"
    orig_bin, orig_idx = _write_raw_megatron_dataset(
        src_prefix,
        sequences,
        doc_boundaries,
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )

    parsed = read_megatron_index(orig_idx)
    assert parsed.version == 1
    assert parsed.dtype_code == DTYPE_CODE_UINT16
    assert parsed.np_dtype == np.dtype("<u2")
    assert parsed.sequence_count == len(seq_lens)
    assert parsed.document_count == len(doc_boundaries)
    assert parsed.total_tokens == sum(seq_lens)
    np.testing.assert_array_equal(parsed.sequence_lengths, seq_lens)
    np.testing.assert_array_equal(parsed.document_indices, doc_boundaries)

    tpk_path = tmp_path / "gpt2_corpus.tpk"
    meta = megatron_to_tpk(
        orig_bin,  # pass .bin path to verify prefix normalization
        tpk_path,
        vocab_size=vocab_size,
        block_tokens=1024,
        codec="bigram_lz",
    )
    assert meta["dtype"] == "uint16"
    assert meta["total_tokens"] == sum(seq_lens)
    assert meta["megatron_dtype_code"] == DTYPE_CODE_UINT16
    assert meta["sequence_count"] == len(seq_lens)
    assert meta["document_count"] == len(doc_boundaries)

    shard = tokpack.TpkShard(tpk_path)
    assert shard.verify() is True
    assert shard.dtype == "uint16"
    expected_tokens = np.concatenate(sequences)
    np.testing.assert_array_equal(shard.read_all(), expected_tokens)

    dst_prefix = tmp_path / "restored_gpt2"
    out_meta = tpk_to_megatron(tpk_path, dst_prefix, src_idx=orig_idx)
    assert out_meta["megatron_dtype_code"] == DTYPE_CODE_UINT16
    assert out_meta["total_tokens"] == sum(seq_lens)
    assert out_meta["sha256"] == shard.sha256

    restored_bin = Path(f"{dst_prefix}.bin")
    restored_idx = Path(f"{dst_prefix}.idx")
    assert restored_bin.read_bytes() == orig_bin.read_bytes()
    assert restored_idx.read_bytes() == orig_idx.read_bytes()
    _assert_no_temp_files(tmp_path)


def test_roundtrip_int32_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(5678)
    vocab_size = 128256
    seq_lens = [64, 3000, 1500, 77]
    sequences = []
    for i, n in enumerate(seq_lens):
        arr = rng.integers(0, vocab_size, size=n, dtype=np.dtype("<i4"))
        # Guarantee tokens > 65535 in every sequence
        arr[:8] = np.arange(70000 + i * 100, 70008 + i * 100, dtype=np.dtype("<i4"))
        sequences.append(arr)
    doc_boundaries = [0, 2, 4]

    src_prefix = tmp_path / "llama3_corpus"
    orig_bin, orig_idx = _write_raw_megatron_dataset(
        src_prefix,
        sequences,
        doc_boundaries,
        DTYPE_CODE_INT32,
        np.dtype("<i4"),
    )

    tpk_path = tmp_path / "llama3_corpus.tpk"
    meta = megatron_to_tpk(
        orig_idx,  # pass .idx path to verify prefix normalization
        tpk_path,
        vocab_size=vocab_size,
        block_tokens=1024,
        codec="rans_order0",
    )
    assert meta["dtype"] == "uint32"
    assert meta["total_tokens"] == sum(seq_lens)
    assert meta["megatron_dtype_code"] == DTYPE_CODE_INT32
    assert meta["sequence_count"] == len(seq_lens)
    assert meta["document_count"] == len(doc_boundaries)

    shard = tokpack.TpkShard(tpk_path)
    assert shard.verify() is True
    assert shard.dtype == "uint32"
    expected_tokens = np.concatenate(sequences).astype(np.dtype("<u4"))
    np.testing.assert_array_equal(shard.read_all(), expected_tokens)

    dst_prefix = tmp_path / "restored_llama3"
    out_meta = tpk_to_megatron(tpk_path, dst_prefix, src_idx=orig_idx)
    assert out_meta["megatron_dtype_code"] == DTYPE_CODE_INT32
    assert out_meta["dtype"] == "int32"
    assert out_meta["total_tokens"] == sum(seq_lens)

    restored_bin = Path(f"{dst_prefix}.bin")
    restored_idx = Path(f"{dst_prefix}.idx")
    assert restored_bin.read_bytes() == orig_bin.read_bytes()
    assert restored_idx.read_bytes() == orig_idx.read_bytes()
    _assert_no_temp_files(tmp_path)


def test_int64_read_and_synthesized_idx_roundtrip(tmp_path: Path) -> None:
    sequences = [
        np.array([10, 70_000, 128_000, 42], dtype=np.dtype("<i8")),
        np.array([99_999, 1, 2, 3, 4], dtype=np.dtype("<i8")),
    ]
    src_prefix = tmp_path / "i64_corpus"
    _write_raw_megatron_dataset(
        src_prefix,
        sequences,
        [0, 1, 2],
        DTYPE_CODE_INT64,
        np.dtype("<i8"),
    )

    tpk_path = tmp_path / "i64.tpk"
    meta = megatron_to_tpk(src_prefix, tpk_path, vocab_size=200_000, block_tokens=4)
    assert meta["megatron_dtype_code"] == DTYPE_CODE_INT64
    assert meta["dtype"] == "uint32"

    # Reconstruct .idx from embedded DOC1 document boundaries when src_idx is omitted
    synth_prefix = tmp_path / "synth"
    out_meta = tpk_to_megatron(tpk_path, synth_prefix)
    assert out_meta["megatron_dtype_code"] == DTYPE_CODE_INT32
    assert out_meta["sequence_count"] == 2
    assert out_meta["document_count"] == 3

    synth_idx = read_megatron_index(f"{synth_prefix}.idx")
    np.testing.assert_array_equal(synth_idx.sequence_lengths, [4, 5])
    np.testing.assert_array_equal(synth_idx.sequence_pointers, [0, 16])
    np.testing.assert_array_equal(synth_idx.document_indices, [0, 1, 2])
    assert synth_idx.total_tokens == 9
    shard = tokpack.TpkShard(tpk_path)
    assert shard.doc_count == 2
    assert shard.doc_range(0) == (0, 4)
    assert shard.doc_range(1) == (4, 9)

    repacked = tmp_path / "repacked.tpk"
    megatron_to_tpk(synth_prefix, repacked, vocab_size=200_000, block_tokens=4)
    np.testing.assert_array_equal(
        tokpack.TpkShard(repacked).read_all(),
        np.array([10, 70_000, 128_000, 42, 99_999, 1, 2, 3, 4], dtype=np.dtype("<u4")),
    )
    _assert_no_temp_files(tmp_path)


def test_empty_dataset_roundtrip(tmp_path: Path) -> None:
    src_prefix = tmp_path / "empty"
    orig_bin, orig_idx = _write_raw_megatron_dataset(
        src_prefix,
        [],
        [0],
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )
    tpk_path = tmp_path / "empty.tpk"
    megatron_to_tpk(src_prefix, tpk_path, vocab_size=1024, block_tokens=128)

    dst_prefix = tmp_path / "empty_out"
    tpk_to_megatron(tpk_path, dst_prefix, src_idx=orig_idx)
    assert Path(f"{dst_prefix}.bin").read_bytes() == orig_bin.read_bytes()
    assert Path(f"{dst_prefix}.idx").read_bytes() == orig_idx.read_bytes()

    synth_prefix = tmp_path / "empty_synth"
    tpk_to_megatron(tpk_path, synth_prefix)
    assert Path(f"{synth_prefix}.bin").read_bytes() == b""
    assert read_megatron_index(f"{synth_prefix}.idx").total_tokens == 0


def test_write_megatron_index_atomic_overwrite(tmp_path: Path) -> None:
    idx_path = tmp_path / "test.idx"
    idx1 = MegatronIndex(
        version=1,
        dtype_code=DTYPE_CODE_UINT16,
        np_dtype=np.dtype("<u2"),
        sequence_count=2,
        document_count=2,
        sequence_lengths=np.array([3, 5], dtype=np.dtype("<i4")),
        sequence_pointers=np.array([0, 6], dtype=np.dtype("<i8")),
        document_indices=np.array([0, 2], dtype=np.dtype("<i8")),
        total_tokens=8,
    )
    write_megatron_index(idx_path, idx1)
    assert read_megatron_index(idx_path).total_tokens == 8

    idx2 = MegatronIndex(
        version=1,
        dtype_code=DTYPE_CODE_INT32,
        np_dtype=np.dtype("<i4"),
        sequence_count=1,
        document_count=2,
        sequence_lengths=np.array([12], dtype=np.dtype("<i4")),
        sequence_pointers=np.array([0], dtype=np.dtype("<i8")),
        document_indices=np.array([0, 1], dtype=np.dtype("<i8")),
        total_tokens=12,
    )
    write_megatron_index(idx_path, idx2)
    parsed = read_megatron_index(idx_path)
    assert parsed.dtype_code == DTYPE_CODE_INT32
    assert parsed.total_tokens == 12
    _assert_no_temp_files(tmp_path)


def test_reject_negative_int32_token(tmp_path: Path) -> None:
    src_prefix = tmp_path / "neg"
    _write_raw_megatron_dataset(
        src_prefix,
        [np.array([1, 2, -5, 4], dtype=np.dtype("<i4"))],
        [0, 1],
        DTYPE_CODE_INT32,
        np.dtype("<i4"),
    )
    tpk_path = tmp_path / "neg.tpk"
    with pytest.raises(ValueError, match="out of range"):
        megatron_to_tpk(src_prefix, tpk_path, vocab_size=100)
    assert not tpk_path.exists()
    _assert_no_temp_files(tmp_path)


def test_reject_corrupt_idx_magic_version_and_dtype(tmp_path: Path) -> None:
    src_prefix = tmp_path / "valid"
    _, idx_path = _write_raw_megatron_dataset(
        src_prefix,
        [np.array([1, 2, 3], dtype=np.dtype("<u2"))],
        [0, 1],
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )
    raw = bytearray(idx_path.read_bytes())

    bad_magic = tmp_path / "bad_magic.idx"
    bad = bytearray(raw)
    bad[:9] = b"BADMAGIC!"
    bad_magic.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="magic"):
        read_megatron_index(bad_magic)

    bad_ver = tmp_path / "bad_ver.idx"
    bad = bytearray(raw)
    struct.pack_into("<Q", bad, 9, 2)
    bad_ver.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="version"):
        read_megatron_index(bad_ver)

    bad_dtype = tmp_path / "bad_dtype.idx"
    bad = bytearray(raw)
    bad[17] = 99
    bad_dtype.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="dtype_code"):
        read_megatron_index(bad_dtype)


def test_reject_truncated_bin_and_mismatched_src_idx(tmp_path: Path) -> None:
    src_prefix = tmp_path / "trunc"
    bin_path, idx_path = _write_raw_megatron_dataset(
        src_prefix,
        [np.array([10, 20, 30, 40], dtype=np.dtype("<u2"))],
        [0, 1],
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )
    # Truncate .bin by 2 bytes
    bin_bytes = bin_path.read_bytes()
    bin_path.write_bytes(bin_bytes[:-2])

    with pytest.raises(ValueError, match="byte size"):
        megatron_to_tpk(src_prefix, tmp_path / "trunc.tpk", vocab_size=100)

    # Restore valid .bin and encode, then test mismatched src_idx in tpk_to_megatron
    bin_path.write_bytes(bin_bytes)
    tpk_path = tmp_path / "valid.tpk"
    megatron_to_tpk(src_prefix, tpk_path, vocab_size=100)

    other_prefix = tmp_path / "other"
    _, wrong_idx = _write_raw_megatron_dataset(
        other_prefix,
        [np.array([1, 2], dtype=np.dtype("<u2"))],
        [0, 1],
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )
    with pytest.raises(ValueError, match="total_tokens"):
        tpk_to_megatron(tpk_path, tmp_path / "out", src_idx=wrong_idx)
    _assert_no_temp_files(tmp_path)


def test_reject_narrow_dtype_and_int64_overflow(tmp_path: Path) -> None:
    arr_u32 = np.array([1, 2, 70_000, 4], dtype=np.dtype("<u4"))
    tpk_path = tmp_path / "u32.tpk"
    tokpack.encode_array(arr_u32, tpk_path, vocab_size=100_000, block_tokens=1024)
    with pytest.raises(ValueError, match="exceeds uint16"):
        tpk_to_megatron(tpk_path, tmp_path / "narrow", megatron_dtype="uint16")

    i64_prefix = tmp_path / "i64_oob"
    _write_raw_megatron_dataset(
        i64_prefix,
        [np.array([1, 2, 1 << 33], dtype=np.dtype("<i8"))],
        [0, 1],
        DTYPE_CODE_INT64,
        np.dtype("<i8"),
    )
    with pytest.raises(ValueError, match="out of range"):
        megatron_to_tpk(i64_prefix, tmp_path / "i64_oob.tpk", vocab_size=100_000)
    _assert_no_temp_files(tmp_path)


def test_tpk_to_megatron_reconstructs_exact_idx_from_doc1_without_src_idx(
    tmp_path: Path,
) -> None:
    sequences = [
        np.array([1, 2, 3], dtype=np.dtype("<u2")),
        np.array([4, 5, 6, 7, 8], dtype=np.dtype("<u2")),
        np.array([9], dtype=np.dtype("<u2")),
    ]
    src_prefix = tmp_path / "doc_aligned"
    orig_bin, orig_idx = _write_raw_megatron_dataset(
        src_prefix,
        sequences,
        [0, 1, 2, 3],
        DTYPE_CODE_UINT16,
        np.dtype("<u2"),
    )

    tpk_path = tmp_path / "doc_aligned.tpk"
    megatron_to_tpk(src_prefix, tpk_path, vocab_size=64, block_tokens=4)
    shard = tokpack.TpkShard(tpk_path)
    assert shard.doc_count == 3
    assert [shard.doc_range(i) for i in range(3)] == [(0, 3), (3, 8), (8, 9)]

    dst_prefix = tmp_path / "restored_without_idx"
    out_meta = tpk_to_megatron(tpk_path, dst_prefix)
    assert out_meta["sequence_count"] == 3
    assert out_meta["document_count"] == 4
    assert Path(f"{dst_prefix}.bin").read_bytes() == orig_bin.read_bytes()
    assert Path(f"{dst_prefix}.idx").read_bytes() == orig_idx.read_bytes()
    _assert_no_temp_files(tmp_path)


def test_legacy_shard_without_doc1_still_synthesizes_block_idx(tmp_path: Path) -> None:
    arr = np.arange(9, dtype=np.dtype("<u2"))
    tpk_path = tmp_path / "legacy_no_docs.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=64, block_tokens=4)
    shard = tokpack.TpkShard(tpk_path)
    assert shard.doc_count is None

    dst_prefix = tmp_path / "legacy_out"
    out_meta = tpk_to_megatron(tpk_path, dst_prefix)
    assert out_meta["sequence_count"] == 3
    idx = read_megatron_index(f"{dst_prefix}.idx")
    np.testing.assert_array_equal(idx.sequence_lengths, [4, 4, 1])
    np.testing.assert_array_equal(idx.sequence_pointers, [0, 8, 16])
    np.testing.assert_array_equal(idx.document_indices, [0, 3])
