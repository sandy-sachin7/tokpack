from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import tokpack

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DECODER_PATH = REPO_ROOT / "reference" / "tpk_ref_decode.py"
VECTORS_DIR = REPO_ROOT / "tests" / "vectors"
MANIFEST_PATH = VECTORS_DIR / "manifest.json"


def _load_ref_decoder():
    spec = importlib.util.spec_from_file_location("tpk_ref_decode", REF_DECODER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


REF_DECODE = _load_ref_decoder()
MANIFEST = json.loads(MANIFEST_PATH.read_text())


def test_vectors_directory_stays_lean() -> None:
    total_size = sum(p.stat().st_size for p in VECTORS_DIR.iterdir() if p.is_file())
    assert total_size < 150 * 1024, f"vectors dir too large: {total_size} bytes"
    assert len(MANIFEST) == 9


def test_reference_decoder_uses_only_stdlib() -> None:
    tree = ast.parse(REF_DECODER_PATH.read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])

    assert imported <= sys.stdlib_module_names, (
        f"non-stdlib imports found: {imported - sys.stdlib_module_names}"
    )
    assert "tokpack" not in imported
    assert "numpy" not in imported


@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["file"])
def test_golden_vector_matches_manifest_and_tokpack(entry: dict) -> None:
    tpk_path = VECTORS_DIR / entry["file"]
    assert tpk_path.exists()

    tpk_bytes = tpk_path.read_bytes()
    assert len(tpk_bytes) == entry["tpk_bytes"]
    assert hashlib.sha256(tpk_bytes).hexdigest() == entry["tpk_sha256"]

    header, ref_raw = REF_DECODE.decode_tpk_file(tpk_path)
    assert header["dtype"] == entry["dtype"]
    assert header["codec"] == entry["codec"]
    assert header["vocab_size"] == entry["vocab_size"]
    assert header["block_tokens"] == entry["block_tokens"]
    assert header["total_tokens"] == entry["total_tokens"]
    assert header["sha256"] == entry["raw_sha256"]
    assert hashlib.sha256(ref_raw).hexdigest() == entry["raw_sha256"]
    assert header["doc_count"] == entry.get("doc_count")
    assert header["doc_lengths"] == entry.get("doc_lengths")

    shard = tokpack.TpkShard(str(tpk_path))
    assert shard.verify() is True
    assert shard.dtype == entry["dtype"]
    assert shard.codec == entry["codec"]
    assert shard.vocab_size == entry["vocab_size"]
    assert shard.block_tokens == entry["block_tokens"]
    assert shard.total_tokens == entry["total_tokens"]
    assert shard.sha256 == entry["raw_sha256"]
    assert shard.doc_count == entry.get("doc_count")
    if entry.get("doc_lengths") is not None:
        for doc_idx, doc_len in enumerate(entry["doc_lengths"]):
            start, end = shard.doc_range(doc_idx)
            assert end - start == doc_len
            np.testing.assert_array_equal(
                shard.read_doc(doc_idx),
                shard.read_range(start, doc_len),
            )
    else:
        assert shard.doc_count is None
        with pytest.raises(ValueError, match="DOC1"):
            shard.doc_range(0)

    le_dtype = "<u2" if entry["dtype"] == "uint16" else "<u4"
    rust_raw = np.ascontiguousarray(shard.read_all(), dtype=le_dtype).tobytes()
    assert ref_raw == rust_raw


def test_v2_vectors_exercise_lz_direct_and_bucketed_literals() -> None:
    for fname in ("v2_u16.tpk", "v2_u32.tpk"):
        data = memoryview((VECTORS_DIR / fname).read_bytes())
        dtype_id = data[6]
        vocab_size = int.from_bytes(data[9:13], "little")
        footer_offset = int.from_bytes(data[-8:], "little")
        model, _ = REF_DECODE._read_bigram_lz_model(
            data, REF_DECODE.HEADER_SIZE, footer_offset, dtype_id, vocab_size
        )
        active_syms = set(model.ev_model.slot_sym)
        assert any(64 <= s < 80 for s in active_syms), f"{fname} missing LZ events"
        assert any(80 <= s < 1104 for s in active_syms), (
            f"{fname} missing direct literal events"
        )
        assert any(1104 <= s < 1160 for s in active_syms), (
            f"{fname} missing bucketed literal events"
        )


def test_cli_verify_only_and_out_isolated(tmp_path: Path) -> None:
    vec = VECTORS_DIR / "v2_u16.tpk"
    out_bin = tmp_path / "decoded.bin"

    verify_proc = subprocess.run(
        [sys.executable, "-S", str(REF_DECODER_PATH), str(vec), "--verify-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert "OK " in verify_proc.stdout
    assert not out_bin.exists()

    out_proc = subprocess.run(
        [sys.executable, "-S", str(REF_DECODER_PATH), str(vec), "--out", str(out_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_proc.returncode == 0, out_proc.stderr
    assert out_bin.exists()

    shard = tokpack.TpkShard(str(vec))
    expected_raw = np.ascontiguousarray(shard.read_all(), dtype="<u2").tobytes()
    assert out_bin.read_bytes() == expected_raw


def test_tampered_vector_fails_sha256_and_header_validation(tmp_path: Path) -> None:
    src = VECTORS_DIR / "v2_u16.tpk"
    orig = src.read_bytes()

    # Flip one bit in header.sha256 (offset 33..65) so decoding succeeds then SHA-256 fails
    bad_sha = bytearray(orig)
    bad_sha[33] ^= 0x01
    bad_sha_path = tmp_path / "bad_sha.tpk"
    bad_sha_path.write_bytes(bad_sha)
    with pytest.raises(ValueError, match="SHA-256"):
        REF_DECODE.decode_tpk_file(bad_sha_path)

    cli_fail = subprocess.run(
        [sys.executable, str(REF_DECODER_PATH), str(bad_sha_path), "--verify-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_fail.returncode != 0
    assert "SHA-256" in cli_fail.stderr

    # Unknown codec id fails closed
    bad_codec = bytearray(orig)
    bad_codec[7] = 99
    with pytest.raises(ValueError, match="codec"):
        REF_DECODE.decode_tpk_bytes(bad_codec)

    # Unsupported version fails closed
    bad_ver = bytearray(orig)
    bad_ver[4] = 2
    with pytest.raises(ValueError, match="version"):
        REF_DECODE.decode_tpk_bytes(bad_ver)


def test_large_bigram_table_and_rans_escape_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    # >= 200,000 tokens triggers non-empty rANS-compressed bigram table + bigram hits
    for dtype_name, np_dtype, vocab_size, codec in [
        ("uint16", np.uint16, 2048, "bigram_lz"),
        ("uint32", np.uint32, 131072, "bigram_lz"),
    ]:
        arr = np.clip(rng.zipf(1.4, size=205_000) - 1, 0, vocab_size - 1).astype(np_dtype)
        if np_dtype == np.uint32:
            arr[::10] = 70000 + (arr[::10] % 1000)
        tpk_path = tmp_path / f"big_{dtype_name}.tpk"
        tokpack.encode_array(
            arr, str(tpk_path), vocab_size=vocab_size, block_tokens=4096, codec=codec
        )
        _, ref_raw = REF_DECODE.decode_tpk_file(tpk_path)
        le_dtype = "<u2" if np_dtype == np.uint16 else "<u4"
        assert ref_raw == np.ascontiguousarray(arr, dtype=le_dtype).tobytes()

    # > 4096 distinct tokens triggers RansOrder0 escape side-channel
    esc_arr = np.arange(6000, dtype=np.uint32) + 70000
    esc_path = tmp_path / "escapes_v1_u32.tpk"
    tokpack.encode_array(
        esc_arr, str(esc_path), vocab_size=131072, block_tokens=1024, codec="rans_order0"
    )
    _, esc_raw = REF_DECODE.decode_tpk_file(esc_path)
    assert esc_raw == np.ascontiguousarray(esc_arr, dtype="<u4").tobytes()


def test_cli_reports_doc_count_for_doc1_vector() -> None:
    if not hasattr(REF_DECODE, "decode_tpk_file"):
        pass
    vec = VECTORS_DIR / "v2_u32_docs.tpk"
    proc = subprocess.run(
        [sys.executable, "-S", str(REF_DECODER_PATH), str(vec), "--verify-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "docs=8" in proc.stdout
    header, _ = REF_DECODE.decode_tpk_file(vec)
    assert header["doc_count"] == 8
    assert header["doc_lengths"] == [1, 300, 500, 1234, 65, 2000, 900, 1000]


def test_rvq_corrupt_num_events_rejected_without_oom() -> None:
    import struct

    fm = REF_DECODE.FreqModel(
        prob_bits=8,
        vocab_size=16,
        is_empty=False,
        has_escape=False,
        slot_sym=(0,) * 256,
        slot_freq=(256,) * 256,
        slot_off=tuple(range(256)),
    )
    model = REF_DECODE.RvqModel(
        shape_dims=(4, 2),
        frame_stride=2,
        vocab_size=16,
        vocab_bits=4,
        num_groups=2,
        group_modes=(0, 0),
        group_models=(fm, fm),
    )
    # Group 0 claims num_events = u32::MAX with minimal valid payload lengths.
    bad_group0 = struct.pack("<3I", 0xFFFFFFFF, 16, 0) + struct.pack("<4I", *([1 << 16] * 4))
    bad_group1 = struct.pack("<3I", 0, 16, 0) + struct.pack("<4I", *([1 << 16] * 4))
    payload = memoryview(bad_group0 + bad_group1)
    with pytest.raises(ValueError, match="num_events exceeds group capacity"):
        REF_DECODE._decode_rvq_block(payload, 8, model)


def test_rvq_model_rejects_hostile_aggregate_symbols_and_zero_block_tokens() -> None:
    import struct

    buf = struct.pack("<BQQH", 2, 1, 32, 32) + bytes(32)
    with pytest.raises(ValueError, match="aggregate RVQ model symbols"):
        REF_DECODE._read_rvq_model(memoryview(buf), 0, len(buf), 1 << 20, 13, 32, 32)

    with pytest.raises(ValueError, match="block_tokens must be > 0"):
        REF_DECODE._read_rvq_model(memoryview(buf), 0, len(buf), 16, 13, 32, 0)


def test_v3_edge_vector_exercises_escape_and_split_rle_run() -> None:
    data = memoryview((VECTORS_DIR / "v3_multimodal_edge_u32.tpk").read_bytes())
    vocab_size = int.from_bytes(data[9:13], "little")
    prob_bits = data[8]
    total_tokens = int.from_bytes(data[17:25], "little")
    block_tokens = int.from_bytes(data[13:17], "little")
    footer_offset = int.from_bytes(data[-8:], "little")
    model, _ = REF_DECODE._read_rvq_model(
        data,
        REF_DECODE.HEADER_SIZE,
        footer_offset,
        vocab_size,
        prob_bits,
        total_tokens,
        block_tokens,
    )
    assert model.group_modes == (1, 0)
    rle_active = set(model.group_models[0].slot_sym)
    assert (vocab_size + 15) in rle_active
    assert (vocab_size + 6) in rle_active
    assert model.group_models[1].has_escape is True
    assert vocab_size in set(model.group_models[1].slot_sym)
