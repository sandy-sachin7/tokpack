from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import struct
import sys

import pytest

import tokpack

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DECODER_PATH = REPO_ROOT / "reference" / "tpk_ref_decode.py"
VECTORS_DIR = REPO_ROOT / "tests" / "vectors"

GOLDEN_VECTORS = (
    "v1_u16.tpk",
    "v1_u32.tpk",
    "v2_u16.tpk",
    "v2_u32.tpk",
    "empty_u16.tpk",
    "v2_u32_docs.tpk",
)

MUTATIONS_PER_VECTOR = 100
TOTAL_MUTATIONS = len(GOLDEN_VECTORS) * MUTATIONS_PER_VECTOR  # 600


def _load_ref_decoder():
    spec = importlib.util.spec_from_file_location("tpk_ref_decode", REF_DECODER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


REF_DECODE = _load_ref_decoder()
decode_tpk_file = REF_DECODE.decode_tpk_file


def _run_rust_decode(path: Path) -> tuple[bool, bytes | None]:
    try:
        shard = tokpack.TpkShard(path)
        ok = shard.verify()
        if not ok:
            return False, None
        raw_rust = shard.read_all().tobytes()
        return True, raw_rust
    except (ValueError, IndexError, OSError):
        return False, None


def _run_python_decode(path: Path) -> tuple[bool, bytes | None]:
    try:
        _, raw_py = decode_tpk_file(path)
        return True, raw_py
    except (ValueError, OSError):
        return False, None


def _parse_layout(orig: bytes) -> dict[str, object]:
    file_len = len(orig)
    codec_id = orig[7]
    num_blocks = struct.unpack_from("<Q", orig, 25)[0]
    footer_offset = struct.unpack_from("<Q", orig, file_len - 8)[0]
    offsets: tuple[int, ...] = ()
    payload_len = 0
    if num_blocks > 0:
        offsets = struct.unpack_from(f"<{num_blocks + 1}Q", orig, footer_offset)
        payload_len = offsets[-1]
    payload_start = footer_offset - payload_len
    return {
        "file_len": file_len,
        "codec_id": codec_id,
        "num_blocks": num_blocks,
        "payload_start": payload_start,
        "footer_offset": footer_offset,
        "offsets": offsets,
    }


def _mutate_single_bit(orig: bytes, rng: random.Random) -> bytes:
    buf = bytearray(orig)
    pos = rng.randrange(len(buf))
    buf[pos] ^= 1 << rng.randrange(8)
    return bytes(buf)


def _mutate_multi_bit(orig: bytes, rng: random.Random) -> bytes:
    buf = bytearray(orig)
    flips = rng.randint(2, 8)
    for _ in range(flips):
        pos = rng.randrange(len(buf))
        buf[pos] ^= 1 << rng.randrange(8)
    return bytes(buf)


def _mutate_byte_overwrite(orig: bytes, rng: random.Random) -> bytes:
    buf = bytearray(orig)
    count = rng.randint(1, min(16, len(buf)))
    mode = rng.randrange(3)
    for _ in range(count):
        pos = rng.randrange(len(buf))
        if mode == 0:
            buf[pos] = rng.randrange(256)
        elif mode == 1:
            buf[pos] = 0x00
        else:
            buf[pos] = 0xFF
    return bytes(buf)


def _mutate_length(orig: bytes, rng: random.Random) -> bytes:
    n = len(orig)
    choice = rng.randrange(5)
    if choice == 0:
        return b""
    if choice == 1:
        return orig[: rng.randint(1, min(72, n - 1))]
    if choice == 2:
        return orig[: rng.randrange(1, n)]
    if choice == 3:
        cut = rng.randint(1, min(16, n - 1))
        return orig[: n - cut]
    extra = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
    return orig + extra


def _mutate_targeted(orig: bytes, layout: dict[str, object], rng: random.Random) -> bytes:
    buf = bytearray(orig)
    file_len = int(layout["file_len"])  # type: ignore[arg-type]
    num_blocks = int(layout["num_blocks"])  # type: ignore[arg-type]
    payload_start = int(layout["payload_start"])  # type: ignore[arg-type]
    footer_offset = int(layout["footer_offset"])  # type: ignore[arg-type]
    offsets: tuple[int, ...] = layout["offsets"]  # type: ignore[assignment]

    kind = rng.randrange(6)
    if kind == 0:
        # Footer offset corruptions
        bad_offsets = [
            0,
            64,
            65,
            max(65, footer_offset - 1),
            min(file_len - 8, footer_offset + 1),
            file_len - 8,
            file_len - 7,
            file_len,
            (1 << 64) - 1,
        ]
        struct.pack_into("<Q", buf, file_len - 8, rng.choice(bad_offsets))
    elif kind == 1 and num_blocks > 0:
        # BlockIndex offset corruptions
        sub = rng.randrange(4)
        if sub == 0:
            struct.pack_into("<Q", buf, footer_offset, rng.choice([1, 8, 20]))
        elif sub == 1:
            last_pos = footer_offset + num_blocks * 8
            cur = struct.unpack_from("<Q", buf, last_pos)[0]
            struct.pack_into("<Q", buf, last_pos, cur + rng.choice([1, 8]) if cur > 0 else 1)
        elif sub == 2 and num_blocks >= 2:
            idx = rng.randrange(1, num_blocks)
            pos = footer_offset + idx * 8
            prev_off = struct.unpack_from("<Q", buf, pos - 8)[0]
            struct.pack_into("<Q", buf, pos, max(0, prev_off - 1) if prev_off > 0 else 1)
        else:
            # Collapse a block below min_block_bytes
            pos = footer_offset + 8
            prev_off = struct.unpack_from("<Q", buf, pos - 8)[0]
            struct.pack_into("<Q", buf, pos, prev_off + rng.randint(0, 19))
    elif kind == 2:
        # Header metadata corruptions
        field = rng.randrange(8)
        if field == 0:
            buf[rng.randrange(4)] ^= 0x55  # magic
        elif field == 1:
            struct.pack_into("<H", buf, 4, rng.choice([0, 2, 0xFFFF]))  # version
        elif field == 2:
            buf[6] = rng.choice([0, 3, 255])  # dtype_id
        elif field == 3:
            buf[7] = rng.choice([0, 3, 255])  # codec_id
        elif field == 4:
            buf[8] = rng.choice([0, 7, 13, 14, 15, 255])  # prob_bits
        elif field == 5:
            struct.pack_into("<I", buf, 9, rng.choice([0, 65536, 65537, (1 << 24), (1 << 24) + 1]))
        elif field == 6:
            struct.pack_into("<I", buf, 13, rng.choice([0, (1 << 24) + 1, 0xFFFFFFFF]))
        else:
            struct.pack_into("<Q", buf, 25, rng.choice([0, num_blocks + 1, 1 << 40]))
    elif kind == 3:
        # Model section bit flips / corruptions
        if payload_start > 65:
            pos = rng.randrange(65, payload_start)
            buf[pos] ^= 1 << rng.randrange(8)
        else:
            buf[65] ^= 0x01
    elif kind == 4 and footer_offset > payload_start:
        # Block payload header / rANS state corruptions
        if offsets and rng.randrange(2) == 0:
            blk_idx = rng.randrange(num_blocks)
            blk_start = payload_start + offsets[blk_idx]
            blk_end = payload_start + offsets[blk_idx + 1]
            hdr_off = rng.choice([0, 4, 8, 12, 16])
            pos = min(blk_start + hdr_off, blk_end - 4)
        else:
            pos = rng.randrange(payload_start, footer_offset)
        if pos + 4 <= footer_offset and rng.randrange(2) == 0:
            struct.pack_into("<I", buf, pos, rng.choice([0, 1, 0xFFFF, 0xFFFFFFFF]))
        else:
            buf[pos] ^= 1 << rng.randrange(8)
    else:
        # SHA-256 digest corruption
        pos = rng.randrange(33, 65)
        buf[pos] ^= 1 << rng.randrange(8)

    return bytes(buf)


def _build_mutations(orig: bytes, count: int, seed: int) -> list[tuple[str, bytes]]:
    rng = random.Random(seed)
    layout = _parse_layout(orig)
    cases: list[tuple[str, bytes]] = []
    for idx in range(count):
        if idx < 25:
            kind = "single_bit"
            mut = _mutate_single_bit(orig, rng)
        elif idx < 45:
            kind = "multi_bit"
            mut = _mutate_multi_bit(orig, rng)
        elif idx < 60:
            kind = "byte_overwrite"
            mut = _mutate_byte_overwrite(orig, rng)
        elif idx < 80:
            kind = "length_trunc_append"
            mut = _mutate_length(orig, rng)
        else:
            kind = "targeted_struct"
            mut = _mutate_targeted(orig, layout, rng)
        cases.append((kind, mut))
    return cases


def _assert_differential_agreement(
    path: Path, payload: bytes, label: str
) -> bool:
    path.write_bytes(payload)
    rust_ok, rust_raw = _run_rust_decode(path)
    py_ok, py_raw = _run_python_decode(path)

    assert rust_ok == py_ok, (
        f"Differential accept/reject mismatch on {label}: "
        f"rust_ok={rust_ok}, py_ok={py_ok}, len={len(payload)}"
    )
    if rust_ok:
        assert rust_raw == py_raw, (
            f"Differential decoded bytes mismatch on {label}: "
            f"rust_len={len(rust_raw or b'')}, py_len={len(py_raw or b'')}"
        )
    return rust_ok


def test_golden_vectors_unmutated_agree() -> None:
    for fname in GOLDEN_VECTORS:
        p = VECTORS_DIR / fname
        rust_ok, rust_raw = _run_rust_decode(p)
        py_ok, py_raw = _run_python_decode(p)
        assert rust_ok is True and py_ok is True, f"golden vector rejected: {fname}"
        assert rust_raw == py_raw


def test_differential_fuzz_500_golden_mutations(tmp_path: Path) -> None:
    mut_path = tmp_path / "mutated.tpk"
    total_cases = 0
    rejected = 0

    for vec_idx, fname in enumerate(GOLDEN_VECTORS):
        orig = (VECTORS_DIR / fname).read_bytes()
        mutations = _build_mutations(
            orig, MUTATIONS_PER_VECTOR, seed=0x54504B31 + vec_idx * 1009
        )
        for case_idx, (kind, mut_bytes) in enumerate(mutations):
            accepted = _assert_differential_agreement(
                mut_path,
                mut_bytes,
                f"{fname}#{case_idx} ({kind})",
            )
            if not accepted:
                rejected += 1
            total_cases += 1

    assert total_cases == TOTAL_MUTATIONS == 600
    assert rejected > 0
