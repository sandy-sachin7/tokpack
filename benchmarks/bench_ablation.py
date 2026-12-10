#!/usr/bin/env python3
"""Council P0 ablation benchmark: frequency-rank remap + ULEB128 + seekable zstd_dict vs tokpack."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import tokpack
import zstandard as zstd

ABL_MAGIC = b"ABL1"
ABL_HEADER_STRUCT = struct.Struct("<4sBBBBIIQQQ")  # 40 bytes
TPK_HEADER_SIZE = 65


@dataclass
class AblationResult:
    codec: str
    size_bytes: int
    size_mb: float
    pct_raw: float
    bits_per_token: float
    overhead_bytes: int
    overhead_kib: float
    index_bytes: int
    vs_tokpack_pct: float
    encode_s: float
    sha256_ok: bool


def _dtype_info(dtype_name: str) -> tuple[np.dtype[Any], int, int, str]:
    if dtype_name == "uint16":
        return np.dtype("<u2"), 2, 1, "u16_le"
    if dtype_name == "uint32":
        return np.dtype("<u4"), 4, 2, "u32_le"
    raise ValueError(f"unsupported dtype: {dtype_name}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def encode_uleb128_block(ranks: np.ndarray) -> bytes:
    """Vectorized NumPy ULEB128 encoder for a 1-D block of unsigned integer ranks."""
    r = np.asarray(ranks, dtype=np.uint32)
    if r.size == 0:
        return b""

    max_r = int(r.max())
    if max_r < (1 << 21):
        b2 = r >= (1 << 7)
        b3 = r >= (1 << 14)
        lengths = 1 + b2.astype(np.int64) + b3.astype(np.int64)
        ends = np.cumsum(lengths)
        pos0 = ends - lengths
        out = np.empty(int(ends[-1]), dtype=np.uint8)
        out[pos0] = np.where(b2, (r & 0x7F) | 0x80, r).astype(np.uint8)
        if b2.any():
            r2 = r[b2] >> 7
            m3_sub = b3[b2]
            out[pos0[b2] + 1] = np.where(m3_sub, (r2 & 0x7F) | 0x80, r2).astype(np.uint8)
        if b3.any():
            out[pos0[b3] + 2] = (r[b3] >> 14).astype(np.uint8)
        return out.tobytes()

    lengths = np.ones(r.size, dtype=np.int64)
    lengths += r >= (1 << 7)
    lengths += r >= (1 << 14)
    lengths += r >= (1 << 21)
    lengths += r >= (1 << 28)
    ends = np.cumsum(lengths)
    pos0 = ends - lengths
    out = np.empty(int(ends[-1]), dtype=np.uint8)
    out[pos0] = np.where(lengths > 1, (r & 0x7F) | 0x80, r).astype(np.uint8)
    max_len = int(lengths.max())
    for k in range(1, max_len):
        mask = lengths > k
        shifted = r[mask] >> (7 * k)
        more = lengths[mask] > (k + 1)
        out[pos0[mask] + k] = np.where(more, (shifted & 0x7F) | 0x80, shifted).astype(np.uint8)
    return out.tobytes()


def decode_uleb128_block(data: bytes | memoryview | np.ndarray) -> np.ndarray:
    """Vectorized NumPy ULEB128 decoder for a 1-D byte block."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return np.empty(0, dtype=np.uint32)
    if buf[-1] >= 0x80:
        raise ValueError("truncated ULEB128 stream")

    end_idx = np.flatnonzero(buf < 0x80)
    start_idx = np.empty_like(end_idx)
    start_idx[0] = 0
    start_idx[1:] = end_idx[:-1] + 1

    lengths = end_idx - start_idx + 1
    max_len = int(lengths.max())
    if max_len > 5:
        raise ValueError(f"ULEB128 varint exceeds 5 bytes (got {max_len})")

    ranks = (buf[start_idx] & 0x7F).astype(np.uint32)
    for k in range(1, max_len):
        mask = lengths > k
        ranks[mask] |= (buf[start_idx[mask] + k] & 0x7F).astype(np.uint32) << (7 * k)
    return ranks


def _train_zstd_block_dict(
    blocks: Sequence[bytes | memoryview],
    *,
    max_sample_blocks: int = 1000,
    target_dict_bytes: int = 590 * 1024,
) -> bytes:
    """Train a bounded zstd dictionary across up to 1,000 sampled blocks."""
    num_blocks = len(blocks)
    if num_blocks <= 0:
        return b""

    if num_blocks <= max_sample_blocks:
        sample_indices = range(num_blocks)
    else:
        sample_indices = np.linspace(0, num_blocks - 1, max_sample_blocks, dtype=np.int64).tolist()

    samples = [bytes(blocks[i]) for i in sample_indices]
    total_sample_bytes = sum(len(s) for s in samples)
    dict_size = min(target_dict_bytes, max(256, total_sample_bytes // 10))
    try:
        return zstd.train_dictionary(dict_size, samples).as_bytes()
    except zstd.ZstdError:
        return b""


def _compress_blocks_mt(
    blocks: Sequence[bytes],
    *,
    level: int,
    dict_bytes: bytes = b"",
    workers: int,
) -> list[bytes]:
    if not blocks:
        return []
    local = threading.local()

    def _compress_one(block: bytes) -> bytes:
        cctx = getattr(local, "cctx", None)
        if cctx is None:
            dict_obj = zstd.ZstdCompressionDict(dict_bytes) if dict_bytes else None
            cctx = zstd.ZstdCompressor(level=level, dict_data=dict_obj)
            local.cctx = cctx
        return cctx.compress(block)

    if workers <= 1 or len(blocks) < 32:
        return [_compress_one(b) for b in blocks]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_compress_one, blocks, chunksize=16))


def _write_abl_container(
    dst_path: Path,
    *,
    dtype_code: int,
    compression_code: int,
    uleb128_flag: int,
    vocab_size: int,
    block_tokens: int,
    total_tokens: int,
    rank_map_zstd_bytes: bytes,
    dict_bytes: bytes,
    frames: Sequence[bytes],
) -> tuple[int, int, int]:
    """Write self-contained seekable ABL1 block file.

    Returns (file_size, model_dict_map_overhead_bytes, index_bytes).
    """
    header = ABL_HEADER_STRUCT.pack(
        ABL_MAGIC,
        dtype_code,
        compression_code,
        uleb128_flag,
        0,
        vocab_size,
        block_tokens,
        total_tokens,
        len(rank_map_zstd_bytes),
        len(dict_bytes),
    )
    cursor = len(header) + len(rank_map_zstd_bytes) + len(dict_bytes)
    end_offsets: list[int] = []

    with dst_path.open("wb") as f:
        f.write(header)
        if rank_map_zstd_bytes:
            f.write(rank_map_zstd_bytes)
        if dict_bytes:
            f.write(dict_bytes)
        for frame in frames:
            f.write(frame)
            cursor += len(frame)
            end_offsets.append(cursor)
        index_arr = np.asarray(end_offsets, dtype="<u8")
        index_bytes_raw = index_arr.tobytes()
        f.write(index_bytes_raw)
        f.write(len(end_offsets).to_bytes(8, "little"))

    file_size = dst_path.stat().st_size
    overhead_bytes = len(rank_map_zstd_bytes) + len(dict_bytes)
    index_bytes = len(index_bytes_raw) + 8
    return file_size, overhead_bytes, index_bytes


def _verify_abl_container(artifact_path: Path, expected_sha256: str) -> bool:
    """Decode every block from a self-contained ABL1 file and verify full-stream SHA-256."""
    file_size = artifact_path.stat().st_size
    if file_size < ABL_HEADER_STRUCT.size + 8:
        return False

    with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mv = memoryview(mm)
        try:
            (
                magic,
                dtype_code,
                compression_code,
                uleb128_flag,
                _,
                _,
                block_tokens,
                total_tokens,
                rank_map_len,
                dict_len,
            ) = ABL_HEADER_STRUCT.unpack_from(mv, 0)
            if magic != ABL_MAGIC:
                return False
            if dtype_code == 1:
                np_dtype = np.dtype("<u2")
            elif dtype_code == 2:
                np_dtype = np.dtype("<u4")
            else:
                return False

            num_blocks = int.from_bytes(mv[file_size - 8 : file_size], "little")
            expected_blocks = (total_tokens + block_tokens - 1) // block_tokens if total_tokens else 0
            if num_blocks != expected_blocks:
                return False

            index_start = file_size - 8 - num_blocks * 8
            cursor = ABL_HEADER_STRUCT.size
            if index_start < cursor + rank_map_len + dict_len:
                return False

            rank_to_tok: np.ndarray | None = None
            if rank_map_len > 0:
                rank_map_raw = zstd.ZstdDecompressor().decompress(mv[cursor : cursor + rank_map_len])
                rank_to_tok = np.frombuffer(rank_map_raw, dtype=np_dtype)
            cursor += rank_map_len

            dctx: zstd.ZstdDecompressor | None = None
            if compression_code == 1:
                if dict_len > 0:
                    dict_obj = zstd.ZstdCompressionDict(bytes(mv[cursor : cursor + dict_len]))
                    dctx = zstd.ZstdDecompressor(dict_data=dict_obj)
                else:
                    dctx = zstd.ZstdDecompressor()
            cursor += dict_len

            end_offsets = np.frombuffer(bytes(mv[index_start : file_size - 8]), dtype="<u8")
            if num_blocks > 0 and int(end_offsets[-1]) != index_start:
                return False

            h = hashlib.sha256()
            decoded_tokens = 0
            prev = cursor
            for i in range(num_blocks):
                end = int(end_offsets[i])
                if end < prev or end > index_start:
                    return False
                payload: bytes | memoryview = mv[prev:end]
                prev = end
                if dctx is not None:
                    payload = dctx.decompress(payload)
                if uleb128_flag == 1:
                    vals = decode_uleb128_block(payload)
                else:
                    vals = np.frombuffer(payload, dtype=np_dtype)
                if rank_to_tok is not None:
                    toks = rank_to_tok[vals]
                elif isinstance(payload, memoryview):
                    toks = np.array(vals, dtype=np_dtype, copy=True)
                else:
                    toks = vals.astype(np_dtype, copy=False)
                decoded_tokens += int(toks.size)
                h.update(memoryview(toks).cast("B"))
                del toks, vals, payload

            return decoded_tokens == total_tokens and h.hexdigest() == expected_sha256
        finally:
            mv.release()


def _verify_raw_file(raw_path: Path, expected_sha256: str) -> bool:
    return _sha256_file(raw_path) == expected_sha256


def _verify_tokpack_shard(tpk_path: Path, expected_sha256: str) -> tuple[bool, int, int]:
    shard = tokpack.TpkShard(tpk_path)
    if not shard.verify():
        return False, 0, 0
    h_blocks = hashlib.sha256()
    for i in range(shard.num_blocks):
        arr = shard.read_block(i)
        h_blocks.update(memoryview(arr).cast("B"))
    if h_blocks.hexdigest() != expected_sha256:
        return False, 0, 0
    all_arr = shard.read_all()
    if hashlib.sha256(memoryview(all_arr).cast("B")).hexdigest() != expected_sha256:
        return False, 0, 0

    file_size = tpk_path.stat().st_size
    with tpk_path.open("rb") as f:
        f.seek(file_size - 16)
        tail = f.read(16)
    payload_len, footer_offset = struct.unpack("<QQ", tail)
    model_overhead_bytes = int(footer_offset) - TPK_HEADER_SIZE - int(payload_len)
    index_bytes = (shard.num_blocks + 1) * 8 + 8
    return True, model_overhead_bytes, index_bytes


def _build_frequency_rank_map(
    tokens: np.ndarray,
    vocab_size: int,
    np_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute descending-frequency rank mapping (0 = most frequent)."""
    counts = np.bincount(tokens, minlength=vocab_size)
    active = np.flatnonzero(counts > 0).astype(np_dtype)
    order = np.argsort(-counts[active], kind="stable")
    rank_to_tok = active[order]
    tok_to_rank = np.empty(vocab_size, dtype=np.uint32)
    tok_to_rank[rank_to_tok] = np.arange(rank_to_tok.size, dtype=np.uint32)
    remapped = tok_to_rank[tokens]
    return rank_to_tok, tok_to_rank, remapped


def _format_block_label(block_tokens: int) -> str:
    if block_tokens % 1024 == 0:
        return f"{block_tokens // 1024}k"
    return str(block_tokens)


def run_ablation(
    *,
    input_path: Path,
    dtype_name: str,
    vocab_size: int,
    block_tokens: int,
    zstd_dict_kb: int,
    workers: int,
) -> dict[str, Any]:
    np_dtype, elem_bytes, dtype_code, raw_elem_label = _dtype_info(dtype_name)
    raw_bytes = input_path.stat().st_size
    if raw_bytes == 0:
        raise ValueError(f"input file is empty: {input_path}")
    if raw_bytes % elem_bytes != 0:
        raise ValueError(
            f"input size ({raw_bytes} B) is not a multiple of {dtype_name} ({elem_bytes} B)"
        )

    tokens = np.fromfile(input_path, dtype=np_dtype)
    total_tokens = int(tokens.size)
    if int(tokens.max()) >= vocab_size:
        raise ValueError(
            f"token id {int(tokens.max())} >= --vocab-size {vocab_size}"
        )
    raw_sha256 = hashlib.sha256(memoryview(tokens).cast("B")).hexdigest()
    num_blocks = (total_tokens + block_tokens - 1) // block_tokens
    blk_label = _format_block_label(block_tokens)
    target_dict_bytes = zstd_dict_kb * 1024

    # Prepare raw blocks and frequency-rank remapped blocks
    raw_blocks = [
        tokens[i : min(total_tokens, i + block_tokens)].tobytes()
        for i in range(0, total_tokens, block_tokens)
    ]

    t_rank0 = time.perf_counter()
    rank_to_tok, _, remapped_tokens = _build_frequency_rank_map(tokens, vocab_size, np_dtype)
    rank_map_zstd_bytes = zstd.ZstdCompressor(level=19).compress(rank_to_tok.tobytes())
    rank_prep_s = time.perf_counter() - t_rank0

    remapped_raw_arr = remapped_tokens.astype(np_dtype, copy=False)
    remapped_raw_blocks = [
        remapped_raw_arr[i : min(total_tokens, i + block_tokens)].tobytes()
        for i in range(0, total_tokens, block_tokens)
    ]

    t_uleb0 = time.perf_counter()
    uleb_blocks = [
        encode_uleb128_block(remapped_tokens[i : min(total_tokens, i + block_tokens)])
        for i in range(0, total_tokens, block_tokens)
    ]
    uleb_prep_s = time.perf_counter() - t_uleb0

    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="tokzip_ablation_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)

        # 1. raw
        raw_ok = _verify_raw_file(input_path, raw_sha256)
        records.append(
            {
                "codec": "raw",
                "size_bytes": raw_bytes,
                "overhead_bytes": 0,
                "index_bytes": 0,
                "encode_s": 0.0,
                "sha256_ok": raw_ok,
            }
        )

        # 2. zstd_block_4k (l=3)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(raw_blocks, level=3, workers=workers)
        p = work_dir / "zstd_block_l3.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=b"",
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = time.perf_counter() - t0
        records.append(
            {
                "codec": f"zstd_block_{blk_label} (l=3)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 3. zstd_dict_block_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        raw_dict_bytes = _train_zstd_block_dict(raw_blocks, target_dict_bytes=target_dict_bytes)
        frames = _compress_blocks_mt(raw_blocks, level=19, dict_bytes=raw_dict_bytes, workers=workers)
        p = work_dir / "zstd_dict_block_l19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=b"",
            dict_bytes=raw_dict_bytes,
            frames=frames,
        )
        enc_s = time.perf_counter() - t0
        records.append(
            {
                "codec": f"zstd_dict_block_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 4. rank_remap + uleb128 (raw)
        t0 = time.perf_counter()
        p = work_dir / "rank_uleb128_raw.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=0,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=uleb_blocks,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": "rank_remap + uleb128 (raw)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 5. rank_remap + uleb128 + zstd_4k (l=3)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(uleb_blocks, level=3, workers=workers)
        p = work_dir / "rank_uleb128_zstd3.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_{blk_label} (l=3)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 6. rank_remap + uleb128 + zstd_4k (l=19)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(uleb_blocks, level=19, workers=workers)
        p = work_dir / "rank_uleb128_zstd19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_{blk_label} (l=19)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 7. rank_remap + uleb128 + zstd_dict_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        uleb_dict_bytes = _train_zstd_block_dict(uleb_blocks, target_dict_bytes=target_dict_bytes)
        frames = _compress_blocks_mt(uleb_blocks, level=19, dict_bytes=uleb_dict_bytes, workers=workers)
        p = work_dir / "rank_uleb128_zstd_dict19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=uleb_dict_bytes,
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_dict_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 8. rank_remap + u32_le/u16_le + zstd_dict_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        remap_raw_dict_bytes = _train_zstd_block_dict(
            remapped_raw_blocks, target_dict_bytes=target_dict_bytes
        )
        frames = _compress_blocks_mt(
            remapped_raw_blocks, level=19, dict_bytes=remap_raw_dict_bytes, workers=workers
        )
        p = work_dir / "rank_raw_zstd_dict19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=remap_raw_dict_bytes,
            frames=frames,
        )
        enc_s = rank_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + {raw_elem_label} + zstd_dict_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 9. tokpack (bigram_lz, 4K)
        tpk_path = work_dir / "shard_bigram_lz.tpk"
        t0 = time.perf_counter()
        tokpack.encode_bin(
            input_path,
            tpk_path,
            dtype_name,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            codec="bigram_lz",
        )
        enc_s = time.perf_counter() - t0
        tpk_ok, tpk_ovh, tpk_idx = _verify_tokpack_shard(tpk_path, raw_sha256)
        tpk_bytes = tpk_path.stat().st_size
        records.append(
            {
                "codec": f"tokpack (bigram_lz, {blk_label.upper()})",
                "size_bytes": tpk_bytes,
                "overhead_bytes": tpk_ovh,
                "index_bytes": tpk_idx,
                "encode_s": enc_s,
                "sha256_ok": tpk_ok,
            }
        )

    results: list[AblationResult] = []
    for rec in records:
        sz = int(rec["size_bytes"])
        ovh = int(rec["overhead_bytes"])
        results.append(
            AblationResult(
                codec=str(rec["codec"]),
                size_bytes=sz,
                size_mb=sz / 1e6,
                pct_raw=(sz / raw_bytes) * 100.0,
                bits_per_token=(sz * 8.0) / total_tokens,
                overhead_bytes=ovh,
                overhead_kib=ovh / 1024.0,
                index_bytes=int(rec["index_bytes"]),
                vs_tokpack_pct=((sz / tpk_bytes) - 1.0) * 100.0,
                encode_s=float(rec["encode_s"]),
                sha256_ok=bool(rec["sha256_ok"]),
            )
        )

    return {
        "input": str(input_path),
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "active_vocab": int(rank_to_tok.size),
        "total_tokens": total_tokens,
        "raw_bytes": raw_bytes,
        "raw_sha256": raw_sha256,
        "block_tokens": block_tokens,
        "num_blocks": num_blocks,
        "zstd_dict_kb": zstd_dict_kb,
        "rank_map_zstd_bytes": len(rank_map_zstd_bytes),
        "results": [asdict(r) for r in results],
    }


def _print_markdown(payload: dict[str, Any]) -> None:
    print(
        f"### Ablation: `{payload['input']}` "
        f"(dtype=`{payload['dtype']}`, vocab={payload['vocab_size']:,}, "
        f"active={payload['active_vocab']:,}, tokens={payload['total_tokens']:,}, "
        f"blocks={payload['num_blocks']:,} @ {payload['block_tokens']} tok/blk)"
    )
    print(
        f"- Raw SHA-256: `{payload['raw_sha256']}` | "
        f"zstd-19 rank_map: `{payload['rank_map_zstd_bytes']:,} B` "
        f"({payload['rank_map_zstd_bytes'] / 1024.0:.1f} KiB) | "
        f"Block index: `{payload['num_blocks'] * 8 + 8:,} B` "
        f"({(payload['num_blocks'] * 8 + 8) / 1024.0:.1f} KiB)"
    )
    print()
    print(
        "| Codec | Size (MB, 1e6 B) | % Raw | bits/tok | "
        "Model/Dict/Map Overhead (KiB) | vs tokpack (%) | SHA-256 |"
    )
    print("|---|---:|---:|---:|---:|---:|:---:|")
    for r in payload["results"]:
        sha_str = "PASS" if r["sha256_ok"] else "FAIL"
        vs_tpk = f"{r['vs_tokpack_pct']:+.2f}%"
        print(
            f"| {r['codec']} | {r['size_mb']:.3f} | {r['pct_raw']:.2f}% | "
            f"{r['bits_per_token']:.3f} | {r['overhead_kib']:.1f} | {vs_tpk} | {sha_str} |"
        )
    print()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Council P0 ablation benchmark: frequency-rank remap + ULEB128 + zstd_dict vs tokpack."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to raw little-endian .bin token file")
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        required=True,
        help="Element dtype of input .bin",
    )
    parser.add_argument("--vocab-size", type=int, required=True, help="Vocabulary size (max token + 1)")
    parser.add_argument("--block-tokens", type=int, default=4096, help="Tokens per seekable block (default: 4096)")
    parser.add_argument("--zstd-dict-kb", type=int, default=590, help="Target zstd dict size in KiB (default: 590)")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="Worker threads for parallel block zstd compression",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON results")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.vocab_size <= 0:
        raise ValueError("--vocab-size must be > 0")
    if args.dtype == "uint16" and args.vocab_size > 65536:
        raise ValueError("vocab_size > 65536 requires --dtype uint32")
    if args.block_tokens <= 0:
        raise ValueError("--block-tokens must be > 0")
    if args.zstd_dict_kb <= 0:
        raise ValueError("--zstd-dict-kb must be > 0")

    payload = run_ablation(
        input_path=args.input,
        dtype_name=args.dtype,
        vocab_size=args.vocab_size,
        block_tokens=args.block_tokens,
        zstd_dict_kb=args.zstd_dict_kb,
        workers=max(1, args.workers),
    )
    _print_markdown(payload)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not all(r["sha256_ok"] for r in payload["results"]):
        print("ERROR: one or more baselines failed SHA-256 verification", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
