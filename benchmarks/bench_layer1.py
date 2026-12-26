#!/usr/bin/env python3
"""5-metric Layer 1 benchmark harness for tokpack vs raw, lz4, snappy, and zstd baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import mmap
import os
import resource
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np
    import requests
    import tokpack
    import zstandard as zstd

CODEC_ORDER_TEMPLATE = (
    "{raw_name}",
    "lz4",
    "snappy",
    "zstd_block_4k",
    "zstd_whole_l3",
    "zstd_whole_l19",
    "tokpack_v1",
    "tokpack_v2",
)

HOSTILE_CODEC_ORDER_TEMPLATE = (
    "{raw_name}",
    "bitpack_raw",
    "order0_shannon_bound",
    "lz4",
    "snappy",
    "zstd_block_4k",
    "byte_shuffle_zstd_block",
    "zstd_block_l19",
    "zstd_dict_block_l19",
    "brotli_block_l6",
    "zstd_whole_l3",
    "zstd_whole_l19",
    "xz_whole",
    "tokpack_v1",
    "tokpack_v2",
)


@dataclass
class CodecMetrics:
    compressed_bytes: int
    pct_of_raw: float
    bytes_per_token: float
    bits_per_token: float
    bits_per_utf8_byte: float | None
    decode_1t_mb_s: float | None
    decode_1t_mtok_s: float | None
    decode_mt_mb_s: float | None
    decode_read_all_mb_s: float | None
    seek_p50_ms: float | None
    seek_p99_ms: float | None
    peak_alloc_mb: float | None
    peak_rss_mb: float | None
    rss_delta_mb: float | None
    sha256_ok: bool


def _dtype_info(dtype_name: str) -> tuple[Any, int, str]:
    import numpy as np

    if dtype_name == "uint16":
        return np.dtype("<u2"), 2, "raw_u16"
    if dtype_name == "uint32":
        return np.dtype("<u4"), 4, "raw_u32"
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


def _generate_synthetic_zipf(
    dst_path: Path,
    target_mb: float,
    dtype_name: str,
    vocab_size: int,
    seed: int,
) -> tuple[int, int, str]:
    """Generate deterministic truncated Zipfian (s=1.07) tokens in little-endian .bin."""
    import numpy as np

    if target_mb <= 0:
        raise ValueError("--synthetic-mb must be > 0")
    if vocab_size <= 0:
        raise ValueError("--vocab-size must be > 0")
    if dtype_name == "uint16" and vocab_size > 65536:
        raise ValueError("vocab_size > 65536 requires --dtype uint32")

    np_dtype, elem_bytes, _ = _dtype_info(dtype_name)
    target_bytes = max(elem_bytes, int(round(target_mb * 1024 * 1024)))
    total_tokens = max(1, target_bytes // elem_bytes)

    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    weights = ranks ** (-1.07)
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0

    rng = np.random.default_rng(seed)
    h = hashlib.sha256()
    chunk_tokens = 4_194_304
    remaining = total_tokens

    with dst_path.open("wb") as f:
        while remaining > 0:
            n = min(remaining, chunk_tokens)
            u = rng.random(n)
            tokens = np.searchsorted(cdf, u, side="right").astype(np_dtype)
            raw = tokens.tobytes()
            f.write(raw)
            h.update(raw)
            remaining -= n

    return total_tokens, total_tokens * elem_bytes, h.hexdigest()


FINEWEB_SHARD_URL = (
    "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/"
    "fineweb_train_{idx:06d}.bin"
)
FINEWEB_MAGIC = 20240520
FINEWEB_HEADER_BYTES = 1024


def _retry_delay(resp: requests.Response | None, attempt: int) -> float:
    base = float(1 << attempt)
    if resp is not None:
        raw = resp.headers.get("Retry-After")
        if raw is not None:
            try:
                return min(60.0, max(float(raw), base))
            except ValueError:
                pass
    return min(60.0, base)


def _fetch_http_range(
    session: requests.Session,
    url: str,
    start: int,
    length: int,
    *,
    max_retries: int = 3,
    timeout: float = 60.0,
) -> bytes:
    import requests

    end = start + length - 1
    headers = {"Range": f"bytes={start}-{end}"}

    for attempt in range(max_retries + 1):
        resp: requests.Response | None = None
        try:
            resp = session.get(url, headers=headers, stream=True, timeout=timeout)
            status = resp.status_code
            if status == 429 or 500 <= status < 600:
                delay = _retry_delay(resp, attempt)
                resp.close()
                if attempt < max_retries:
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"HTTP {status} fetching range {start}-{end} from {url} after {max_retries + 1} attempts"
                )
            if status not in (200, 206):
                resp.close()
                raise RuntimeError(f"HTTP {status} fetching {url}")

            buf = bytearray()
            skip = start if status == 200 else 0
            try:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    if skip > 0:
                        if len(chunk) <= skip:
                            skip -= len(chunk)
                            continue
                        chunk = chunk[skip:]
                        skip = 0
                    need = length - len(buf)
                    if need <= 0:
                        break
                    buf.extend(chunk[:need])
                    if len(buf) >= length:
                        break
            finally:
                resp.close()

            if len(buf) != length:
                raise RuntimeError(
                    f"truncated HTTP response from {url}: expected {length} bytes, got {len(buf)}"
                )
            return bytes(buf)
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            if resp is not None:
                resp.close()
            if attempt < max_retries:
                time.sleep(_retry_delay(None, attempt))
                continue
            raise RuntimeError(
                f"failed to download {url} after {max_retries + 1} attempts: {exc}"
            ) from exc
        except requests.RequestException as exc:
            if resp is not None:
                resp.close()
            raise RuntimeError(f"HTTP request failed for {url}: {exc}") from exc

    raise RuntimeError(f"unreachable retry exhaustion for {url}")


def _download_fineweb_tokens(
    dst_path: Path,
    target_mb: float,
    dtype_name: str,
    vocab_size: int,
) -> tuple[int, int, int | None, str]:
    """Download pre-tokenized FineWeb GPT-2 uint16 shard bytes via HTTP Range requests."""
    import requests

    if target_mb <= 0:
        raise ValueError("--download-fineweb-mb must be > 0")
    if dtype_name != "uint16":
        raise ValueError(
            "--download-fineweb-mb only supports --dtype uint16 (pre-tokenized GPT-2 FineWeb shards)"
        )
    if vocab_size < 50257:
        raise ValueError(
            f"--download-fineweb-mb requires --vocab-size >= 50257, got {vocab_size}"
        )
    if vocab_size > 65536:
        raise ValueError("vocab_size > 65536 requires --dtype uint32")

    _, elem_bytes, _ = _dtype_info(dtype_name)
    target_bytes = max(elem_bytes, int(round(target_mb * 1024 * 1024)))
    target_tokens = max(1, target_bytes // elem_bytes)
    target_bytes = target_tokens * elem_bytes

    remaining_bytes = target_bytes
    shard_idx = 1
    h = hashlib.sha256()

    session = requests.Session()
    try:
        with dst_path.open("wb") as f:
            while remaining_bytes > 0:
                url = FINEWEB_SHARD_URL.format(idx=shard_idx)
                hdr = _fetch_http_range(session, url, 0, FINEWEB_HEADER_BYTES)
                magic, ver, ntok = struct.unpack("<3i", hdr[:12])
                if magic != FINEWEB_MAGIC or ver != 1 or ntok <= 0:
                    raise RuntimeError(
                        f"unexpected FineWeb shard header at {url}: magic={magic}, ver={ver}, ntok={ntok}"
                    )
                avail_bytes = ntok * elem_bytes
                take_bytes = min(remaining_bytes, avail_bytes)
                payload = _fetch_http_range(session, url, FINEWEB_HEADER_BYTES, take_bytes)
                f.write(payload)
                h.update(payload)
                remaining_bytes -= take_bytes
                shard_idx += 1
    finally:
        session.close()

    actual_bytes = dst_path.stat().st_size
    if actual_bytes != target_bytes:
        raise RuntimeError(
            f"FineWeb download size mismatch: expected {target_bytes} bytes, got {actual_bytes}"
        )

    return target_tokens, target_bytes, None, h.hexdigest()


def _load_block_index(
    mm: mmap.mmap,
    *,
    has_dict_header: bool = False,
) -> tuple[np.ndarray, int, int, bytes]:
    """Parse optional dict header + [frames][end_offsets: num_blocks * u64][num_blocks: u64]."""
    import numpy as np

    file_size = len(mm)
    frames_start = 0
    dict_bytes = b""
    if has_dict_header:
        if file_size < 16:
            raise ValueError("corrupt dict block file: missing dict header")
        dict_len = int.from_bytes(mm[0:8], "little")
        frames_start = 8 + dict_len
        if frames_start + 8 > file_size:
            raise ValueError("corrupt dict block file: truncated dictionary")
        dict_bytes = bytes(mm[8:frames_start])

    if file_size - frames_start < 8:
        raise ValueError("corrupt block file: missing trailer")
    num_blocks = int.from_bytes(mm[file_size - 8 : file_size], "little")
    index_start = file_size - 8 - num_blocks * 8
    if index_start < frames_start:
        raise ValueError("corrupt block file: truncated index")
    end_offsets = np.frombuffer(mm[index_start : file_size - 8], dtype="<u8")
    return end_offsets, num_blocks, frames_start, dict_bytes


def _bit_width_for_vocab(vocab_size: int) -> int:
    return max(1, (vocab_size - 1).bit_length())


def _pack_u64_groups(arr_u64: np.ndarray, bit_width: int) -> np.ndarray:
    import numpy as np

    g = arr_u64.shape[0]
    out = np.zeros((g, bit_width), dtype=np.uint8)
    for lane in range(8):
        bit_pos = lane * bit_width
        byte_idx = bit_pos // 8
        bit_off = bit_pos % 8
        shifted = arr_u64[:, lane] << bit_off
        n_bytes = (bit_width + bit_off + 7) // 8
        for j in range(n_bytes):
            out[:, byte_idx + j] |= ((shifted >> (8 * j)) & 0xFF).astype(np.uint8)
    return out


def _unpack_groups(
    packed: np.ndarray, bit_width: int, np_dtype: np.dtype
) -> np.ndarray:
    import numpy as np

    g = packed.shape[0]
    out = np.empty((g, 8), dtype=np_dtype)
    mask = np.uint64((1 << bit_width) - 1)
    for lane in range(8):
        bit_pos = lane * bit_width
        byte_idx = bit_pos // 8
        bit_off = bit_pos % 8
        n_bytes = (bit_width + bit_off + 7) // 8
        acc = packed[:, byte_idx].astype(np.uint64)
        for j in range(1, n_bytes):
            acc |= packed[:, byte_idx + j].astype(np.uint64) << (8 * j)
        out[:, lane] = ((acc >> bit_off) & mask).astype(np_dtype)
    return out.reshape(-1)


BITPACK_HEADER_BYTES = 16


def _encode_bitpack(
    raw_mv: memoryview,
    dst_path: Path,
    np_dtype: np.dtype,
    elem_bytes: int,
    bit_width: int,
) -> int:
    import numpy as np

    total_tokens = len(raw_mv) // elem_bytes
    chunk_tokens = 65536
    with dst_path.open("wb") as f:
        f.write(struct.pack("<QBB6x", total_tokens, bit_width, elem_bytes))
        for start in range(0, total_tokens, chunk_tokens):
            end = min(total_tokens, start + chunk_tokens)
            arr = np.frombuffer(
                raw_mv[start * elem_bytes : end * elem_bytes], dtype=np_dtype
            )
            rem = len(arr) % 8
            if rem != 0:
                padded = np.zeros(len(arr) + (8 - rem), dtype=np.uint64)
                padded[: len(arr)] = arr
                groups = padded.reshape(-1, 8)
            else:
                groups = arr.astype(np.uint64, copy=False).reshape(-1, 8)
            f.write(_pack_u64_groups(groups, bit_width).tobytes())
    return dst_path.stat().st_size


def _read_bitpack_header(mm: mmap.mmap) -> tuple[int, int, int]:
    if len(mm) < BITPACK_HEADER_BYTES:
        raise ValueError("corrupt bitpack file: missing header")
    total_tokens, bit_width, elem_bytes = struct.unpack(
        "<QBB6x", mm[:BITPACK_HEADER_BYTES]
    )
    return int(total_tokens), int(bit_width), int(elem_bytes)


def _decode_bitpack_1t(mm: mmap.mmap, np_dtype: np.dtype, block_tokens: int) -> int:
    import numpy as np

    total_tokens, bit_width, elem_bytes = _read_bitpack_header(mm)
    chunk_groups = max(1, (block_tokens + 7) // 8)
    total_groups = (total_tokens + 7) // 8
    total_out = 0
    for g0 in range(0, total_groups, chunk_groups):
        g1 = min(total_groups, g0 + chunk_groups)
        b0 = BITPACK_HEADER_BYTES + g0 * bit_width
        b1 = BITPACK_HEADER_BYTES + g1 * bit_width
        packed = np.frombuffer(mm[b0:b1], dtype=np.uint8).reshape(g1 - g0, bit_width)
        decoded = _unpack_groups(packed, bit_width, np_dtype)
        valid = min(len(decoded), total_tokens - g0 * 8)
        total_out += valid * elem_bytes
    return total_out


def _verify_bitpack(mm: mmap.mmap, np_dtype: np.dtype, expected_sha256: str) -> bool:
    import numpy as np

    total_tokens, bit_width, _ = _read_bitpack_header(mm)
    total_groups = (total_tokens + 7) // 8
    chunk_groups = 8192
    h = hashlib.sha256()
    for g0 in range(0, total_groups, chunk_groups):
        g1 = min(total_groups, g0 + chunk_groups)
        b0 = BITPACK_HEADER_BYTES + g0 * bit_width
        b1 = BITPACK_HEADER_BYTES + g1 * bit_width
        packed = np.frombuffer(mm[b0:b1], dtype=np.uint8).reshape(g1 - g0, bit_width)
        decoded = _unpack_groups(packed, bit_width, np_dtype)
        valid = min(len(decoded), total_tokens - g0 * 8)
        h.update(decoded[:valid].tobytes())
    return h.hexdigest() == expected_sha256


def _seek_bitpack(
    mm: mmap.mmap,
    np_dtype: np.dtype,
    bit_width: int,
    start: int,
    length: int,
) -> np.ndarray:
    import numpy as np

    if length == 0:
        return np.empty(0, dtype=np_dtype)
    g0 = start // 8
    g1 = (start + length + 7) // 8
    b0 = BITPACK_HEADER_BYTES + g0 * bit_width
    b1 = BITPACK_HEADER_BYTES + g1 * bit_width
    packed = np.frombuffer(mm[b0:b1], dtype=np.uint8).reshape(g1 - g0, bit_width)
    decoded = _unpack_groups(packed, bit_width, np_dtype)
    off = start - g0 * 8
    return decoded[off : off + length]


def _read_tpk_model_bytes(path: Path) -> int:
    size = path.stat().st_size
    if size < 65 + 16:
        return 0
    with path.open("rb") as f:
        f.seek(25)
        num_blocks = struct.unpack("<Q", f.read(8))[0]
        f.seek(size - 8)
        footer_offset = struct.unpack("<Q", f.read(8))[0]
        last_off_pos = footer_offset + num_blocks * 8
        if footer_offset < 65 or last_off_pos + 8 > size - 8:
            return 0
        f.seek(last_off_pos)
        payload_len = struct.unpack("<Q", f.read(8))[0]
    return max(0, int(footer_offset) - int(payload_len) - 65)


def _benchmark_raw_text_baselines(
    raw_text_path: Path,
    work_dir: Path,
    total_tokens: int,
    elem_bytes: int,
    *,
    block_tokens: int,
    zstd_dict_kb: int,
    include_xz: bool,
    retokenize_encoding: str | None,
) -> dict[str, Any]:
    import zstandard as zstd

    raw_text_bytes = raw_text_path.stat().st_size
    raw_text_sha256 = _sha256_file(raw_text_path)
    num_token_blocks = max(1, (total_tokens + block_tokens - 1) // block_tokens)
    utf8_block_bytes = max(1024, (raw_text_bytes + num_token_blocks - 1) // num_token_blocks)
    out: dict[str, Any] = {
        "raw_text_bytes": raw_text_bytes,
        "utf8_block_bytes": utf8_block_bytes,
        "codecs": {},
    }

    with raw_text_path.open("rb") as tf, mmap.mmap(
        tf.fileno(), 0, access=mmap.ACCESS_READ
    ) as tmm:
        tmv = memoryview(tmm)
        try:
            # 1. Seekable block-framed UTF-8 baselines (matched block count to token blocks)
            t0 = time.perf_counter()
            utf8_blk_l3_path = work_dir / "text_blk.zst3"
            _encode_block_framed(
                tmv,
                utf8_blk_l3_path,
                utf8_block_bytes,
                1,
                zstd.ZstdCompressor(level=3).compress,
            )
            blk_l3_enc_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            utf8_dict_bytes = _train_zstd_block_dict(
                tmv,
                utf8_block_bytes,
                1,
                target_dict_bytes=zstd_dict_kb * 1024,
            )
            utf8_dict_obj = (
                zstd.ZstdCompressionDict(utf8_dict_bytes) if utf8_dict_bytes else None
            )
            utf8_dict_blk_l19_path = work_dir / "text_dict_blk.zst19"
            _encode_block_framed(
                tmv,
                utf8_dict_blk_l19_path,
                utf8_block_bytes,
                1,
                zstd.ZstdCompressor(level=19, dict_data=utf8_dict_obj).compress,
                dict_bytes=utf8_dict_bytes,
                write_dict_header=True,
            )
            dict_blk_l19_enc_s = time.perf_counter() - t0

            for name, cpath, enc_s, has_dict in (
                ("utf8_zstd_block_l3", utf8_blk_l3_path, blk_l3_enc_s, False),
                ("utf8_zstd_dict_block_l19", utf8_dict_blk_l19_path, dict_blk_l19_enc_s, True),
            ):
                cbytes = cpath.stat().st_size
                with cpath.open("rb") as cf, mmap.mmap(
                    cf.fileno(), 0, access=mmap.ACCESS_READ
                ) as cmm:
                    end_offsets, n_blk, frames_start, dbytes = _load_block_index(
                        cmm, has_dict_header=has_dict
                    )
                    dobj = zstd.ZstdCompressionDict(dbytes) if dbytes else None
                    dec_fn = zstd.ZstdDecompressor(dict_data=dobj).decompress
                    sha_ok = _verify_block_framed(
                        cmm, end_offsets, n_blk, frames_start, dec_fn, raw_text_sha256
                    )
                    dec_utf8_mb_s = _measure_throughput(
                        lambda m=cmm, eo=end_offsets, nb=n_blk, fs=frames_start, fn=dec_fn: _decode_block_framed_1t(
                            m, eo, nb, fs, fn
                        ),
                        raw_text_bytes,
                    )
                out["codecs"][name] = {
                    "compressed_bytes": cbytes,
                    "bits_per_token": round((cbytes * 8.0) / total_tokens, 3)
                    if total_tokens > 0
                    else 0.0,
                    "bits_per_utf8_byte": round((cbytes * 8.0) / raw_text_bytes, 3)
                    if raw_text_bytes > 0
                    else 0.0,
                    "encode_s": round(enc_s, 3),
                    "decode_1t_utf8_mb_s": round(dec_utf8_mb_s, 1),
                    "seekable": True,
                    "sha256_ok": sha_ok,
                }

            # 2. Whole-file non-seekable UTF-8 baselines
            specs: list[tuple[str, Path, Callable[[memoryview], bytes], Callable[[memoryview], bytes]]] = [
                (
                    "utf8_zstd_l3",
                    work_dir / "text.zst3",
                    lambda mv: zstd.ZstdCompressor(level=3, threads=-1).compress(mv),
                    zstd.ZstdDecompressor().decompress,
                ),
                (
                    "utf8_zstd_l19",
                    work_dir / "text.zst19",
                    lambda mv: zstd.ZstdCompressor(level=19, threads=-1).compress(mv),
                    zstd.ZstdDecompressor().decompress,
                ),
            ]
            if include_xz:
                specs.append(
                    (
                        "utf8_xz",
                        work_dir / "text.xz",
                        lambda mv: lzma.compress(mv, preset=6),
                        lzma.decompress,
                    )
                )

            for name, cpath, enc_fn, dec_fn in specs:
                t0 = time.perf_counter()
                cpath.write_bytes(enc_fn(tmv))
                enc_s = time.perf_counter() - t0
                cbytes = cpath.stat().st_size
                with cpath.open("rb") as cf, mmap.mmap(
                    cf.fileno(), 0, access=mmap.ACCESS_READ
                ) as cmm:
                    cmv = memoryview(cmm)
                    try:
                        sha_ok = hashlib.sha256(dec_fn(cmv)).hexdigest() == raw_text_sha256
                        dec_utf8_mb_s = _measure_throughput(
                            lambda fn=dec_fn, buf=cmv: len(fn(buf)), raw_text_bytes
                        )
                    finally:
                        cmv.release()
                out["codecs"][name] = {
                    "compressed_bytes": cbytes,
                    "bits_per_token": round((cbytes * 8.0) / total_tokens, 3)
                    if total_tokens > 0
                    else 0.0,
                    "bits_per_utf8_byte": round((cbytes * 8.0) / raw_text_bytes, 3)
                    if raw_text_bytes > 0
                    else 0.0,
                    "encode_s": round(enc_s, 3),
                    "decode_1t_utf8_mb_s": round(dec_utf8_mb_s, 1),
                    "seekable": False,
                    "sha256_ok": sha_ok,
                }
        finally:
            tmv.release()

    if retokenize_encoding:
        import tiktoken

        enc = tiktoken.get_encoding(retokenize_encoding)
        # Measure single-core retokenization on a bounded prefix (up to 16 MB UTF-8)
        sample_bytes = min(raw_text_bytes, 16 * 1024 * 1024)
        with raw_text_path.open("rb") as tf:
            sample_text = tf.read(sample_bytes).decode("utf-8", errors="ignore")
        chunks = [sample_text[i : i + 65536] for i in range(0, len(sample_text), 65536)]
        # Warm up
        _ = [enc.encode_ordinary(c) for c in chunks[:4]]
        t0 = time.perf_counter()
        n_toks = sum(len(enc.encode_ordinary(c)) for c in chunks)
        dt = time.perf_counter() - t0
        mtok_s = (n_toks / 1e6) / dt if dt > 0 else 0.0
        out["retokenize_1t"] = {
            "encoding": retokenize_encoding,
            "sample_utf8_bytes": len(sample_text.encode("utf-8")),
            "sample_tokens": n_toks,
            "elapsed_s": round(dt, 3),
            "mtok_s": round(mtok_s, 2),
            "raw_token_mb_s": round(mtok_s * elem_bytes, 1),
        }

    return out


def _shuffle_block(block_mv: memoryview, elem_bytes: int) -> bytes:
    """Transpose (n_tok, elem_bytes) -> (elem_bytes, n_tok) for byte-plane grouping."""
    import numpy as np

    n_tok = len(block_mv) // elem_bytes
    arr = np.frombuffer(block_mv, dtype=np.uint8).reshape(n_tok, elem_bytes)
    return np.ascontiguousarray(arr.T).tobytes()


def _unshuffle_block(buf: bytes | memoryview, elem_bytes: int) -> bytes:
    """Inverse transpose (elem_bytes, n_tok) -> (n_tok, elem_bytes)."""
    import numpy as np

    n_tok = len(buf) // elem_bytes
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(elem_bytes, n_tok)
    return np.ascontiguousarray(arr.T).tobytes()


def _train_zstd_block_dict(
    raw_mv: memoryview,
    block_tokens: int,
    elem_bytes: int,
    *,
    max_sample_blocks: int = 1000,
    target_dict_bytes: int = 112 * 1024,
) -> bytes:
    """Train a bounded zstd dictionary across up to 1,000 blocks."""
    import numpy as np
    import zstandard as zstd

    total_bytes = len(raw_mv)
    block_bytes = block_tokens * elem_bytes
    num_blocks = (total_bytes + block_bytes - 1) // block_bytes
    if num_blocks <= 0:
        return b""

    if num_blocks <= max_sample_blocks:
        sample_indices = range(num_blocks)
    else:
        sample_indices = np.linspace(
            0, num_blocks - 1, max_sample_blocks, dtype=np.int64
        ).tolist()

    samples = [
        bytes(raw_mv[b * block_bytes : min(total_bytes, (b + 1) * block_bytes)])
        for b in sample_indices
    ]
    total_sample_bytes = sum(len(s) for s in samples)
    dict_size = min(target_dict_bytes, max(256, total_sample_bytes // 10))
    try:
        return zstd.train_dictionary(dict_size, samples).as_bytes()
    except zstd.ZstdError:
        return b""


def _encode_block_framed(
    raw_mv: memoryview,
    dst_path: Path,
    block_tokens: int,
    elem_bytes: int,
    compress_fn: Callable[[memoryview | bytes], Any],
    *,
    shuffle: bool = False,
    dict_bytes: bytes = b"",
    write_dict_header: bool = False,
) -> int:
    import numpy as np

    total_bytes = len(raw_mv)
    block_bytes = block_tokens * elem_bytes
    end_offsets: list[int] = []
    cursor = 0

    with dst_path.open("wb") as f:
        if write_dict_header:
            f.write(len(dict_bytes).to_bytes(8, "little"))
            if dict_bytes:
                f.write(dict_bytes)
            cursor = 8 + len(dict_bytes)
        for start in range(0, total_bytes, block_bytes):
            end = min(total_bytes, start + block_bytes)
            block_mv = raw_mv[start:end]
            payload = _shuffle_block(block_mv, elem_bytes) if shuffle else block_mv
            frame = compress_fn(payload)
            f.write(frame)
            cursor += len(frame)
            end_offsets.append(cursor)
        index_arr = np.asarray(end_offsets, dtype="<u8")
        f.write(index_arr.tobytes())
        f.write(len(end_offsets).to_bytes(8, "little"))

    return dst_path.stat().st_size


def _decode_block_framed_1t(
    mm: mmap.mmap,
    end_offsets: np.ndarray,
    num_blocks: int,
    frames_start: int,
    decompress_fn: Callable[[memoryview], Any],
    *,
    elem_bytes: int = 0,
    shuffle: bool = False,
) -> int:
    mv = memoryview(mm)
    total = 0
    prev = frames_start
    try:
        for i in range(num_blocks):
            end = int(end_offsets[i])
            out = decompress_fn(mv[prev:end])
            if shuffle:
                out = _unshuffle_block(out, elem_bytes)
            total += len(out)
            prev = end
    finally:
        mv.release()
    return total


def _decode_blocks_mt(
    pool: ThreadPoolExecutor,
    num_blocks: int,
    workers: int,
    worker_fn: Callable[[int, int], int],
) -> int:
    if num_blocks == 0:
        return 0
    num_workers = max(1, min(workers, num_blocks))
    ranges: list[tuple[int, int]] = []
    base, rem = divmod(num_blocks, num_workers)
    cur = 0
    for w in range(num_workers):
        span = base + (1 if w < rem else 0)
        ranges.append((cur, cur + span))
        cur += span
    return sum(pool.map(lambda r: worker_fn(r[0], r[1]), ranges))


def _decode_block_framed_mt(
    pool: ThreadPoolExecutor,
    mv: memoryview,
    end_offsets: np.ndarray,
    num_blocks: int,
    frames_start: int,
    workers: int,
    make_decompress_fn: Callable[[], Callable[[memoryview], Any]],
    *,
    elem_bytes: int = 0,
    shuffle: bool = False,
) -> int:
    def _worker(start_b: int, end_b: int) -> int:
        dec_fn = make_decompress_fn()
        local_total = 0
        prev = frames_start if start_b == 0 else int(end_offsets[start_b - 1])
        for b in range(start_b, end_b):
            end = int(end_offsets[b])
            out = dec_fn(mv[prev:end])
            if shuffle:
                out = _unshuffle_block(out, elem_bytes)
            local_total += len(out)
            prev = end
        return local_total

    return _decode_blocks_mt(pool, num_blocks, workers, _worker)


def _decode_tokpack_mt(
    pool: ThreadPoolExecutor,
    shard: tokpack.TpkShard,
    workers: int,
) -> int:
    def _worker(start_b: int, end_b: int) -> int:
        local_total = 0
        for b in range(start_b, end_b):
            local_total += shard.read_block(b).nbytes
        return local_total

    return _decode_blocks_mt(pool, shard.num_blocks, workers, _worker)


def _verify_block_framed(
    mm: mmap.mmap,
    end_offsets: np.ndarray,
    num_blocks: int,
    frames_start: int,
    decompress_fn: Callable[[memoryview], Any],
    expected_sha256: str,
    *,
    elem_bytes: int = 0,
    shuffle: bool = False,
) -> bool:
    mv = memoryview(mm)
    h = hashlib.sha256()
    prev = frames_start
    try:
        for i in range(num_blocks):
            end = int(end_offsets[i])
            out = decompress_fn(mv[prev:end])
            if shuffle:
                out = _unshuffle_block(out, elem_bytes)
            h.update(out)
            prev = end
    finally:
        mv.release()
    return h.hexdigest() == expected_sha256


def _seek_block_framed(
    mv: memoryview,
    end_offsets: np.ndarray,
    frames_start: int,
    decompress_fn: Callable[[memoryview], Any],
    block_tokens: int,
    elem_bytes: int,
    np_dtype: np.dtype,
    start: int,
    length: int,
    *,
    shuffle: bool = False,
) -> np.ndarray:
    import numpy as np

    if length == 0:
        return np.empty(0, dtype=np_dtype)
    first_b = start // block_tokens
    last_b = (start + length - 1) // block_tokens
    chunks: list[Any] = []
    prev = frames_start if first_b == 0 else int(end_offsets[first_b - 1])
    for b in range(first_b, last_b + 1):
        end = int(end_offsets[b])
        out = decompress_fn(mv[prev:end])
        if shuffle:
            out = _unshuffle_block(out, elem_bytes)
        chunks.append(out)
        prev = end
    joined = (
        memoryview(chunks[0])
        if len(chunks) == 1
        else b"".join(bytes(c) for c in chunks)
    )
    offset_bytes = (start - first_b * block_tokens) * elem_bytes
    window_bytes = joined[offset_bytes : offset_bytes + length * elem_bytes]
    return np.frombuffer(window_bytes, dtype=np_dtype)


def _compute_order0_shannon_bound(
    raw_mm: mmap.mmap,
    np_dtype: np.dtype,
    elem_bytes: int,
    total_tokens: int,
) -> float:
    """Compute exact Order-0 Shannon entropy H0 (bits/token) across the shard."""
    import numpy as np

    if total_tokens == 0:
        return 0.0

    chunk_tokens = 4_194_304
    if elem_bytes == 2:
        counts = np.zeros(65536, dtype=np.int64)
        for start_tok in range(0, total_tokens, chunk_tokens):
            end_tok = min(total_tokens, start_tok + chunk_tokens)
            arr = np.frombuffer(
                raw_mm,
                dtype=np_dtype,
                count=end_tok - start_tok,
                offset=start_tok * elem_bytes,
            )
            counts += np.bincount(arr, minlength=65536)
            del arr
        nonzero = counts[counts > 0].astype(np.float64)
    else:
        freq_map: dict[int, int] = {}
        dense_limit = 2_097_152
        dense_counts: np.ndarray | None = np.zeros(dense_limit, dtype=np.int64)
        for start_tok in range(0, total_tokens, chunk_tokens):
            end_tok = min(total_tokens, start_tok + chunk_tokens)
            arr = np.frombuffer(
                raw_mm,
                dtype=np_dtype,
                count=end_tok - start_tok,
                offset=start_tok * elem_bytes,
            )
            if dense_counts is not None:
                if int(arr.max()) < dense_limit:
                    dense_counts += np.bincount(arr, minlength=dense_limit)
                    del arr
                    continue
                for k in np.flatnonzero(dense_counts).tolist():
                    freq_map[k] = int(dense_counts[k])
                dense_counts = None
            vals, cnts = np.unique(arr, return_counts=True)
            del arr
            for k, c in zip(vals.tolist(), cnts.tolist()):
                freq_map[k] = freq_map.get(k, 0) + c
        if dense_counts is not None:
            nonzero = dense_counts[dense_counts > 0].astype(np.float64)
        else:
            nonzero = np.fromiter(freq_map.values(), dtype=np.float64)

    probs = nonzero / float(total_tokens)
    return float(-np.sum(probs * np.log2(probs)))


def _decode_raw_1t(mm: mmap.mmap, total_bytes: int, block_bytes: int) -> int:
    total = 0
    for start in range(0, total_bytes, block_bytes):
        end = min(total_bytes, start + block_bytes)
        buf = mm[start:end]
        total += len(buf)
    return total


def _decode_tokpack_1t(shard: tokpack.TpkShard) -> int:
    total = 0
    for i in range(shard.num_blocks):
        arr = shard.read_block(i)
        total += arr.nbytes
    return total


def _verify_tokpack(shard: tokpack.TpkShard, expected_sha256: str) -> bool:
    if not shard.verify():
        return False
    h_blocks = hashlib.sha256()
    for i in range(shard.num_blocks):
        arr = shard.read_block(i)
        h_blocks.update(memoryview(arr).cast("B"))
    if h_blocks.hexdigest() != expected_sha256:
        return False
    all_arr = shard.read_all()
    h_all = hashlib.sha256(memoryview(all_arr).cast("B")).hexdigest()
    return h_all == expected_sha256


def _measure_throughput(
    fn: Callable[[], int],
    raw_bytes: int,
    min_runs: int = 3,
    min_elapsed_s: float = 0.5,
    max_runs: int = 25,
) -> float:
    _ = fn()  # Warm up 1 pass
    times: list[float] = []
    total_elapsed = 0.0
    while len(times) < min_runs or (total_elapsed < min_elapsed_s and len(times) < max_runs):
        t0 = time.perf_counter()
        _ = fn()
        dt = time.perf_counter() - t0
        times.append(dt)
        total_elapsed += dt
    median_s = statistics.median(times)
    return (raw_bytes / 1e6) / median_s if median_s > 0 else 0.0


def _measure_seeks(
    seek_fn: Callable[[int, int], np.ndarray],
    raw_mm: mmap.mmap,
    elem_bytes: int,
    np_dtype: np.dtype,
    total_tokens: int,
    window: int,
    seed: int,
    seek_iters: int,
) -> tuple[float, float]:
    import numpy as np

    rng = np.random.default_rng(seed)
    max_start = max(0, total_tokens - window)
    if max_start == 0:
        starts = np.zeros(seek_iters, dtype=np.int64)
    else:
        starts = rng.integers(0, max_start + 1, size=seek_iters, dtype=np.int64)

    # Sanity-check exactness and warm up caches on disjoint offsets before timing
    rng_warmup = np.random.default_rng(seed + 1)
    warmup_count = min(32, max(16, seek_iters))
    if max_start == 0:
        warmup_starts = np.zeros(warmup_count, dtype=np.int64)
    else:
        warmup_starts = rng_warmup.integers(0, max_start + 1, size=warmup_count, dtype=np.int64)

    for idx_w, s in enumerate(warmup_starts):
        start_i = int(s)
        got = seek_fn(start_i, window)
        if idx_w < 16:
            b0 = start_i * elem_bytes
            b1 = b0 + window * elem_bytes
            expected = np.frombuffer(raw_mm[b0:b1], dtype=np_dtype)
            if not np.array_equal(got, expected):
                raise AssertionError(f"seek mismatch at start={start_i}, window={window}")

    latencies_ms = np.empty(seek_iters, dtype=np.float64)
    for idx, s in enumerate(starts):
        start_i = int(s)
        t0 = time.perf_counter_ns()
        _ = seek_fn(start_i, window)
        t1 = time.perf_counter_ns()
        latencies_ms[idx] = (t1 - t0) / 1e6

    return float(np.percentile(latencies_ms, 50)), float(np.percentile(latencies_ms, 99))


def _read_proc_mem_mb() -> tuple[float, float] | None:
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None
    vm_rss_kb: int | None = None
    vm_hwm_kb: int | None = None
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            vm_rss_kb = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            vm_hwm_kb = int(line.split()[1])
    if vm_rss_kb is None or vm_hwm_kb is None:
        return None
    return (vm_rss_kb * 1024.0) / 1e6, (vm_hwm_kb * 1024.0) / 1e6


def _rss_mb_from_rusage() -> float:
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return maxrss / 1e6
    return (maxrss * 1024.0) / 1e6


def _reset_proc_hwm() -> bool:
    clear_path = Path("/proc/self/clear_refs")
    if not clear_path.exists():
        return False
    try:
        clear_path.write_text("5\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _run_rss_worker(
    codec: str,
    artifact_path: Path,
    dtype_name: str,
    block_tokens: int,
    raw_bytes: int,
) -> int:
    elem_bytes = 2 if dtype_name == "uint16" else 4
    raw_name = "raw_u16" if dtype_name == "uint16" else "raw_u32"
    block_bytes = block_tokens * elem_bytes

    def _begin_measure() -> tuple[bool, tuple[float, float] | None]:
        cleared = _reset_proc_hwm()
        pre = _read_proc_mem_mb()
        tracemalloc.start()
        return cleared, pre

    if codec == raw_name:
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            _decode_raw_1t(mm, raw_bytes, block_bytes)
    elif codec == "bitpack_raw":
        np_dtype, _, _ = _dtype_info(dtype_name)
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            _decode_bitpack_1t(mm, np_dtype, block_tokens)
    elif codec == "lz4":
        import lz4.frame

        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                _ = lz4.frame.decompress(mv)
            finally:
                mv.release()
    elif codec == "snappy":
        import cramjam

        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                _ = cramjam.snappy.decompress(mv)
            finally:
                mv.release()
    elif codec in ("zstd_block_4k", "zstd_block_l19"):
        import numpy as np  # noqa: F401
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end_offsets, num_blocks, frames_start, _ = _load_block_index(mm)
            _decode_block_framed_1t(
                mm, end_offsets, num_blocks, frames_start, dctx.decompress
            )
    elif codec == "byte_shuffle_zstd_block":
        import numpy as np  # noqa: F401
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end_offsets, num_blocks, frames_start, _ = _load_block_index(mm)
            _decode_block_framed_1t(
                mm,
                end_offsets,
                num_blocks,
                frames_start,
                dctx.decompress,
                elem_bytes=elem_bytes,
                shuffle=True,
            )
    elif codec == "zstd_dict_block_l19":
        import numpy as np  # noqa: F401
        import zstandard as zstd

        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end_offsets, num_blocks, frames_start, dict_bytes = _load_block_index(
                mm, has_dict_header=True
            )
            dict_obj = zstd.ZstdCompressionDict(dict_bytes) if dict_bytes else None
            dctx = zstd.ZstdDecompressor(dict_data=dict_obj)
            _decode_block_framed_1t(
                mm, end_offsets, num_blocks, frames_start, dctx.decompress
            )
    elif codec == "brotli_block_l6":
        import cramjam
        import numpy as np  # noqa: F401

        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end_offsets, num_blocks, frames_start, _ = _load_block_index(mm)
            _decode_block_framed_1t(
                mm,
                end_offsets,
                num_blocks,
                frames_start,
                cramjam.brotli.decompress,
            )
    elif codec == "xz_whole":
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                _ = lzma.decompress(mv)
            finally:
                mv.release()
    elif codec in ("zstd_whole_l3", "zstd_whole_l19"):
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                _ = dctx.decompress(mv)
            finally:
                mv.release()
    elif codec in ("tokpack_v1", "tokpack_v2"):
        import tokpack

        cleared, pre_mem = _begin_measure()
        shard = tokpack.TpkShard(artifact_path)
        _decode_tokpack_1t(shard)
    else:
        raise ValueError(f"unknown codec for rss worker: {codec}")

    _, peak_alloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    post_mem = _read_proc_mem_mb()
    if post_mem is not None and pre_mem is not None:
        peak_rss_mb = post_mem[1]
        if cleared or post_mem[1] > pre_mem[1]:
            rss_delta_mb = max(0.0, post_mem[1] - pre_mem[0])
        else:
            rss_delta_mb = max(0.0, post_mem[0] - pre_mem[0])
    else:
        peak_rss_mb = _rss_mb_from_rusage()
        rss_delta_mb = peak_rss_mb
    payload = {
        "peak_alloc_mb": round(peak_alloc / 1e6, 3),
        "peak_rss_mb": round(peak_rss_mb, 3),
        "rss_delta_mb": round(rss_delta_mb, 3),
    }
    print(json.dumps(payload))
    return 0


def _measure_memory_subprocess(
    codec: str,
    artifact_path: Path,
    dtype_name: str,
    block_tokens: int,
    raw_bytes: int,
) -> tuple[float, float, float]:
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_rss-worker",
            "--_worker-codec",
            codec,
            "--_worker-artifact",
            str(artifact_path),
            "--dtype",
            dtype_name,
            "--block-tokens",
            str(block_tokens),
            "--_worker-raw-bytes",
            str(raw_bytes),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    return (
        float(info["peak_alloc_mb"]),
        float(info["peak_rss_mb"]),
        float(info["rss_delta_mb"]),
    )


def _build_metrics(
    *,
    codec: str,
    artifact_path: Path,
    raw_bytes: int,
    total_tokens: int,
    raw_utf8_bytes: int | None,
    decode_1t_mb_s: float,
    decode_mt_mb_s: float | None,
    decode_read_all_mb_s: float | None = None,
    seek_p50_ms: float | None,
    seek_p99_ms: float | None,
    sha256_ok: bool,
    dtype_name: str,
    block_tokens: int,
) -> CodecMetrics:
    elem_bytes = 2 if dtype_name == "uint16" else 4
    compressed_bytes = artifact_path.stat().st_size
    pct_of_raw = (compressed_bytes / raw_bytes * 100.0) if raw_bytes > 0 else 0.0
    bytes_per_token = (compressed_bytes / total_tokens) if total_tokens > 0 else 0.0
    bits_per_token = bytes_per_token * 8.0
    bits_per_utf8_byte = (
        (compressed_bytes * 8.0) / raw_utf8_bytes if raw_utf8_bytes else None
    )
    peak_alloc_mb, peak_rss_mb, rss_delta_mb = _measure_memory_subprocess(
        codec, artifact_path, dtype_name, block_tokens, raw_bytes
    )
    return CodecMetrics(
        compressed_bytes=compressed_bytes,
        pct_of_raw=round(pct_of_raw, 2),
        bytes_per_token=round(bytes_per_token, 4),
        bits_per_token=round(bits_per_token, 3),
        bits_per_utf8_byte=round(bits_per_utf8_byte, 3)
        if bits_per_utf8_byte is not None
        else None,
        decode_1t_mb_s=round(decode_1t_mb_s, 1),
        decode_1t_mtok_s=round(decode_1t_mb_s / elem_bytes, 2),
        decode_mt_mb_s=round(decode_mt_mb_s, 1) if decode_mt_mb_s is not None else None,
        decode_read_all_mb_s=round(decode_read_all_mb_s, 1)
        if decode_read_all_mb_s is not None
        else None,
        seek_p50_ms=round(seek_p50_ms, 4) if seek_p50_ms is not None else None,
        seek_p99_ms=round(seek_p99_ms, 4) if seek_p99_ms is not None else None,
        peak_alloc_mb=peak_alloc_mb,
        peak_rss_mb=peak_rss_mb,
        rss_delta_mb=rss_delta_mb,
        sha256_ok=sha256_ok,
    )


def _format_markdown_table(
    codecs: dict[str, CodecMetrics], has_utf8: bool
) -> str:
    headers = [
        "Codec",
        "Size (MB)",
        "% Raw",
        "B/tok",
        "bits/tok",
    ]
    if has_utf8:
        headers.append("bits/UTF8-B")
    headers.extend(
        [
            "1T Dec (MB/s)",
            "1T Dec (M tok/s)",
            "MT Dec (MB/s)",
            "Seek p50 (ms)",
            "Seek p99 (ms)",
            "RSS Δ (MB)",
            "Peak RSS (MB)",
            "SHA-256",
        ]
    )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:" for _ in headers[1:-1]] + ["---"]) + " |",
    ]

    for name, m in codecs.items():
        row = [
            f"`{name}`",
            f"{m.compressed_bytes / 1e6:.2f}",
            f"{m.pct_of_raw:.2f}%",
            f"{m.bytes_per_token:.3f}",
            f"{m.bits_per_token:.2f}",
        ]
        if has_utf8:
            row.append(
                f"{m.bits_per_utf8_byte:.3f}" if m.bits_per_utf8_byte is not None else "N/A"
            )
        row.extend(
            [
                f"{m.decode_1t_mb_s:.1f}" if m.decode_1t_mb_s is not None else "N/A",
                f"{m.decode_1t_mtok_s:.2f}" if m.decode_1t_mtok_s is not None else "N/A",
                f"{m.decode_mt_mb_s:.1f}" if m.decode_mt_mb_s is not None else "N/A",
                f"{m.seek_p50_ms:.4f}" if m.seek_p50_ms is not None else "N/A",
                f"{m.seek_p99_ms:.4f}" if m.seek_p99_ms is not None else "N/A",
                f"{m.rss_delta_mb:.1f}" if m.rss_delta_mb is not None else "N/A",
                f"{m.peak_rss_mb:.1f}" if m.peak_rss_mb is not None else "N/A",
                "PASS" if m.sha256_ok else "FAIL",
            ]
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _benchmark_block_framed(
    *,
    codec: str,
    artifact_path: Path,
    raw_mm: mmap.mmap,
    raw_bytes: int,
    raw_sha256: str,
    total_tokens: int,
    raw_utf8_bytes: int | None,
    dtype_name: str,
    np_dtype: np.dtype,
    elem_bytes: int,
    block_tokens: int,
    seek_window: int,
    seed: int,
    seek_iters: int,
    cpu_count: int,
    make_decompress_fn: Callable[[bytes], Callable[[memoryview], Any]],
    shuffle: bool = False,
    has_dict_header: bool = False,
) -> CodecMetrics:
    with artifact_path.open("rb") as bf, mmap.mmap(
        bf.fileno(), 0, access=mmap.ACCESS_READ
    ) as bmm:
        end_offsets, num_blocks, frames_start, dict_bytes = _load_block_index(
            bmm, has_dict_header=has_dict_header
        )
        dec_1t_fn = make_decompress_fn(dict_bytes)
        sha_ok = _verify_block_framed(
            bmm,
            end_offsets,
            num_blocks,
            frames_start,
            dec_1t_fn,
            raw_sha256,
            elem_bytes=elem_bytes,
            shuffle=shuffle,
        )
        dec_1t = _measure_throughput(
            lambda: _decode_block_framed_1t(
                bmm,
                end_offsets,
                num_blocks,
                frames_start,
                dec_1t_fn,
                elem_bytes=elem_bytes,
                shuffle=shuffle,
            ),
            raw_bytes,
        )
        bmv = memoryview(bmm)
        try:
            mt_workers = max(1, min(cpu_count, num_blocks))
            with ThreadPoolExecutor(max_workers=mt_workers) as pool:
                dec_mt = _measure_throughput(
                    lambda: _decode_block_framed_mt(
                        pool,
                        bmv,
                        end_offsets,
                        num_blocks,
                        frames_start,
                        mt_workers,
                        lambda: make_decompress_fn(dict_bytes),
                        elem_bytes=elem_bytes,
                        shuffle=shuffle,
                    ),
                    raw_bytes,
                )
            seek_p50, seek_p99 = _measure_seeks(
                lambda s, w: _seek_block_framed(
                    bmv,
                    end_offsets,
                    frames_start,
                    dec_1t_fn,
                    block_tokens,
                    elem_bytes,
                    np_dtype,
                    s,
                    w,
                    shuffle=shuffle,
                ),
                raw_mm,
                elem_bytes,
                np_dtype,
                total_tokens,
                seek_window,
                seed,
                seek_iters,
            )
        finally:
            bmv.release()

    return _build_metrics(
        codec=codec,
        artifact_path=artifact_path,
        raw_bytes=raw_bytes,
        total_tokens=total_tokens,
        raw_utf8_bytes=raw_utf8_bytes,
        decode_1t_mb_s=dec_1t,
        decode_mt_mb_s=dec_mt,
        seek_p50_ms=seek_p50,
        seek_p99_ms=seek_p99,
        sha256_ok=sha_ok,
        dtype_name=dtype_name,
        block_tokens=block_tokens,
    )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import cramjam
    import lz4.frame
    import numpy as np
    import zstandard as zstd

    import tokpack

    if args.block_tokens <= 0:
        raise ValueError("--block-tokens must be > 0")
    if args.seek_iters <= 0:
        raise ValueError("--seek-iters must be > 0")
    if args.vocab_size <= 0:
        raise ValueError("--vocab-size must be > 0")
    if args.raw_utf8_bytes is not None and args.raw_utf8_bytes <= 0:
        raise ValueError("--raw-utf8-bytes must be > 0")
    if args.dtype == "uint16" and args.vocab_size > 65536:
        raise ValueError("vocab_size > 65536 requires --dtype uint32")

    np_dtype, elem_bytes, raw_name = _dtype_info(args.dtype)
    cpu_count = os.cpu_count() or 1
    template = (
        HOSTILE_CODEC_ORDER_TEMPLATE if args.include_hostile else CODEC_ORDER_TEMPLATE
    )
    codec_names = [c.format(raw_name=raw_name) for c in template]

    with tempfile.TemporaryDirectory(prefix="tokpack_bench_") as tmp_dir_str:
        work_dir = Path(args.work_dir) if args.work_dir else Path(tmp_dir_str)
        work_dir.mkdir(parents=True, exist_ok=True)

        raw_utf8_bytes = args.raw_utf8_bytes
        if args.raw_text is not None:
            raw_text_path = Path(args.raw_text).resolve()
            if not raw_text_path.exists():
                raise FileNotFoundError(f"raw text file not found: {raw_text_path}")
            if raw_utf8_bytes is None:
                raw_utf8_bytes = raw_text_path.stat().st_size
        else:
            raw_text_path = None
        if args.input is not None:
            raw_path = Path(args.input).resolve()
            if not raw_path.exists():
                raise FileNotFoundError(f"input file not found: {raw_path}")
            raw_bytes = raw_path.stat().st_size
            if raw_bytes == 0:
                raise ValueError(f"input file must not be empty: {raw_path}")
            if raw_bytes % elem_bytes != 0:
                raise ValueError(
                    f"input size {raw_bytes} is not divisible by {elem_bytes} for {args.dtype}"
                )
            total_tokens = raw_bytes // elem_bytes
            raw_sha256 = _sha256_file(raw_path)
            source_desc = str(raw_path)
        elif args.download_fineweb_mb is not None:
            raw_path = work_dir / f"fineweb_{args.dtype}.bin"
            total_tokens, raw_bytes, dl_utf8_bytes, raw_sha256 = _download_fineweb_tokens(
                raw_path,
                target_mb=args.download_fineweb_mb,
                dtype_name=args.dtype,
                vocab_size=args.vocab_size,
            )
            if raw_utf8_bytes is None:
                raw_utf8_bytes = dl_utf8_bytes
            source_desc = f"fineweb10B_gpt2_{args.download_fineweb_mb:g}MiB"
        else:
            raw_path = work_dir / f"synthetic_{args.dtype}.bin"
            total_tokens, raw_bytes, raw_sha256 = _generate_synthetic_zipf(
                raw_path,
                target_mb=args.synthetic_mb,
                dtype_name=args.dtype,
                vocab_size=args.vocab_size,
                seed=args.seed,
            )
            source_desc = f"synthetic_zipf_s1.07_{args.synthetic_mb:g}MiB"

        seek_window = min(args.block_tokens, total_tokens)
        block_bytes = args.block_tokens * elem_bytes

        # Artifact paths
        bitpack_path = work_dir / "shard.bitpack"
        lz4_path = work_dir / "shard.lz4"
        snappy_path = work_dir / "shard.snappy"
        zstd4k_path = work_dir / "shard.zstd4k"
        zstd_l3_path = work_dir / "shard.zst3"
        zstd_l19_path = work_dir / "shard.zst19"
        shuffle_zstd_path = work_dir / "shard.shuffle_zst3"
        zstd_blk_l19_path = work_dir / "shard.zst_blk19"
        zstd_dict_blk_l19_path = work_dir / "shard.zst_dict_blk19"
        brotli_blk_l6_path = work_dir / "shard.br_blk6"
        xz_path = work_dir / "shard.xz"
        tpk_specs = (
            ("tokpack_v1", "rans_order0", work_dir / "shard_v1.tpk"),
            ("tokpack_v2", "bigram_lz", work_dir / "shard_v2.tpk"),
        )
        encode_times_s: dict[str, float] = {}
        zstd_dict_bytes_len: int | None = None
        bit_width = _bit_width_for_vocab(args.vocab_size)

        # Encode all compressed baselines from raw mmap
        with raw_path.open("rb") as rf, mmap.mmap(
            rf.fileno(), 0, access=mmap.ACCESS_READ
        ) as raw_mm:
            raw_mv = memoryview(raw_mm)
            try:
                lz4_path.write_bytes(lz4.frame.compress(raw_mv))
                snappy_path.write_bytes(cramjam.snappy.compress(raw_mv))
                _encode_block_framed(
                    raw_mv,
                    zstd4k_path,
                    args.block_tokens,
                    elem_bytes,
                    zstd.ZstdCompressor(level=3).compress,
                )
                zstd_l3_path.write_bytes(
                    zstd.ZstdCompressor(level=3, threads=-1).compress(raw_mv)
                )
                t0 = time.perf_counter()
                zstd_l19_path.write_bytes(
                    zstd.ZstdCompressor(level=19, threads=-1).compress(raw_mv)
                )
                encode_times_s["zstd_whole_l19"] = time.perf_counter() - t0

                if args.include_hostile:
                    t0 = time.perf_counter()
                    _encode_bitpack(raw_mv, bitpack_path, np_dtype, elem_bytes, bit_width)
                    encode_times_s["bitpack_raw"] = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    _encode_block_framed(
                        raw_mv,
                        shuffle_zstd_path,
                        args.block_tokens,
                        elem_bytes,
                        zstd.ZstdCompressor(level=3).compress,
                        shuffle=True,
                    )
                    encode_times_s["byte_shuffle_zstd_block"] = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    _encode_block_framed(
                        raw_mv,
                        zstd_blk_l19_path,
                        args.block_tokens,
                        elem_bytes,
                        zstd.ZstdCompressor(level=19).compress,
                    )
                    encode_times_s["zstd_block_l19"] = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    dict_bytes = _train_zstd_block_dict(
                        raw_mv,
                        args.block_tokens,
                        elem_bytes,
                        target_dict_bytes=args.zstd_dict_kb * 1024,
                    )
                    zstd_dict_bytes_len = len(dict_bytes)
                    dict_obj = (
                        zstd.ZstdCompressionDict(dict_bytes) if dict_bytes else None
                    )
                    _encode_block_framed(
                        raw_mv,
                        zstd_dict_blk_l19_path,
                        args.block_tokens,
                        elem_bytes,
                        zstd.ZstdCompressor(level=19, dict_data=dict_obj).compress,
                        dict_bytes=dict_bytes,
                        write_dict_header=True,
                    )
                    encode_times_s["zstd_dict_block_l19"] = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    _encode_block_framed(
                        raw_mv,
                        brotli_blk_l6_path,
                        args.block_tokens,
                        elem_bytes,
                        lambda b: cramjam.brotli.compress(b, level=6),
                    )
                    encode_times_s["brotli_block_l6"] = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    xz_path.write_bytes(lzma.compress(raw_mv, preset=6))
                    encode_times_s["xz_whole"] = time.perf_counter() - t0
            finally:
                raw_mv.release()

            for tz_name, tz_codec, tz_path in tpk_specs:
                t0 = time.perf_counter()
                tokpack.encode_bin(
                    raw_path,
                    tz_path,
                    args.dtype,
                    vocab_size=args.vocab_size,
                    block_tokens=args.block_tokens,
                    codec=tz_codec,
                )
                encode_times_s[tz_name] = time.perf_counter() - t0

            results: dict[str, CodecMetrics] = {}

            # 1. raw_u16 / raw_u32
            raw_seek_p50, raw_seek_p99 = _measure_seeks(
                lambda s, w: np.frombuffer(
                    raw_mm[s * elem_bytes : (s + w) * elem_bytes], dtype=np_dtype
                ),
                raw_mm,
                elem_bytes,
                np_dtype,
                total_tokens,
                seek_window,
                args.seed,
                args.seek_iters,
            )
            results[raw_name] = _build_metrics(
                codec=raw_name,
                artifact_path=raw_path,
                raw_bytes=raw_bytes,
                total_tokens=total_tokens,
                raw_utf8_bytes=raw_utf8_bytes,
                decode_1t_mb_s=_measure_throughput(
                    lambda: _decode_raw_1t(raw_mm, raw_bytes, block_bytes), raw_bytes
                ),
                decode_mt_mb_s=None,
                seek_p50_ms=raw_seek_p50,
                seek_p99_ms=raw_seek_p99,
                sha256_ok=(_sha256_file(raw_path) == raw_sha256),
                dtype_name=args.dtype,
                block_tokens=args.block_tokens,
            )

            # 2-3 & 5-6: Non-seekable whole-shard codecs
            whole_specs: list[tuple[str, Path, Callable[[memoryview], Any]]] = [
                ("lz4", lz4_path, lz4.frame.decompress),
                ("snappy", snappy_path, cramjam.snappy.decompress),
                ("zstd_whole_l3", zstd_l3_path, zstd.ZstdDecompressor().decompress),
                ("zstd_whole_l19", zstd_l19_path, zstd.ZstdDecompressor().decompress),
            ]
            if args.include_hostile:
                whole_specs.append(("xz_whole", xz_path, lzma.decompress))
            for cname, cpath, dec_fn in whole_specs:
                with cpath.open("rb") as cf, mmap.mmap(
                    cf.fileno(), 0, access=mmap.ACCESS_READ
                ) as cmm:
                    cmv = memoryview(cmm)
                    try:
                        sha_ok = hashlib.sha256(dec_fn(cmv)).hexdigest() == raw_sha256
                        dec_1t = _measure_throughput(
                            lambda: len(dec_fn(cmv)), raw_bytes
                        )
                    finally:
                        cmv.release()
                results[cname] = _build_metrics(
                    codec=cname,
                    artifact_path=cpath,
                    raw_bytes=raw_bytes,
                    total_tokens=total_tokens,
                    raw_utf8_bytes=raw_utf8_bytes,
                    decode_1t_mb_s=dec_1t,
                    decode_mt_mb_s=None,
                    seek_p50_ms=None,
                    seek_p99_ms=None,
                    sha256_ok=sha_ok,
                    dtype_name=args.dtype,
                    block_tokens=args.block_tokens,
                )

            def _make_zstd_dec(dict_bytes: bytes) -> Callable[[memoryview], Any]:
                dict_obj = zstd.ZstdCompressionDict(dict_bytes) if dict_bytes else None
                return zstd.ZstdDecompressor(dict_data=dict_obj).decompress

            def _make_brotli_dec(_dict_bytes: bytes) -> Callable[[memoryview], Any]:
                return cramjam.brotli.decompress

            block_specs: list[
                tuple[str, Path, Callable[[bytes], Callable[[memoryview], Any]], bool, bool]
            ] = [
                ("zstd_block_4k", zstd4k_path, _make_zstd_dec, False, False),
            ]
            if args.include_hostile:
                block_specs.extend(
                    [
                        ("byte_shuffle_zstd_block", shuffle_zstd_path, _make_zstd_dec, True, False),
                        ("zstd_block_l19", zstd_blk_l19_path, _make_zstd_dec, False, False),
                        ("zstd_dict_block_l19", zstd_dict_blk_l19_path, _make_zstd_dec, False, True),
                        ("brotli_block_l6", brotli_blk_l6_path, _make_brotli_dec, False, False),
                    ]
                )

            for bname, bpath, make_dec_fn, is_shuffle, has_dict in block_specs:
                results[bname] = _benchmark_block_framed(
                    codec=bname,
                    artifact_path=bpath,
                    raw_mm=raw_mm,
                    raw_bytes=raw_bytes,
                    raw_sha256=raw_sha256,
                    total_tokens=total_tokens,
                    raw_utf8_bytes=raw_utf8_bytes,
                    dtype_name=args.dtype,
                    np_dtype=np_dtype,
                    elem_bytes=elem_bytes,
                    block_tokens=args.block_tokens,
                    seek_window=seek_window,
                    seed=args.seed,
                    seek_iters=args.seek_iters,
                    cpu_count=cpu_count,
                    make_decompress_fn=make_dec_fn,
                    shuffle=is_shuffle,
                    has_dict_header=has_dict,
                )

            if args.include_hostile:
                with bitpack_path.open("rb") as bpf, mmap.mmap(
                    bpf.fileno(), 0, access=mmap.ACCESS_READ
                ) as bpmm:
                    bp_sha_ok = _verify_bitpack(bpmm, np_dtype, raw_sha256)
                    bp_dec_1t = _measure_throughput(
                        lambda: _decode_bitpack_1t(bpmm, np_dtype, args.block_tokens),
                        raw_bytes,
                    )
                    bp_seek_p50, bp_seek_p99 = _measure_seeks(
                        lambda s, w: _seek_bitpack(bpmm, np_dtype, bit_width, s, w),
                        raw_mm,
                        elem_bytes,
                        np_dtype,
                        total_tokens,
                        seek_window,
                        args.seed,
                        args.seek_iters,
                    )
                results["bitpack_raw"] = _build_metrics(
                    codec="bitpack_raw",
                    artifact_path=bitpack_path,
                    raw_bytes=raw_bytes,
                    total_tokens=total_tokens,
                    raw_utf8_bytes=raw_utf8_bytes,
                    decode_1t_mb_s=bp_dec_1t,
                    decode_mt_mb_s=None,
                    seek_p50_ms=bp_seek_p50,
                    seek_p99_ms=bp_seek_p99,
                    sha256_ok=bp_sha_ok,
                    dtype_name=args.dtype,
                    block_tokens=args.block_tokens,
                )

                h0_bits = _compute_order0_shannon_bound(
                    raw_mm, np_dtype, elem_bytes, total_tokens
                )
                ideal_bytes_f = (h0_bits * total_tokens) / 8.0
                results["order0_shannon_bound"] = CodecMetrics(
                    compressed_bytes=int(round(ideal_bytes_f)),
                    pct_of_raw=round(
                        (ideal_bytes_f / raw_bytes * 100.0) if raw_bytes > 0 else 0.0,
                        2,
                    ),
                    bytes_per_token=round(
                        (ideal_bytes_f / total_tokens) if total_tokens > 0 else 0.0, 4
                    ),
                    bits_per_token=round(h0_bits, 3),
                    bits_per_utf8_byte=round(
                        (ideal_bytes_f * 8.0) / raw_utf8_bytes, 3
                    )
                    if raw_utf8_bytes
                    else None,
                    decode_1t_mb_s=None,
                    decode_1t_mtok_s=None,
                    decode_mt_mb_s=None,
                    decode_read_all_mb_s=None,
                    seek_p50_ms=None,
                    seek_p99_ms=None,
                    peak_alloc_mb=None,
                    peak_rss_mb=None,
                    rss_delta_mb=None,
                    sha256_ok=True,
                )

            # 7-8. tokpack_v1 (rans_order0) & tokpack_v2 (bigram_lz)
            for tz_name, _tz_codec, tz_path in tpk_specs:
                shard = tokpack.TpkShard(tz_path)
                tsha_ok = _verify_tokpack(shard, raw_sha256)
                tdec_1t = _measure_throughput(
                    lambda s=shard: _decode_tokpack_1t(s), raw_bytes
                )
                mt_workers = max(1, min(cpu_count, shard.num_blocks))
                with ThreadPoolExecutor(max_workers=mt_workers) as pool:
                    tdec_mt = _measure_throughput(
                        lambda p=pool, s=shard, w=mt_workers: _decode_tokpack_mt(
                            p, s, w
                        ),
                        raw_bytes,
                    )
                tdec_read_all = _measure_throughput(
                    lambda s=shard: s.read_all().nbytes, raw_bytes
                )
                tseek_p50, tseek_p99 = _measure_seeks(
                    shard.read_range,
                    raw_mm,
                    elem_bytes,
                    np_dtype,
                    total_tokens,
                    seek_window,
                    args.seed,
                    args.seek_iters,
                )
                results[tz_name] = _build_metrics(
                    codec=tz_name,
                    artifact_path=tz_path,
                    raw_bytes=raw_bytes,
                    total_tokens=total_tokens,
                    raw_utf8_bytes=raw_utf8_bytes,
                    decode_1t_mb_s=tdec_1t,
                    decode_mt_mb_s=tdec_mt,
                    decode_read_all_mb_s=tdec_read_all,
                    seek_p50_ms=tseek_p50,
                    seek_p99_ms=tseek_p99,
                    sha256_ok=tsha_ok,
                    dtype_name=args.dtype,
                    block_tokens=args.block_tokens,
                )

        tpk_model_bytes = {
            tz_name: _read_tpk_model_bytes(tz_path) for tz_name, _, tz_path in tpk_specs
        }
        raw_text_baselines = (
            _benchmark_raw_text_baselines(
                raw_text_path,
                work_dir,
                total_tokens,
                elem_bytes,
                block_tokens=args.block_tokens,
                zstd_dict_kb=args.zstd_dict_kb,
                include_xz=args.include_hostile,
                retokenize_encoding=args.retokenize_encoding,
            )
            if raw_text_path is not None
            else None
        )

    ordered_results = {name: results[name] for name in codec_names}
    encode_mb_s = {
        name: round((raw_bytes / 1e6) / dt, 1) if dt > 0 else 0.0
        for name, dt in encode_times_s.items()
    }
    report = {
        "metadata": {
            "source": source_desc,
            "dtype": args.dtype,
            "vocab_size": args.vocab_size,
            "bitpack_bits": bit_width,
            "block_tokens": args.block_tokens,
            "total_tokens": total_tokens,
            "raw_bytes": raw_bytes,
            "raw_utf8_bytes": raw_utf8_bytes,
            "sha256": raw_sha256,
            "seed": args.seed,
            "seek_iters": args.seek_iters,
            "cpu_count": cpu_count,
            "zstd_dict_kb": args.zstd_dict_kb,
            "zstd_dict_bytes": zstd_dict_bytes_len,
            "tpk_model_bytes": tpk_model_bytes,
            "encode_times_s": {k: round(v, 3) for k, v in encode_times_s.items()},
            "encode_mb_s": encode_mb_s,
        },
        "codecs": {name: asdict(metrics) for name, metrics in ordered_results.items()},
    }
    if raw_text_baselines is not None:
        report["raw_text_baselines"] = raw_text_baselines

    table = _format_markdown_table(
        ordered_results, has_utf8=(raw_utf8_bytes is not None)
    )
    print(
        f"Layer 1 Benchmark — source={source_desc}, dtype={args.dtype}, "
        f"tokens={total_tokens:,}, raw={raw_bytes / 1e6:.2f} MB (1 MB = 10^6 B), "
        f"block_tokens={args.block_tokens}, seeks={args.seek_iters}, cpus={cpu_count}\n"
    )
    print(table)
    read_all_parts = [
        f"{tz_name}={ordered_results[tz_name].decode_read_all_mb_s:.1f} MB/s"
        for tz_name in ("tokpack_v1", "tokpack_v2")
        if ordered_results[tz_name].decode_read_all_mb_s is not None
    ]
    if read_all_parts:
        print(
            f"\nNote: Rayon full-shard read_all() throughput: {', '.join(read_all_parts)} "
            f"(MT Dec column above uses pooled per-block streaming for apples-to-apples comparison)."
        )
    encode_parts = [
        f"{name}={encode_times_s[name]:.2f}s ({encode_mb_s[name]:.1f} MB/s)"
        for name in ("tokpack_v1", "tokpack_v2", "zstd_whole_l19")
        if name in encode_times_s
    ]
    if encode_parts:
        print(f"Note: Encode time (MT): {', '.join(encode_parts)}.")
    model_parts = [f"{k}={v:,} B" for k, v in tpk_model_bytes.items()]
    if zstd_dict_bytes_len is not None:
        model_parts.append(f"zstd_dict={zstd_dict_bytes_len:,} B")
    print(f"Note: Stored model/dict overhead: {', '.join(model_parts)}.")
    if raw_text_baselines is not None:
        print(
            f"\nRaw UTF-8 text compression baselines "
            f"(seekable chunk={raw_text_baselines['utf8_block_bytes']:,} B):"
        )
        print("| Codec | Size (MB) | bits/tok | bits/UTF8-B | Encode (s) | 1T Dec UTF8 (MB/s) | Seekable | SHA-256 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for cname, cm in raw_text_baselines["codecs"].items():
            print(
                f"| `{cname}` | {cm['compressed_bytes'] / 1e6:.2f} | "
                f"{cm['bits_per_token']:.2f} | {cm['bits_per_utf8_byte']:.3f} | "
                f"{cm['encode_s']:.2f} | {cm['decode_1t_utf8_mb_s']:.1f} | "
                f"{'Yes' if cm.get('seekable') else 'No'} | "
                f"{'PASS' if cm['sha256_ok'] else 'FAIL'} |"
            )
        if "retokenize_1t" in raw_text_baselines:
            rt = raw_text_baselines["retokenize_1t"]
            print(
                f"Note: Single-core retokenize ({rt['encoding']}): "
                f"{rt['mtok_s']:.2f} M tok/s ({rt['raw_token_mb_s']:.1f} MB/s raw token equiv)."
            )

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-metric Layer 1 benchmark harness for tokpack."
    )
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--input", type=Path, help="Input raw little-endian .bin token shard")
    src.add_argument(
        "--download-fineweb-mb",
        type=float,
        help="Download pre-tokenized FineWeb GPT-2 uint16 shard bytes from Hugging Face to this size in MiB",
    )
    src.add_argument(
        "--synthetic-mb",
        type=float,
        help="Generate deterministic Zipfian (s=1.07) synthetic shard of this size in MiB",
    )
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        default="uint16",
        help="Token integer width (default: uint16)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=50257,
        help="Vocabulary size (default: 50257)",
    )
    parser.add_argument(
        "--block-tokens",
        type=int,
        default=4096,
        help="Tokens per seekable block (default: 4096)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for synthetic data and seeks (default: 42)",
    )
    parser.add_argument(
        "--seek-iters",
        type=int,
        default=1000,
        help="Number of random-access seek iterations (default: 1000)",
    )
    parser.add_argument(
        "--raw-utf8-bytes",
        type=int,
        default=None,
        help="Optional original UTF-8 text byte count for bits/UTF-8-byte metric",
    )
    parser.add_argument(
        "--raw-text",
        type=Path,
        default=None,
        help="Optional raw UTF-8 text file to benchmark compressed-text baselines",
    )
    parser.add_argument(
        "--retokenize-encoding",
        type=str,
        default=None,
        help="Optional tiktoken encoding name (e.g. o200k_base) to time retokenization of --raw-text",
    )
    parser.add_argument(
        "--zstd-dict-kb",
        type=int,
        default=112,
        help="Target zstd dictionary size in KiB for zstd_dict_block_l19 (default: 112)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional scratch directory for intermediate encoded artifacts",
    )
    parser.add_argument(
        "--include-hostile",
        action="store_true",
        default=False,
        help="Include extra adversarial baselines (Shannon bound, byte-shuffle zstd, zstd l19 block/dict, brotli l6 block, xz whole)",
    )

    # Internal flags for isolated RSS measurement worker
    parser.add_argument("--_rss-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-codec", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-artifact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-raw-bytes", type=int, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if args._rss_worker:
        return args
    if args.input is None and args.download_fineweb_mb is None and args.synthetic_mb is None:
        parser.error("one of --input, --download-fineweb-mb, or --synthetic-mb is required")
    if args.block_tokens <= 0:
        parser.error("--block-tokens must be > 0")
    if args.seek_iters <= 0:
        parser.error("--seek-iters must be > 0")
    if args.vocab_size <= 0:
        parser.error("--vocab-size must be > 0")
    if args.raw_utf8_bytes is not None and args.raw_utf8_bytes <= 0:
        parser.error("--raw-utf8-bytes must be > 0")
    if args.zstd_dict_kb <= 0:
        parser.error("--zstd-dict-kb must be > 0")
    if args.synthetic_mb is not None and args.synthetic_mb <= 0:
        parser.error("--synthetic-mb must be > 0")
    if args.download_fineweb_mb is not None and args.download_fineweb_mb <= 0:
        parser.error("--download-fineweb-mb must be > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args._rss_worker:
        return _run_rss_worker(
            codec=args._worker_codec,
            artifact_path=args._worker_artifact,
            dtype_name=args.dtype,
            block_tokens=args.block_tokens,
            raw_bytes=args._worker_raw_bytes,
        )
    try:
        run_benchmark(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
