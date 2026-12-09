#!/usr/bin/env python3
"""5-metric Layer 1 benchmark harness for tokzip vs raw, lz4, snappy, and zstd baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    import tokzip
    import zstandard as zstd

CODEC_ORDER_TEMPLATE = (
    "{raw_name}",
    "lz4",
    "snappy",
    "zstd_block_4k",
    "zstd_whole_l3",
    "zstd_whole_l19",
    "tokzip_v1",
    "tokzip_v2",
)


@dataclass
class CodecMetrics:
    compressed_bytes: int
    pct_of_raw: float
    bytes_per_token: float
    bits_per_token: float
    bits_per_utf8_byte: float | None
    decode_1t_mb_s: float
    decode_mt_mb_s: float | None
    decode_read_all_mb_s: float | None
    seek_p50_ms: float | None
    seek_p99_ms: float | None
    peak_alloc_mb: float
    peak_rss_mb: float
    rss_delta_mb: float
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


def _load_zstd_block_index(mm: mmap.mmap) -> tuple[np.ndarray, int]:
    """Parse [frames][end_offsets: num_blocks * u64][num_blocks: u64] footer."""
    import numpy as np

    file_size = len(mm)
    if file_size < 8:
        raise ValueError("corrupt zstd_block_4k file: missing trailer")
    num_blocks = int.from_bytes(mm[file_size - 8 : file_size], "little")
    index_start = file_size - 8 - num_blocks * 8
    if index_start < 0:
        raise ValueError("corrupt zstd_block_4k file: truncated index")
    end_offsets = np.frombuffer(mm[index_start : file_size - 8], dtype="<u8")
    return end_offsets, num_blocks


def _encode_zstd_block_4k(
    raw_mv: memoryview,
    dst_path: Path,
    block_tokens: int,
    elem_bytes: int,
) -> int:
    import numpy as np
    import zstandard as zstd

    total_bytes = len(raw_mv)
    block_bytes = block_tokens * elem_bytes
    cctx = zstd.ZstdCompressor(level=3)
    end_offsets: list[int] = []
    cursor = 0

    with dst_path.open("wb") as f:
        for start in range(0, total_bytes, block_bytes):
            end = min(total_bytes, start + block_bytes)
            frame = cctx.compress(raw_mv[start:end])
            f.write(frame)
            cursor += len(frame)
            end_offsets.append(cursor)
        index_arr = np.asarray(end_offsets, dtype="<u8")
        f.write(index_arr.tobytes())
        f.write(len(end_offsets).to_bytes(8, "little"))

    return dst_path.stat().st_size


def _decode_zstd_block_1t(mm: mmap.mmap, end_offsets: np.ndarray, num_blocks: int) -> int:
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    mv = memoryview(mm)
    total = 0
    prev = 0
    try:
        for i in range(num_blocks):
            end = int(end_offsets[i])
            out = dctx.decompress(mv[prev:end])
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


def _decode_zstd_block_mt(
    pool: ThreadPoolExecutor,
    mv: memoryview,
    end_offsets: np.ndarray,
    num_blocks: int,
    workers: int,
) -> int:
    import zstandard as zstd

    def _worker(start_b: int, end_b: int) -> int:
        dctx = zstd.ZstdDecompressor()
        local_total = 0
        prev = 0 if start_b == 0 else int(end_offsets[start_b - 1])
        for b in range(start_b, end_b):
            end = int(end_offsets[b])
            out = dctx.decompress(mv[prev:end])
            local_total += len(out)
            prev = end
        return local_total

    return _decode_blocks_mt(pool, num_blocks, workers, _worker)


def _decode_tokzip_mt(
    pool: ThreadPoolExecutor,
    shard: tokzip.TzpShard,
    workers: int,
) -> int:
    def _worker(start_b: int, end_b: int) -> int:
        local_total = 0
        for b in range(start_b, end_b):
            local_total += shard.read_block(b).nbytes
        return local_total

    return _decode_blocks_mt(pool, shard.num_blocks, workers, _worker)


def _verify_zstd_block(mm: mmap.mmap, end_offsets: np.ndarray, num_blocks: int, expected_sha256: str) -> bool:
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    mv = memoryview(mm)
    h = hashlib.sha256()
    prev = 0
    try:
        for i in range(num_blocks):
            end = int(end_offsets[i])
            h.update(dctx.decompress(mv[prev:end]))
            prev = end
    finally:
        mv.release()
    return h.hexdigest() == expected_sha256


def _seek_zstd_block(
    mv: memoryview,
    end_offsets: np.ndarray,
    dctx: zstd.ZstdDecompressor,
    block_tokens: int,
    elem_bytes: int,
    np_dtype: np.dtype,
    start: int,
    length: int,
) -> np.ndarray:
    import numpy as np

    if length == 0:
        return np.empty(0, dtype=np_dtype)
    first_b = start // block_tokens
    last_b = (start + length - 1) // block_tokens
    chunks: list[bytes] = []
    prev = 0 if first_b == 0 else int(end_offsets[first_b - 1])
    for b in range(first_b, last_b + 1):
        end = int(end_offsets[b])
        chunks.append(dctx.decompress(mv[prev:end]))
        prev = end
    joined = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    offset_bytes = (start - first_b * block_tokens) * elem_bytes
    window_bytes = joined[offset_bytes : offset_bytes + length * elem_bytes]
    return np.frombuffer(window_bytes, dtype=np_dtype)


def _decode_raw_1t(mm: mmap.mmap, total_bytes: int, block_bytes: int) -> int:
    total = 0
    for start in range(0, total_bytes, block_bytes):
        end = min(total_bytes, start + block_bytes)
        buf = mm[start:end]
        total += len(buf)
    return total


def _decode_tokzip_1t(shard: tokzip.TzpShard) -> int:
    total = 0
    for i in range(shard.num_blocks):
        arr = shard.read_block(i)
        total += arr.nbytes
    return total


def _verify_tokzip(shard: tokzip.TzpShard, expected_sha256: str) -> bool:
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
    elif codec == "zstd_block_4k":
        import numpy as np  # noqa: F401
        import zstandard as zstd  # noqa: F401

        cleared, pre_mem = _begin_measure()
        with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end_offsets, num_blocks = _load_zstd_block_index(mm)
            _decode_zstd_block_1t(mm, end_offsets, num_blocks)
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
    elif codec in ("tokzip_v1", "tokzip_v2"):
        import tokzip

        cleared, pre_mem = _begin_measure()
        shard = tokzip.TzpShard(artifact_path)
        _decode_tokzip_1t(shard)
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
                f"{m.decode_1t_mb_s:.1f}",
                f"{m.decode_mt_mb_s:.1f}" if m.decode_mt_mb_s is not None else "N/A",
                f"{m.seek_p50_ms:.4f}" if m.seek_p50_ms is not None else "N/A",
                f"{m.seek_p99_ms:.4f}" if m.seek_p99_ms is not None else "N/A",
                f"{m.rss_delta_mb:.1f}",
                f"{m.peak_rss_mb:.1f}",
                "PASS" if m.sha256_ok else "FAIL",
            ]
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import cramjam
    import lz4.frame
    import numpy as np
    import zstandard as zstd

    import tokzip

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
    codec_names = [c.format(raw_name=raw_name) for c in CODEC_ORDER_TEMPLATE]

    with tempfile.TemporaryDirectory(prefix="tokzip_bench_") as tmp_dir_str:
        work_dir = Path(args.work_dir) if args.work_dir else Path(tmp_dir_str)
        work_dir.mkdir(parents=True, exist_ok=True)

        raw_utf8_bytes = args.raw_utf8_bytes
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
        lz4_path = work_dir / "shard.lz4"
        snappy_path = work_dir / "shard.snappy"
        zstd4k_path = work_dir / "shard.zstd4k"
        zstd_l3_path = work_dir / "shard.zst3"
        zstd_l19_path = work_dir / "shard.zst19"
        tzp_specs = (
            ("tokzip_v1", "rans_order0", work_dir / "shard_v1.tzp"),
            ("tokzip_v2", "bigram_lz", work_dir / "shard_v2.tzp"),
        )
        encode_times_s: dict[str, float] = {}

        # Encode all compressed baselines from raw mmap
        with raw_path.open("rb") as rf, mmap.mmap(
            rf.fileno(), 0, access=mmap.ACCESS_READ
        ) as raw_mm:
            raw_mv = memoryview(raw_mm)
            try:
                lz4_path.write_bytes(lz4.frame.compress(raw_mv))
                snappy_path.write_bytes(cramjam.snappy.compress(raw_mv))
                _encode_zstd_block_4k(
                    raw_mv, zstd4k_path, args.block_tokens, elem_bytes
                )
                zstd_l3_path.write_bytes(
                    zstd.ZstdCompressor(level=3, threads=-1).compress(raw_mv)
                )
                t0 = time.perf_counter()
                zstd_l19_path.write_bytes(
                    zstd.ZstdCompressor(level=19, threads=-1).compress(raw_mv)
                )
                encode_times_s["zstd_whole_l19"] = time.perf_counter() - t0
            finally:
                raw_mv.release()

            for tz_name, tz_codec, tz_path in tzp_specs:
                t0 = time.perf_counter()
                tokzip.encode_bin(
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

            # 4. zstd_block_4k (block-seekable, matched block_tokens)
            with zstd4k_path.open("rb") as zf, mmap.mmap(
                zf.fileno(), 0, access=mmap.ACCESS_READ
            ) as zmm:
                end_offsets, num_blocks = _load_zstd_block_index(zmm)
                zsha_ok = _verify_zstd_block(zmm, end_offsets, num_blocks, raw_sha256)
                zdec_1t = _measure_throughput(
                    lambda: _decode_zstd_block_1t(zmm, end_offsets, num_blocks),
                    raw_bytes,
                )
                zmv = memoryview(zmm)
                zdctx = zstd.ZstdDecompressor()
                try:
                    mt_workers = max(1, min(cpu_count, num_blocks))
                    with ThreadPoolExecutor(max_workers=mt_workers) as pool:
                        zdec_mt = _measure_throughput(
                            lambda: _decode_zstd_block_mt(
                                pool, zmv, end_offsets, num_blocks, mt_workers
                            ),
                            raw_bytes,
                        )
                    zseek_p50, zseek_p99 = _measure_seeks(
                        lambda s, w: _seek_zstd_block(
                            zmv,
                            end_offsets,
                            zdctx,
                            args.block_tokens,
                            elem_bytes,
                            np_dtype,
                            s,
                            w,
                        ),
                        raw_mm,
                        elem_bytes,
                        np_dtype,
                        total_tokens,
                        seek_window,
                        args.seed,
                        args.seek_iters,
                    )
                finally:
                    zmv.release()

            results["zstd_block_4k"] = _build_metrics(
                codec="zstd_block_4k",
                artifact_path=zstd4k_path,
                raw_bytes=raw_bytes,
                total_tokens=total_tokens,
                raw_utf8_bytes=raw_utf8_bytes,
                decode_1t_mb_s=zdec_1t,
                decode_mt_mb_s=zdec_mt,
                seek_p50_ms=zseek_p50,
                seek_p99_ms=zseek_p99,
                sha256_ok=zsha_ok,
                dtype_name=args.dtype,
                block_tokens=args.block_tokens,
            )

            # 7-8. tokzip_v1 (rans_order0) & tokzip_v2 (bigram_lz)
            for tz_name, _tz_codec, tz_path in tzp_specs:
                shard = tokzip.TzpShard(tz_path)
                tsha_ok = _verify_tokzip(shard, raw_sha256)
                tdec_1t = _measure_throughput(
                    lambda s=shard: _decode_tokzip_1t(s), raw_bytes
                )
                mt_workers = max(1, min(cpu_count, shard.num_blocks))
                with ThreadPoolExecutor(max_workers=mt_workers) as pool:
                    tdec_mt = _measure_throughput(
                        lambda p=pool, s=shard, w=mt_workers: _decode_tokzip_mt(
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
            "block_tokens": args.block_tokens,
            "total_tokens": total_tokens,
            "raw_bytes": raw_bytes,
            "raw_utf8_bytes": raw_utf8_bytes,
            "sha256": raw_sha256,
            "seed": args.seed,
            "seek_iters": args.seek_iters,
            "cpu_count": cpu_count,
            "encode_times_s": {k: round(v, 3) for k, v in encode_times_s.items()},
            "encode_mb_s": encode_mb_s,
        },
        "codecs": {name: asdict(metrics) for name, metrics in ordered_results.items()},
    }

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
        for tz_name in ("tokzip_v1", "tokzip_v2")
        if ordered_results[tz_name].decode_read_all_mb_s is not None
    ]
    if read_all_parts:
        print(
            f"\nNote: Rayon full-shard read_all() throughput: {', '.join(read_all_parts)} "
            f"(MT Dec column above uses pooled per-block streaming for apples-to-apples comparison)."
        )
    encode_parts = [
        f"{name}={encode_times_s[name]:.2f}s ({encode_mb_s[name]:.1f} MB/s)"
        for name in ("tokzip_v1", "tokzip_v2", "zstd_whole_l19")
        if name in encode_times_s
    ]
    if encode_parts:
        print(f"Note: Encode time (MT): {', '.join(encode_parts)}.")

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-metric Layer 1 benchmark harness for tokzip."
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
