#!/usr/bin/env python3
"""Bandwidth-throttled remote HTTP Range streaming crossover benchmark."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mmap
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

import numpy as np
import zstandard as zstd

import tokpack
from tokpack.remote import _HttpRangeClient

_CHUNK_BYTES = 32 * 1024
_RANGE_EXACT_RE = re.compile(r"^bytes=(\d+)-(\d+)$")
_RANGE_SUFFIX_RE = re.compile(r"^bytes=-(\d+)$")


def _dtype_info(dtype_name: str) -> tuple[np.dtype[Any], int]:
    if dtype_name == "uint16":
        return np.dtype("<u2"), 2
    if dtype_name == "uint32":
        return np.dtype("<u4"), 4
    raise ValueError(f"unsupported dtype: {dtype_name!r}")


def _generate_synthetic_zipf(
    dst_path: Path,
    target_mb: float,
    dtype_name: str,
    vocab_size: int,
    seed: int = 42,
) -> tuple[int, int]:
    """Generate a deterministic Zipfian (s=1.07) little-endian token shard."""
    if target_mb <= 0:
        raise ValueError(f"--synthetic-mb must be > 0, got {target_mb}")
    if vocab_size <= 0:
        raise ValueError(f"--vocab-size must be > 0, got {vocab_size}")
    if dtype_name == "uint16" and vocab_size > 65536:
        raise ValueError("--vocab-size > 65536 requires --dtype uint32")

    np_dtype, elem_bytes = _dtype_info(dtype_name)
    target_bytes = max(elem_bytes, int(round(target_mb * 1_000_000)))
    total_tokens = max(1, target_bytes // elem_bytes)

    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    weights = ranks ** (-1.07)
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0

    rng = np.random.default_rng(seed)
    chunk_tokens = 4_194_304
    remaining = total_tokens
    with dst_path.open("wb") as f:
        while remaining > 0:
            n = min(remaining, chunk_tokens)
            u = rng.random(n)
            tokens = np.searchsorted(cdf, u, side="right").astype(np_dtype)
            f.write(tokens.tobytes())
            remaining -= n

    return total_tokens, total_tokens * elem_bytes


def _encode_zstd_block(
    bin_path: Path,
    dst_path: Path,
    block_tokens: int,
    elem_bytes: int,
    level: int = 3,
) -> int:
    """Encode raw token shard into seekable zstd frames with an 8-byte offset footer."""
    cctx = zstd.ZstdCompressor(level=level)
    block_bytes = block_tokens * elem_bytes
    end_offsets: list[int] = []
    cursor = 0

    with bin_path.open("rb") as src, mmap.mmap(
        src.fileno(), 0, access=mmap.ACCESS_READ
    ) as mm:
        mv = memoryview(mm)
        total_bytes = len(mm)
        try:
            with dst_path.open("wb") as dst:
                for start in range(0, total_bytes, block_bytes):
                    end = min(total_bytes, start + block_bytes)
                    frame = cctx.compress(mv[start:end])
                    dst.write(frame)
                    cursor += len(frame)
                    end_offsets.append(cursor)
                dst.write(np.asarray(end_offsets, dtype="<u8").tobytes())
                dst.write(len(end_offsets).to_bytes(8, "little"))
        finally:
            mv.release()

    return dst_path.stat().st_size


class _TokenBucket:
    """Thread-safe byte pacer enforcing a strict link bandwidth cap per chunk."""

    def __init__(self, rate_bytes_per_s: float) -> None:
        self._rate = rate_bytes_per_s
        self._next_t = time.perf_counter()
        self._lock = threading.Lock()

    def set_rate(self, rate_bytes_per_s: float) -> None:
        with self._lock:
            self._rate = rate_bytes_per_s
            self._next_t = time.perf_counter()

    def consume(self, nbytes: int) -> None:
        if self._rate <= 0 or nbytes <= 0:
            return
        with self._lock:
            now = time.perf_counter()
            base = now if now > self._next_t else self._next_t
            target = base + (nbytes / self._rate)
            self._next_t = target
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)


class _ThrottledRangeServer:
    """Keep-Alive HTTP/1.1 Range server with per-32 KiB chunk bandwidth cap."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files
        self.bucket = _TokenBucket(0.0)
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                name = self.path.split("?", 1)[0].lstrip("/")
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                file_len = file_path.stat().st_size
                range_hdr = self.headers.get("Range")
                if range_hdr is None:
                    start, end = 0, file_len - 1
                    status = 200
                else:
                    m_exact = _RANGE_EXACT_RE.match(range_hdr.strip())
                    m_suffix = _RANGE_SUFFIX_RE.match(range_hdr.strip())
                    if m_exact is not None:
                        start = int(m_exact.group(1))
                        end = min(int(m_exact.group(2)), file_len - 1)
                    elif m_suffix is not None:
                        suffix_len = int(m_suffix.group(1))
                        start = max(0, file_len - suffix_len)
                        end = file_len - 1
                    else:
                        self.send_response(400)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if file_len == 0 or start >= file_len or start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_len}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status = 206

                length = end - start + 1
                self.send_response(status)
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

                with file_path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        to_read = min(_CHUNK_BYTES, remaining)
                        chunk = f.read(to_read)
                        if not chunk:
                            break
                        parent.bucket.consume(len(chunk))
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def set_bandwidth_mbps(self, mbps: float) -> None:
        self.bucket.set_rate(mbps * 1_000_000.0)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> _ThrottledRangeServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class _RemoteZstdBlockReader:
    """Coalesced HTTP Range reader for seekable 4K-token zstd block shards."""

    def __init__(self, url: str, block_tokens: int, np_dtype: np.dtype[Any]) -> None:
        self._client = _HttpRangeClient(url, timeout=30.0)
        self._block_tokens = block_tokens
        self._np_dtype = np_dtype
        self._dctx = zstd.ZstdDecompressor()

        tail, file_len = self._client.fetch_suffix(65_536)
        num_blocks = int.from_bytes(tail[-8:], "little")
        footer_bytes = num_blocks * 8
        footer_offset = file_len - 8 - footer_bytes
        tail_start = file_len - len(tail)
        if footer_offset >= tail_start:
            rel = footer_offset - tail_start
            table_bytes = tail[rel : len(tail) - 8]
        else:
            table_bytes = self._client.fetch_range(footer_offset, file_len - 9)
        self._end_offsets = np.frombuffer(table_bytes, dtype="<u8")
        self._num_blocks = num_blocks

    def stats(self) -> tuple[int, int]:
        return self._client.requests, self._client.bytes_fetched

    def read_range(self, start: int, length: int) -> np.ndarray:
        b0 = start // self._block_tokens
        b1 = (start + length - 1) // self._block_tokens
        byte_start = 0 if b0 == 0 else int(self._end_offsets[b0 - 1])
        byte_end_excl = int(self._end_offsets[b1])
        payload = self._client.fetch_range(byte_start, byte_end_excl - 1)

        mv = memoryview(payload)
        try:
            if b0 == b1:
                raw = self._dctx.decompress(mv)
                arr = np.frombuffer(raw, dtype=self._np_dtype)
                rel = start - b0 * self._block_tokens
                return np.array(arr[rel : rel + length], copy=True)

            out = np.empty(length, dtype=self._np_dtype)
            pos = 0
            for b in range(b0, b1 + 1):
                bs = 0 if b == 0 else int(self._end_offsets[b - 1])
                be = int(self._end_offsets[b])
                raw = self._dctx.decompress(mv[bs - byte_start : be - byte_start])
                blk = np.frombuffer(raw, dtype=self._np_dtype)
                blk_tok_start = b * self._block_tokens
                s = max(0, start - blk_tok_start)
                e = min(len(blk), start + length - blk_tok_start)
                cnt = e - s
                out[pos : pos + cnt] = blk[s:e]
                pos += cnt
            return out
        finally:
            mv.release()

    def close(self) -> None:
        self._client.close()


def _verify_windows(
    outputs: list[np.ndarray],
    windows: np.ndarray,
    window_tokens: int,
    ref_mm: np.memmap[Any, Any],
) -> bool:
    for arr, start_u64 in zip(outputs, windows, strict=True):
        start = int(start_u64)
        if not np.array_equal(arr, ref_mm[start : start + window_tokens]):
            return False
    return True


def _bench_raw_http(
    url: str,
    windows: np.ndarray,
    window_tokens: int,
    np_dtype: np.dtype[Any],
    ref_mm: np.memmap[Any, Any],
) -> dict[str, Any]:
    elem_bytes = np_dtype.itemsize
    client = _HttpRangeClient(url, timeout=30.0)
    try:
        req0, bytes0 = client.requests, client.bytes_fetched
        outputs: list[np.ndarray] = []
        t0 = time.perf_counter()
        for start_u64 in windows:
            start = int(start_u64)
            b_start = start * elem_bytes
            b_end = (start + window_tokens) * elem_bytes - 1
            raw = client.fetch_range(b_start, b_end)
            outputs.append(np.frombuffer(raw, dtype=np_dtype))
        wall_s = time.perf_counter() - t0
        reqs = client.requests - req0
        fetched = client.bytes_fetched - bytes0
    finally:
        client.close()

    return {
        "format": "raw_http_range",
        "bytes_fetched": fetched,
        "requests": reqs,
        "wall_s": wall_s,
        "mtok_s": (len(windows) * window_tokens / wall_s) / 1e6,
        "exact": _verify_windows(outputs, windows, window_tokens, ref_mm),
    }


def _bench_zstd_http(
    url: str,
    windows: np.ndarray,
    window_tokens: int,
    block_tokens: int,
    np_dtype: np.dtype[Any],
    ref_mm: np.memmap[Any, Any],
) -> dict[str, Any]:
    reader = _RemoteZstdBlockReader(url, block_tokens=block_tokens, np_dtype=np_dtype)
    try:
        req0, bytes0 = reader.stats()
        outputs: list[np.ndarray] = []
        t0 = time.perf_counter()
        for start_u64 in windows:
            outputs.append(reader.read_range(int(start_u64), window_tokens))
        wall_s = time.perf_counter() - t0
        req1, bytes1 = reader.stats()
    finally:
        reader.close()

    return {
        "format": "zstd_block_4k_http_range",
        "bytes_fetched": bytes1 - bytes0,
        "requests": req1 - req0,
        "wall_s": wall_s,
        "mtok_s": (len(windows) * window_tokens / wall_s) / 1e6,
        "exact": _verify_windows(outputs, windows, window_tokens, ref_mm),
    }


def _bench_tokpack_remote(
    url: str,
    windows: np.ndarray,
    window_tokens: int,
    ref_mm: np.memmap[Any, Any],
) -> dict[str, Any]:
    with tokpack.open_remote(url, cache_blocks=0) as remote:
        s0 = remote.stats
        outputs: list[np.ndarray] = []
        t0 = time.perf_counter()
        for start_u64 in windows:
            outputs.append(remote.read_range(int(start_u64), window_tokens))
        wall_s = time.perf_counter() - t0
        s1 = remote.stats

    return {
        "format": "tokpack_remote",
        "bytes_fetched": s1.bytes_fetched - s0.bytes_fetched,
        "requests": s1.requests - s0.requests,
        "wall_s": wall_s,
        "mtok_s": (len(windows) * window_tokens / wall_s) / 1e6,
        "exact": _verify_windows(outputs, windows, window_tokens, ref_mm),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark coalesced HTTP Range streaming across bandwidth caps."
    )
    parser.add_argument("--input", type=Path, default=None, help="Input raw .bin shard.")
    parser.add_argument(
        "--synthetic-mb",
        type=float,
        default=None,
        help="Fallback synthetic Zipf shard size in MB when --input is omitted.",
    )
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        default="uint32",
        help="Token dtype (default: uint32).",
    )
    parser.add_argument(
        "--vocab-size", type=int, default=200019, help="Vocabulary size."
    )
    parser.add_argument(
        "--block-tokens", type=int, default=4096, help="Tokens per compressed block."
    )
    parser.add_argument(
        "--window-tokens", type=int, default=2048, help="Random window length."
    )
    parser.add_argument(
        "--windows", type=int, default=200, help="Number of random windows per trial."
    )
    parser.add_argument(
        "--bandwidth-mbps",
        type=float,
        nargs="+",
        default=[50.0, 100.0, 250.0],
        help="Simulated link bandwidth caps in MB/s (1e6 B/s).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for windows.")
    args = parser.parse_args()

    np_dtype, elem_bytes = _dtype_info(args.dtype)
    if args.dtype == "uint16" and args.vocab_size > 65536:
        raise ValueError("--vocab-size > 65536 requires --dtype uint32")

    synthetic_mb = (
        64.0 if args.input is None and args.synthetic_mb is None else args.synthetic_mb
    )

    with tempfile.TemporaryDirectory(prefix="tokpack_bench_remote_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if args.input is not None:
            bin_path = args.input.resolve()
            if not bin_path.is_file():
                raise FileNotFoundError(f"input shard not found: {bin_path}")
            raw_bytes = bin_path.stat().st_size
            if raw_bytes == 0 or raw_bytes % elem_bytes != 0:
                raise ValueError(
                    f"input size {raw_bytes} must be a non-zero multiple of {elem_bytes}"
                )
            total_tokens = raw_bytes // elem_bytes
        else:
            assert synthetic_mb is not None
            bin_path = tmp_dir / "synthetic.bin"
            total_tokens, raw_bytes = _generate_synthetic_zipf(
                bin_path, synthetic_mb, args.dtype, args.vocab_size, seed=args.seed
            )

        if total_tokens <= args.window_tokens:
            raise ValueError(
                f"shard has {total_tokens} tokens, must exceed --window-tokens {args.window_tokens}"
            )

        tpk_path = tmp_dir / "shard.tpk"
        tokpack.encode_bin(
            bin_path,
            tpk_path,
            dtype=args.dtype,
            vocab_size=args.vocab_size,
            block_tokens=args.block_tokens,
            codec="bigram_lz",
        )
        zstd_path = tmp_dir / "shard.zstblk"
        zstd_bytes = _encode_zstd_block(
            bin_path, zstd_path, block_tokens=args.block_tokens, elem_bytes=elem_bytes, level=3
        )
        tpk_bytes = tpk_path.stat().st_size

        rng = np.random.default_rng(args.seed)
        windows = rng.integers(
            0, total_tokens - args.window_tokens + 1, size=args.windows, dtype=np.uint64
        )
        ref_mm = np.memmap(bin_path, dtype=np_dtype, mode="r")

        print(
            f"Remote Range Benchmark: tokens={total_tokens:,}, dtype={args.dtype}, "
            f"block_tokens={args.block_tokens}, window_tokens={args.window_tokens}, "
            f"windows={args.windows}, cache_blocks=0"
        )
        print(
            f"Shard sizes: raw={raw_bytes / 1e6:.2f} MB (100.0%), "
            f"zstd_block_4k={zstd_bytes / 1e6:.2f} MB ({100.0 * zstd_bytes / raw_bytes:.1f}%), "
            f"tokpack={tpk_bytes / 1e6:.2f} MB ({100.0 * tpk_bytes / raw_bytes:.1f}%)"
        )

        with _ThrottledRangeServer(
            {"raw.bin": bin_path, "shard.zstblk": zstd_path, "shard.tpk": tpk_path}
        ) as srv:
            raw_url = f"{srv.base_url}/raw.bin"
            zstd_url = f"{srv.base_url}/shard.zstblk"
            tpk_url = f"{srv.base_url}/shard.tpk"

            for mbps in args.bandwidth_mbps:
                srv.set_bandwidth_mbps(mbps)
                r_raw = _bench_raw_http(
                    raw_url, windows, args.window_tokens, np_dtype, ref_mm
                )
                srv.set_bandwidth_mbps(mbps)
                r_zstd = _bench_zstd_http(
                    zstd_url,
                    windows,
                    args.window_tokens,
                    args.block_tokens,
                    np_dtype,
                    ref_mm,
                )
                srv.set_bandwidth_mbps(mbps)
                r_tpk = _bench_tokpack_remote(
                    tpk_url, windows, args.window_tokens, ref_mm
                )

                rows = [r_raw, r_zstd, r_tpk]
                raw_wall = r_raw["wall_s"]
                print(f"\n### Bandwidth Cap: {mbps:g} MB/s\n")
                print(
                    "| Format | Bytes Fetched (MB) | HTTP Reqs | Wall (s) | Throughput (M tok/s) | vs Raw HTTP (x) | Exact |"
                )
                print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
                for row in rows:
                    speedup = raw_wall / row["wall_s"]
                    exact_str = "PASS" if row["exact"] else "FAIL"
                    print(
                        f"| `{row['format']}` | {row['bytes_fetched'] / 1e6:.3f} | "
                        f"{row['requests']} | {row['wall_s']:.4f} | {row['mtok_s']:.3f} | "
                        f"{speedup:.2f}x | {exact_str} |"
                    )
                    if not row["exact"]:
                        raise RuntimeError(f"bit-exact mismatch in {row['format']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
