#!/usr/bin/env python3
"""Benchmark MultimodalRvqRans (CodecId=3) vs raw, zstd_block (l=3, l=19), and parquet_zstd."""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np

import tokpack

try:
    import zstandard as zstd
except ImportError:
    zstd = None

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None


def gen_audio_rvq(t: int = 100_000, q: int = 8, vocab: int = 2048, dtype=np.uint16) -> np.ndarray:
    rng = np.random.default_rng(12345)
    probs = 1.0 / (np.arange(1, vocab + 1) ** 1.15)
    probs /= probs.sum()
    arr = np.empty((t, q), dtype=dtype)
    # Vectorized generation per codebook
    for c in range(q):
        if c < 2:
            persist = 0.65 if c == 0 else 0.40
            fresh = rng.choice(vocab, size=t, p=probs).astype(dtype)
            keep = rng.random(t) < persist
            col = fresh.copy()
            # Sequential persistence
            last = col[0]
            for i in range(1, t):
                if keep[i]:
                    col[i] = last
                else:
                    last = col[i]
            arr[:, c] = col
        else:
            arr[:, c] = rng.integers(0, vocab, size=t, dtype=dtype)
    return arr


def gen_video_vq(t: int = 2_000, h: int = 16, w: int = 16, vocab: int = 16384) -> np.ndarray:
    rng = np.random.default_rng(67890)
    probs = 1.0 / (np.arange(1, vocab + 1) ** 1.2)
    probs /= probs.sum()
    arr = np.empty((t, h, w), dtype=np.uint32)
    arr[0] = rng.choice(vocab, size=(h, w), p=probs).astype(np.uint32)
    for i in range(1, t):
        keep = rng.random((h, w)) < 0.80
        fresh = rng.choice(vocab, size=(h, w), p=probs).astype(np.uint32)
        arr[i] = np.where(keep, arr[i - 1], fresh)
    return arr


def bench_zstd_block(raw: bytes, block_bytes: int, level: int) -> tuple[int, float, float]:
    cctx = zstd.ZstdCompressor(level=level)
    dctx = zstd.ZstdDecompressor()
    blocks = [cctx.compress(raw[i : i + block_bytes]) for i in range(0, len(raw), block_bytes)]
    total_size = sum(len(b) for b in blocks) + (len(blocks) + 1) * 8

    t0 = time.perf_counter()
    for b in blocks:
        _ = dctx.decompress(b)
    decode_s = time.perf_counter() - t0

    mid = len(blocks) // 2
    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = dctx.decompress(blocks[mid])
    seek_ms = ((time.perf_counter() - t0) / iters) * 1000.0
    return total_size, decode_s, seek_ms


def bench_parquet(arr: np.ndarray, tmp_dir: Path) -> tuple[int, float] | None:
    if pa is None or pq is None:
        return None
    flat = arr.reshape(arr.shape[0], -1)
    table = pa.table({f"c{i}": flat[:, i] for i in range(flat.shape[1])})
    path = tmp_dir / "bench.parquet"
    pq.write_table(table, path, compression="zstd", compression_level=3)
    size = path.stat().st_size
    t0 = time.perf_counter()
    _ = pq.read_table(path)
    decode_s = time.perf_counter() - t0
    return size, decode_s


def run_case(name: str, arr: np.ndarray, vocab_size: int, block_frames: int) -> None:
    raw = arr.tobytes()
    raw_bytes = len(raw)
    total_tokens = arr.size
    frame_bytes = int(np.prod(arr.shape[1:])) * arr.dtype.itemsize
    block_bytes = block_frames * frame_bytes
    expected_sha = hashlib.sha256(raw).hexdigest()

    print(f"\n=== {name} | shape={arr.shape} dtype={arr.dtype} vocab={vocab_size} tokens={total_tokens:,} raw={raw_bytes:,} B ===")
    print(f"{'Format':<22} {'Bytes':>10} {'Bits/Tok':>9} {'Ratio':>7} {'Decode Mtok/s':>14} {'Seek ms':>9} {'SHA256':>8}")
    print(f"{'raw':<22} {raw_bytes:>10,} {(raw_bytes*8/total_tokens):>9.2f} {'1.00x':>7} {'-':>14} {'-':>9} {'OK':>8}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if zstd is not None:
            for lvl in (3, 19):
                sz, dec_s, seek_ms = bench_zstd_block(raw, block_bytes, lvl)
                mtok_s = (total_tokens / 1e6) / dec_s if dec_s > 0 else 0.0
                print(
                    f"{f'zstd_block (l={lvl})':<22} {sz:>10,} {(sz*8/total_tokens):>9.2f} "
                    f"{raw_bytes/sz:>6.2f}x {mtok_s:>14.1f} {seek_ms:>9.3f} {'-':>8}"
                )

        pq_res = bench_parquet(arr, tmp)
        if pq_res is not None:
            sz, dec_s = pq_res
            mtok_s = (total_tokens / 1e6) / dec_s if dec_s > 0 else 0.0
            print(
                f"{'parquet_zstd':<22} {sz:>10,} {(sz*8/total_tokens):>9.2f} "
                f"{raw_bytes/sz:>6.2f}x {mtok_s:>14.1f} {'-':>9} {'-':>8}"
            )

        dst = tmp / "shard.tpk"
        meta = tokpack.encode_multimodal(arr, dst, vocab_size=vocab_size, block_frames=block_frames)
        shard = tokpack.TpkShard(dst)
        ok = shard.verify() and shard.sha256 == expected_sha
        sz = meta["compressed_bytes"]

        # Decode throughput (best of 3)
        best_s = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            out = shard.read_all()
            best_s = min(best_s, time.perf_counter() - t0)
        assert np.array_equal(out.reshape(arr.shape), arr)
        mtok_s = (total_tokens / 1e6) / best_s if best_s > 0 else 0.0

        # O(1) seek latency
        mid_frame = arr.shape[0] // 2
        seek_len = min(32, arr.shape[0] - mid_frame)
        iters = 500
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = shard.read_frames(mid_frame, seek_len)
        seek_ms = ((time.perf_counter() - t0) / iters) * 1000.0

        print(
            f"{'tokpack (CodecId=3)':<22} {sz:>10,} {(sz*8/total_tokens):>9.2f} "
            f"{raw_bytes/sz:>6.2f}x {mtok_s:>14.1f} {seek_ms:>9.3f} {('OK' if ok else 'FAIL'):>8}"
        )


def main() -> None:
    audio_u16 = gen_audio_rvq(100_000, 8, 2048, np.uint16)
    run_case("Audio RVQ (uint16)", audio_u16, 2048, 256)

    audio_u32 = audio_u16.astype(np.uint32)
    run_case("Audio RVQ (uint32)", audio_u32, 2048, 256)

    video_u32 = gen_video_vq(2_000, 16, 16, 16384)
    run_case("Video VQ (uint32)", video_u32, 16384, 32)


if __name__ == "__main__":
    main()
