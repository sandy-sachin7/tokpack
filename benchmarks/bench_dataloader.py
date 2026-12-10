#!/usr/bin/env python3
"""Benchmark PyTorch DataLoader and nanoGPT get_batch throughput for tokpack vs raw memmap and seekable zstd."""

from __future__ import annotations

import argparse
import json
import mmap
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import tokpack
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import zstandard as zstd

    _HAS_ZSTD = True
except ImportError:
    zstd = None  # type: ignore[assignment]
    _HAS_ZSTD = False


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
    """Encode raw token shard into seekable zstd frames with an 8-byte offset footer index."""
    assert zstd is not None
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


class RawMemmapDataset(Dataset[torch.Tensor]):
    """Fork/spawn-safe PyTorch Dataset backed by np.memmap over a raw .bin shard."""

    def __init__(
        self,
        bin_path: str | os.PathLike[str],
        total_tokens: int,
        seq_len: int,
        dtype_name: str,
    ) -> None:
        self._path = os.fspath(bin_path)
        self._total_tokens = total_tokens
        self._seq_len = seq_len
        self._dtype_name = dtype_name
        self._np_dtype, _ = _dtype_info(dtype_name)
        self._num_samples = total_tokens // seq_len
        self._mm: np.memmap | None = None
        self._pid = -1

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_mm"] = None
        state["_pid"] = -1
        return state

    def _get_mm(self) -> np.memmap:
        pid = os.getpid()
        if pid != self._pid or self._mm is None:
            self._mm = np.memmap(self._path, dtype=self._np_dtype, mode="r")
            self._pid = pid
        return self._mm

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self._num_samples
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(f"index {idx} out of range [0, {self._num_samples})")
        start = idx * self._seq_len
        mm = self._get_mm()
        return torch.from_numpy(mm[start : start + self._seq_len].astype(np.int64))


class ZstdBlockDataset(Dataset[torch.Tensor]):
    """Fork/spawn-safe PyTorch Dataset backed by seekable block-framed zstd."""

    def __init__(
        self,
        zstd_path: str | os.PathLike[str],
        total_tokens: int,
        block_tokens: int,
        seq_len: int,
        dtype_name: str,
    ) -> None:
        if not _HAS_ZSTD:
            raise RuntimeError("zstandard is required for ZstdBlockDataset")
        self._path = os.fspath(zstd_path)
        self._total_tokens = total_tokens
        self._block_tokens = block_tokens
        self._seq_len = seq_len
        self._dtype_name = dtype_name
        self._np_dtype, _ = _dtype_info(dtype_name)
        self._num_samples = total_tokens // seq_len
        self._file: Any = None
        self._mm: mmap.mmap | None = None
        self._end_offsets: np.ndarray | None = None
        self._dctx: Any = None
        self._pid = -1

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_file"] = None
        state["_mm"] = None
        state["_end_offsets"] = None
        state["_dctx"] = None
        state["_pid"] = -1
        return state

    def _close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None
        self._end_offsets = None
        self._dctx = None

    def __del__(self) -> None:
        try:
            self._close()
        except Exception:
            pass

    def _ensure_open(self) -> tuple[mmap.mmap, np.ndarray, Any]:
        pid = os.getpid()
        if pid != self._pid or self._mm is None:
            if pid == self._pid:
                self._close()
            else:
                self._file = None
                self._mm = None
                self._end_offsets = None
                self._dctx = None
            f = open(self._path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            file_size = len(mm)
            if file_size < 8:
                mm.close()
                f.close()
                raise ValueError("corrupt zstd block file: missing footer")
            num_blocks = int.from_bytes(mm[file_size - 8 : file_size], "little")
            index_start = file_size - 8 - num_blocks * 8
            if index_start < 0:
                mm.close()
                f.close()
                raise ValueError("corrupt zstd block file: truncated footer index")
            end_offsets = np.frombuffer(
                mm[index_start : file_size - 8], dtype="<u8"
            ).copy()
            assert zstd is not None
            self._file = f
            self._mm = mm
            self._end_offsets = end_offsets
            self._dctx = zstd.ZstdDecompressor()
            self._pid = pid
        assert self._mm is not None and self._end_offsets is not None
        return self._mm, self._end_offsets, self._dctx

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self._num_samples
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(f"index {idx} out of range [0, {self._num_samples})")

        mm, end_offsets, dctx = self._ensure_open()
        start_tok = idx * self._seq_len
        end_tok = start_tok + self._seq_len
        first_block = start_tok // self._block_tokens
        last_block = (end_tok - 1) // self._block_tokens

        if first_block == last_block:
            off0 = 0 if first_block == 0 else int(end_offsets[first_block - 1])
            off1 = int(end_offsets[first_block])
            raw = dctx.decompress(mm[off0:off1])
            arr = np.frombuffer(raw, dtype=self._np_dtype)
            local_start = start_tok - first_block * self._block_tokens
            return torch.from_numpy(
                arr[local_start : local_start + self._seq_len].astype(np.int64)
            )

        out = np.empty(self._seq_len, dtype=np.int64)
        cursor = 0
        for b in range(first_block, last_block + 1):
            off0 = 0 if b == 0 else int(end_offsets[b - 1])
            off1 = int(end_offsets[b])
            raw = dctx.decompress(mm[off0:off1])
            arr = np.frombuffer(raw, dtype=self._np_dtype)
            b_start = b * self._block_tokens
            local_lo = max(0, start_tok - b_start)
            local_hi = min(arr.size, end_tok - b_start)
            take = local_hi - local_lo
            out[cursor : cursor + take] = arr[local_lo:local_hi]
            cursor += take
        return torch.from_numpy(out)


def _make_dataloader(
    dataset: Dataset[torch.Tensor],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def _first_batch(
    dataset: Dataset[torch.Tensor],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> torch.Tensor:
    loader = _make_dataloader(dataset, batch_size, shuffle, num_workers, seed)
    it = iter(loader)
    batch = next(it)
    del it, loader
    return batch


def _run_dataloader_epoch(
    dataset: Dataset[torch.Tensor],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> tuple[float, int]:
    loader = _make_dataloader(dataset, batch_size, shuffle, num_workers, seed)
    tokens_yielded = 0
    t0 = time.perf_counter()
    for batch in loader:
        tokens_yielded += int(batch.numel())
    elapsed = time.perf_counter() - t0
    return elapsed, tokens_yielded


def _benchmark_dataloader_section(
    datasets: list[tuple[str, Dataset[torch.Tensor], int]],
    *,
    batch_size: int,
    num_workers: int,
    repeats: int,
    elem_bytes: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for shuffle in (False, True):
        verify_seed = 9001 if shuffle else 0
        ref_first_batch = _first_batch(
            datasets[0][1], batch_size, shuffle, num_workers, verify_seed
        )

        for name, ds, file_bytes in datasets:
            first = _first_batch(ds, batch_size, shuffle, num_workers, verify_seed)
            if not torch.equal(first, ref_first_batch):
                raise AssertionError(
                    f"DataLoader verification failed for {name} (shuffle={shuffle}): "
                    "first batch differs from raw_memmap"
                )

            # 1 warm-up epoch (not timed)
            _, warmup_tokens = _run_dataloader_epoch(
                ds, batch_size, shuffle, num_workers, seed=100
            )

            epoch_times: list[float] = []
            epoch_tokens: list[int] = []
            for r in range(repeats):
                dt, toks = _run_dataloader_epoch(
                    ds, batch_size, shuffle, num_workers, seed=1000 + r
                )
                epoch_times.append(dt)
                epoch_tokens.append(toks)

            if len(set(epoch_tokens)) != 1 or epoch_tokens[0] != warmup_tokens:
                raise AssertionError(
                    f"inconsistent tokens per epoch for {name}: {epoch_tokens}"
                )

            toks_per_epoch = epoch_tokens[0]
            throughputs_mtok = [toks_per_epoch / dt / 1e6 for dt in epoch_times]
            median_t = statistics.median(epoch_times)
            median_mtok = statistics.median(throughputs_mtok)
            median_raw_mb_s = (toks_per_epoch * elem_bytes) / median_t / 1e6

            results.append(
                {
                    "dataset": name,
                    "shuffle": shuffle,
                    "file_bytes": file_bytes,
                    "file_size_mb": file_bytes / 1e6,
                    "tokens_per_epoch": toks_per_epoch,
                    "verified": True,
                    "epoch_times_s": epoch_times,
                    "median_time_s": median_t,
                    "median_mtok_s": median_mtok,
                    "median_raw_mb_s": median_raw_mb_s,
                    "min_mtok_s": min(throughputs_mtok),
                    "max_mtok_s": max(throughputs_mtok),
                }
            )

    return results


def _nanogpt_batch_from_array(
    data: Any,
    block_size: int,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack(
        [torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64))
            for i in ix
        ]
    )
    return x, y


def _benchmark_nanogpt_section(
    bin_path: Path,
    tpk_path: Path,
    np_dtype: np.dtype[Any],
    *,
    block_size: int,
    batch_size: int,
    num_batches: int,
    repeats: int,
    warmup_batches: int = 20,
) -> list[dict[str, Any]]:
    kept_raw = np.memmap(bin_path, dtype=np_dtype, mode="r")
    kept_tpk = tokpack.open_memmap(tpk_path, cache=True)

    def _run_kept_raw(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return _nanogpt_batch_from_array(kept_raw, block_size, batch_size, g)

    def _run_open_raw(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        data = np.memmap(bin_path, dtype=np_dtype, mode="r")
        return _nanogpt_batch_from_array(data, block_size, batch_size, g)

    def _run_kept_tpk(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return _nanogpt_batch_from_array(kept_tpk, block_size, batch_size, g)

    def _run_open_tpk_cached(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        data = tokpack.open_memmap(tpk_path)
        return _nanogpt_batch_from_array(data, block_size, batch_size, g)

    def _run_open_tpk_uncached(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        data = tokpack.open_memmap(tpk_path, cache=False)
        return _nanogpt_batch_from_array(data, block_size, batch_size, g)

    modes = [
        ("raw_memmap (kept-open)", _run_kept_raw, False),
        ("raw_memmap (open-per-batch)", _run_open_raw, False),
        ("tokpack.open_memmap (kept-open)", _run_kept_tpk, False),
        ("tokpack.open_memmap (open-per-batch, cache=True)", _run_open_tpk_cached, True),
        (
            "tokpack.open_memmap (open-per-batch, cache=False)",
            _run_open_tpk_uncached,
            True,
        ),
    ]

    # Reference batches for bit-exact verification against raw_memmap (kept-open).
    verify_batches = 3
    ref_g = torch.Generator().manual_seed(77777)
    ref_xy = [_run_kept_raw(ref_g) for _ in range(verify_batches)]

    tokens_per_step = batch_size * block_size
    results: list[dict[str, Any]] = []

    for mode_name, step_fn, reset_cache in modes:
        if reset_cache:
            tokpack.clear_memmap_cache()

        g_verify = torch.Generator().manual_seed(77777)
        for step_idx in range(verify_batches):
            x, y = step_fn(g_verify)
            ref_x, ref_y = ref_xy[step_idx]
            if not (torch.equal(x, ref_x) and torch.equal(y, ref_y)):
                raise AssertionError(
                    f"nanoGPT verification failed for {mode_name!r} at step {step_idx}"
                )

        # Warm-up pass
        g_warm = torch.Generator().manual_seed(4242)
        for _ in range(warmup_batches):
            _ = step_fn(g_warm)

        batch_ms_all: list[float] = []
        run_times_s: list[float] = []
        for r in range(repeats):
            g_run = torch.Generator().manual_seed(50000 + r)
            run_t0 = time.perf_counter()
            for _ in range(num_batches):
                t0 = time.perf_counter()
                _ = step_fn(g_run)
                t1 = time.perf_counter()
                batch_ms_all.append((t1 - t0) * 1000.0)
            run_times_s.append(time.perf_counter() - run_t0)

        batch_arr = np.asarray(batch_ms_all, dtype=np.float64)
        median_ms = float(np.median(batch_arr))
        p95_ms = float(np.percentile(batch_arr, 95))
        min_ms = float(np.min(batch_arr))
        max_ms = float(np.max(batch_arr))
        median_run_s = statistics.median(run_times_s)
        run_mtok_s = (num_batches * tokens_per_step) / median_run_s / 1e6
        batch_mtok_s = tokens_per_step / (median_ms * 1e-3) / 1e6

        results.append(
            {
                "mode": mode_name,
                "verified": True,
                "tokens_per_step": tokens_per_step,
                "batches_per_run": num_batches,
                "repeats": repeats,
                "median_ms_per_batch": median_ms,
                "p95_ms_per_batch": p95_ms,
                "min_ms_per_batch": min_ms,
                "max_ms_per_batch": max_ms,
                "median_run_s": median_run_s,
                "effective_mtok_s": run_mtok_s,
                "median_batch_mtok_s": batch_mtok_s,
                "run_times_s": run_times_s,
            }
        )

    del kept_raw, kept_tpk
    return results


def _print_report(
    *,
    config: dict[str, Any],
    artifacts: dict[str, dict[str, Any]],
    dataloader_results: list[dict[str, Any]],
    nanogpt_results: list[dict[str, Any]],
) -> None:
    print("=" * 92)
    print("tokpack DataLoader & nanoGPT get_batch Benchmark")
    print("=" * 92)
    source_desc = (
        f"file={config['input']}"
        if config["input"] is not None
        else f"synthetic Zipfian ({config['synthetic_mb']} MB, 1 MB=1e6 B)"
    )
    print(
        f"Source: {source_desc} | dtype={config['dtype']} | vocab={config['vocab_size']} | "
        f"tokens={config['total_tokens']:,} | raw={config['raw_bytes'] / 1e6:.2f} MB"
    )
    print(
        f"Host: {platform.system()} {platform.machine()} | Python {sys.version.split()[0]} | "
        f"PyTorch {torch.__version__} | cpus={os.cpu_count()}"
    )
    print(
        f"Params: block_tokens={config['block_tokens']}, seq_len={config['seq_len']}, "
        f"batch_size={config['batch_size']}, num_workers={config['num_workers']}, "
        f"repeats={config['repeats']} (+1 warmup)"
    )
    print("-" * 92)
    print("Artifacts (1 MB = 10^6 B):")
    for name, info in artifacts.items():
        enc_str = (
            f"encode={info['encode_s']:.3f}s" if info.get("encode_s") is not None else "raw"
        )
        print(
            f"  {name:<16} size={info['size_mb']:>7.2f} MB  "
            f"({info['pct_of_raw']:>5.2f}% of raw)  [{enc_str}]"
        )

    for shuffle in (False, True):
        subset = [r for r in dataloader_results if r["shuffle"] == shuffle]
        print()
        print(f"Section 1: PyTorch DataLoader (shuffle={shuffle}, num_workers={config['num_workers']})")
        header = (
            f"{'Dataset':<16} {'Size(MB)':>9} {'Tokens/ep':>12} "
            f"{'Med(s)':>8} {'Med(Mtok/s)':>12} {'Raw(MB/s)':>10} {'Range(Mtok/s)':>17} {'Exact':>6}"
        )
        print(header)
        print("-" * len(header))
        for r in subset:
            rng_str = f"{r['min_mtok_s']:.2f}..{r['max_mtok_s']:.2f}"
            print(
                f"{r['dataset']:<16} {r['file_size_mb']:>9.2f} {r['tokens_per_epoch']:>12,} "
                f"{r['median_time_s']:>8.3f} {r['median_mtok_s']:>12.2f} "
                f"{r['median_raw_mb_s']:>10.1f} {rng_str:>17} "
                f"{'OK' if r['verified'] else 'FAIL':>6}"
            )

    tokens_per_step = config["batch_size"] * config["nanogpt_block_size"]
    print()
    print(
        f"Section 2: nanoGPT get_batch "
        f"(batches={config['nanogpt_batches']} x {config['repeats']} + 20 warmup, "
        f"block_size={config['nanogpt_block_size']}, batch_size={config['batch_size']}, "
        f"tokens/step = batch_size * block_size = {tokens_per_step:,})"
    )
    ng_header = (
        f"{'Mode':<49} {'Med(ms)':>9} {'p95(ms)':>9} "
        f"{'Min..Max(ms)':>16} {'Eff(Mtok/s)':>12} {'Exact':>6}"
    )
    print(ng_header)
    print("-" * len(ng_header))
    for r in nanogpt_results:
        mm_str = f"{r['min_ms_per_batch']:.3f}..{r['max_ms_per_batch']:.3f}"
        print(
            f"{r['mode']:<49} {r['median_ms_per_batch']:>9.3f} {r['p95_ms_per_batch']:>9.3f} "
            f"{mm_str:>16} {r['effective_mtok_s']:>12.2f} "
            f"{'OK' if r['verified'] else 'FAIL':>6}"
        )
    print("=" * 92)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch DataLoader and nanoGPT get_batch on raw memmap, zstd_block_4k, and tokpack."
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to raw little-endian token .bin shard",
    )
    src_group.add_argument(
        "--synthetic-mb",
        type=float,
        default=None,
        help="Generate deterministic Zipfian synthetic shard of this size in MB (default: 16)",
    )
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        default="uint32",
        help="Token integer dtype (default: uint32)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=200019,
        help="Vocabulary size (default: 200019)",
    )
    parser.add_argument(
        "--block-tokens",
        type=int,
        default=4096,
        help="Tokens per compressed block (default: 4096)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=2048,
        help="Sequence length for DataLoader Dataset (default: 2048)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for DataLoader and nanoGPT get_batch (default: 16)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="PyTorch DataLoader worker count (default: 4)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repeats after 1 warm-up pass (default: 3)",
    )
    parser.add_argument(
        "--nanogpt-batches",
        type=int,
        default=200,
        help="Batches per timed repeat in nanoGPT get_batch benchmark (default: 200)",
    )
    parser.add_argument(
        "--nanogpt-block-size",
        type=int,
        default=1024,
        help="Context block_size for nanoGPT get_batch benchmark (default: 1024)",
    )
    parser.add_argument(
        "--skip-zstd",
        action="store_true",
        help="Skip the seekable zstd_block_4k baseline",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON results",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.block_tokens < 1:
        raise ValueError(f"--block-tokens must be >= 1, got {args.block_tokens}")
    if args.seq_len < 1:
        raise ValueError(f"--seq-len must be >= 1, got {args.seq_len}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, got {args.num_workers}")
    if args.nanogpt_batches < 1:
        raise ValueError(f"--nanogpt-batches must be >= 1, got {args.nanogpt_batches}")
    if args.nanogpt_block_size < 1:
        raise ValueError(
            f"--nanogpt-block-size must be >= 1, got {args.nanogpt_block_size}"
        )

    np_dtype, elem_bytes = _dtype_info(args.dtype)
    if args.dtype == "uint16" and args.vocab_size > 65536:
        raise ValueError("--vocab-size > 65536 requires --dtype uint32")

    synthetic_mb = 16.0 if args.input is None and args.synthetic_mb is None else args.synthetic_mb

    with tempfile.TemporaryDirectory(prefix="tokpack_bench_dl_") as tmp_dir_str:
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
                bin_path, synthetic_mb, args.dtype, args.vocab_size, seed=42
            )

        if total_tokens < args.seq_len:
            raise ValueError(
                f"shard has {total_tokens} tokens, fewer than --seq-len {args.seq_len}"
            )
        if total_tokens <= args.nanogpt_block_size + 1:
            raise ValueError(
                f"shard has {total_tokens} tokens, must exceed --nanogpt-block-size + 1 ({args.nanogpt_block_size + 1})"
            )

        tpk_path = tmp_dir / "shard.tpk"
        t0 = time.perf_counter()
        tokpack.encode_bin(
            bin_path,
            tpk_path,
            dtype=args.dtype,
            vocab_size=args.vocab_size,
            block_tokens=args.block_tokens,
            codec="bigram_lz",
        )
        tpk_encode_s = time.perf_counter() - t0
        tpk_bytes = tpk_path.stat().st_size

        artifacts: dict[str, dict[str, Any]] = {
            "raw_memmap": {
                "size_bytes": raw_bytes,
                "size_mb": raw_bytes / 1e6,
                "pct_of_raw": 100.0,
                "encode_s": None,
            }
        }

        datasets: list[tuple[str, Dataset[torch.Tensor], int]] = [
            (
                "raw_memmap",
                RawMemmapDataset(bin_path, total_tokens, args.seq_len, args.dtype),
                raw_bytes,
            )
        ]

        include_zstd = (not args.skip_zstd) and _HAS_ZSTD
        if not args.skip_zstd and not _HAS_ZSTD:
            print(
                "Note: 'zstandard' package not importable; skipping zstd_block_4k baseline.",
                file=sys.stderr,
            )

        if include_zstd:
            zstd_path = tmp_dir / "shard.zstblk"
            t0 = time.perf_counter()
            zstd_bytes = _encode_zstd_block(
                bin_path, zstd_path, args.block_tokens, elem_bytes, level=3
            )
            zstd_encode_s = time.perf_counter() - t0
            artifacts["zstd_block_4k"] = {
                "size_bytes": zstd_bytes,
                "size_mb": zstd_bytes / 1e6,
                "pct_of_raw": 100.0 * zstd_bytes / raw_bytes,
                "encode_s": zstd_encode_s,
            }
            datasets.append(
                (
                    "zstd_block_4k",
                    ZstdBlockDataset(
                        zstd_path,
                        total_tokens,
                        args.block_tokens,
                        args.seq_len,
                        args.dtype,
                    ),
                    zstd_bytes,
                )
            )

        artifacts["tokpack"] = {
            "size_bytes": tpk_bytes,
            "size_mb": tpk_bytes / 1e6,
            "pct_of_raw": 100.0 * tpk_bytes / raw_bytes,
            "encode_s": tpk_encode_s,
        }
        datasets.append(
            ("tokpack", tokpack.TpkDataset([tpk_path], seq_len=args.seq_len), tpk_bytes)
        )

        dataloader_results = _benchmark_dataloader_section(
            datasets,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            repeats=args.repeats,
            elem_bytes=elem_bytes,
        )

        nanogpt_results = _benchmark_nanogpt_section(
            bin_path,
            tpk_path,
            np_dtype,
            block_size=args.nanogpt_block_size,
            batch_size=args.batch_size,
            num_batches=args.nanogpt_batches,
            repeats=args.repeats,
        )

        config = {
            "input": str(bin_path) if args.input is not None else None,
            "synthetic_mb": synthetic_mb,
            "dtype": args.dtype,
            "vocab_size": args.vocab_size,
            "block_tokens": args.block_tokens,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "repeats": args.repeats,
            "nanogpt_batches": args.nanogpt_batches,
            "nanogpt_block_size": args.nanogpt_block_size,
            "skip_zstd": args.skip_zstd,
            "include_zstd": include_zstd,
            "total_tokens": total_tokens,
            "raw_bytes": raw_bytes,
        }

        _print_report(
            config=config,
            artifacts=artifacts,
            dataloader_results=dataloader_results,
            nanogpt_results=nanogpt_results,
        )

        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "config": config,
                "artifacts": artifacts,
                "dataloader": dataloader_results,
                "nanogpt": nanogpt_results,
            }
            args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
