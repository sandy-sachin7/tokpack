#!/usr/bin/env python3
"""Benchmark tokpack streaming engine: Rust async vs Python vs raw HTTP Range.

Measures shard open latency/requests, steady-state throughput (M tok/s),
batch latency p50/p95 (ms), egress bytes/ratio, peak RSS (MB), and torch.equal
bit-exactness over a local threaded HTTP/1.1 Range server with configurable
simulated per-request RTT.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

# Ensure local HTTP never routes through a system proxy.
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

import numpy as np
import torch

import tokpack
from tokpack.engine import DistributedTpkLoader, TpkMixSource, feistel_permute
from tokpack.remote import _HttpRangeClient

_CHUNK_BYTES = 64 * 1024
_RANGE_EXACT_RE = re.compile(r"^bytes=(\d+)-(\d+)$")
_RANGE_SUFFIX_RE = re.compile(r"^bytes=-(\d+)$")


def _generate_synthetic_zipf(
    dst_path: Path,
    target_mb: float,
    vocab_size: int,
    seed: int = 42,
) -> tuple[int, int]:
    """Generate a deterministic Zipfian (s=1.07) little-endian uint32 token shard."""
    elem_bytes = 4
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
            tokens = np.searchsorted(cdf, rng.random(n), side="right").astype("<u4")
            f.write(tokens.tobytes())
            remaining -= n

    return total_tokens, total_tokens * elem_bytes


def _rss_mb() -> float:
    """Return process peak RSS in decimal MB (uses /proc/self/status VmHWM on Linux)."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        kb = int(line.split()[1])
                        return (kb * 1024.0) / 1_000_000.0
        except OSError:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / 1_000_000.0
    return (ru * 1024.0) / 1_000_000.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class _RttRangeServer:
    """Threaded HTTP/1.1 Range server with simulated per-request RTT and counters."""

    def __init__(self, files: dict[str, Path], rtt_ms: float) -> None:
        self.files = files
        self.rtt_s = max(0.0, rtt_ms / 1000.0)
        self._lock = threading.Lock()
        self._requests: dict[str, int] = {k: 0 for k in files}
        self._bytes_sent: dict[str, int] = {k: 0 for k in files}
        parent = self

        def _etag_for(path: Path) -> str:
            st = path.stat()
            return f'"{st.st_size}-{st.st_mtime_ns}"'

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle_control(self, path_only: str) -> bool:
                if path_only == "/__stats":
                    with parent._lock:
                        payload = json.dumps(
                            {
                                "requests": dict(parent._requests),
                                "bytes_sent": dict(parent._bytes_sent),
                            }
                        ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return True
                if path_only == "/__reset":
                    with parent._lock:
                        for k in parent._requests:
                            parent._requests[k] = 0
                            parent._bytes_sent[k] = 0
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return True
                return False

            def _serve(self, send_body: bool) -> None:
                path_only = self.path.split("?", 1)[0]
                if self._handle_control(path_only):
                    return

                name = path_only.lstrip("/")
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if send_body:
                        self.wfile.write(body)
                    return

                if parent.rtt_s > 0:
                    time.sleep(parent.rtt_s)

                file_len = file_path.stat().st_size
                etag = _etag_for(file_path)

                if_match = self.headers.get("If-Match")
                if if_match is not None and if_match.strip() not in ("*", etag):
                    with parent._lock:
                        parent._requests[name] += 1
                    self.send_response(412)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                range_hdr = self.headers.get("Range")
                if range_hdr is None or not send_body:
                    start, end = 0, max(0, file_len - 1)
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

                length = (end - start + 1) if file_len > 0 else 0
                with parent._lock:
                    parent._requests[name] += 1
                    if send_body:
                        parent._bytes_sent[name] += length

                self.send_response(status)
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", etag)
                self.end_headers()

                if not send_body or length == 0:
                    return

                with file_path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

            def do_HEAD(self) -> None:  # noqa: N802
                self._serve(send_body=False)

            def do_GET(self) -> None:  # noqa: N802
                self._serve(send_body=True)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> _RttRangeServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _control_get(base_url: str, path: str) -> bytes:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=10.0) as resp:
        return resp.read()


def _server_stats(base_url: str, name: str) -> tuple[int, int]:
    data = json.loads(_control_get(base_url, "/__stats").decode("utf-8"))
    return int(data["requests"][name]), int(data["bytes_sent"][name])


def _server_reset(base_url: str) -> None:
    _control_get(base_url, "/__reset")


def _run_arm_in_process(
    arm: str,
    base_url: str,
    shard_name: str,
    total_tokens: int,
    steps: int,
    seq_len: int,
    batch_size: int,
    prefetch_batches: int,
    cache_blocks: int,
    seed: int,
    batches_out: Path,
) -> dict[str, Any]:
    url = f"{base_url}/{shard_name}"
    _server_reset(base_url)

    batches: list[torch.Tensor] = []
    latencies_ms: list[float] = []

    if arm in ("rust", "python"):
        source = TpkMixSource(name="bench", urls=[url], weight=1.0)
        t_open0 = time.perf_counter()
        loader = DistributedTpkLoader(
            [source],
            seq_len=seq_len,
            batch_size=batch_size,
            rank=0,
            world_size=1,
            seed=seed,
            mode="fsl",
            prefetch_batches=prefetch_batches,
            cache_blocks=cache_blocks,
            backend=arm,
        )
        open_ms = (time.perf_counter() - t_open0) * 1000.0
        open_reqs, open_bytes = _server_stats(base_url, shard_name)
        try:
            t_run0 = time.perf_counter()
            for _ in range(steps):
                t0 = time.perf_counter()
                batch = next(loader)["input_ids"]
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                batches.append(batch)
            total_s = time.perf_counter() - t_run0
        finally:
            loader.close()
    elif arm == "raw":
        total_windows = total_tokens // seq_len
        t_open0 = time.perf_counter()
        client = _HttpRangeClient(url, timeout=30.0)
        # Match one metadata HEAD request before range reads.
        client.fetch_range(0, 3)
        open_ms = (time.perf_counter() - t_open0) * 1000.0
        open_reqs, open_bytes = _server_stats(base_url, shard_name)
        try:
            t_run0 = time.perf_counter()
            for step in range(steps):
                t0 = time.perf_counter()
                batch_np = np.empty((batch_size, seq_len), dtype=np.int64)
                for b in range(batch_size):
                    slot = step * batch_size + b
                    epoch_s, pos_s = divmod(slot, total_windows)
                    w_idx = feistel_permute(pos_s, total_windows, seed, epoch_s, 0)
                    start_tok = w_idx * seq_len
                    b_start = start_tok * 4
                    b_end = (start_tok + seq_len) * 4 - 1
                    raw = client.fetch_range(b_start, b_end)
                    batch_np[b] = np.frombuffer(raw, dtype="<u4")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                batches.append(torch.from_numpy(batch_np))
            total_s = time.perf_counter() - t_run0
        finally:
            client.close()
    else:
        raise ValueError(f"unknown arm: {arm!r}")

    total_reqs, total_bytes = _server_stats(base_url, shard_name)
    torch.save(batches, batches_out)

    # Steady-state latency excludes step 0 (cold open/first fill).
    steady_lat = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
    total_batch_tokens = steps * batch_size * seq_len
    return {
        "arm": arm,
        "open_reqs": open_reqs,
        "open_bytes": open_bytes,
        "open_ms": open_ms,
        "total_reqs": total_reqs,
        "total_bytes": total_bytes,
        "steady_reqs": total_reqs - open_reqs,
        "steady_bytes": total_bytes - open_bytes,
        "wall_s": total_s,
        "mtok_s": (total_batch_tokens / total_s) / 1e6,
        "p50_ms": _percentile(steady_lat, 50.0),
        "p95_ms": _percentile(steady_lat, 95.0),
        "peak_rss_mb": _rss_mb(),
    }


def _run_worker(args: argparse.Namespace) -> int:
    result = _run_arm_in_process(
        arm=args._worker_arm,
        base_url=args._worker_base_url,
        shard_name=args._worker_shard_name,
        total_tokens=args._worker_total_tokens,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        prefetch_batches=args.prefetch_batches,
        cache_blocks=args.cache_blocks,
        seed=args.seed,
        batches_out=Path(args._worker_out),
    )
    print(json.dumps(result))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark tokpack DistributedTpkLoader (rust vs python) vs raw HTTP Range."
    )
    parser.add_argument(
        "--shard",
        type=Path,
        default=None,
        help="Path to an existing uint32 .tpk shard (uses --synthetic-mb if omitted).",
    )
    parser.add_argument(
        "--synthetic-mb",
        type=float,
        default=64.0,
        help="Synthetic Zipfian uint32 shard size in decimal MB (default: 64).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=200019,
        help="Vocabulary size for synthetic shard (default: 200019).",
    )
    parser.add_argument(
        "--block-tokens",
        type=int,
        default=4096,
        help="Tokens per compressed block (default: 4096).",
    )
    parser.add_argument(
        "--rtt-ms",
        type=float,
        default=40.0,
        help="Simulated per-request HTTP RTT in ms (default: 40).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=16,
        help="Number of batches to read per arm (default: 16).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=4096,
        help="Sequence length per sample (default: 4096).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per step (default: 4).",
    )
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=4,
        help="Prefetch batches ahead for DistributedTpkLoader (default: 4).",
    )
    parser.add_argument(
        "--cache-blocks",
        type=int,
        default=64,
        help="Decoded-block LRU cache size (default: 64).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42).")

    # Internal subprocess worker flags for isolated peak RSS per arm.
    parser.add_argument("--_worker-arm", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-base-url", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-shard-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-total-tokens", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()
    if args._worker_arm is not None:
        return _run_worker(args)

    with tempfile.TemporaryDirectory(prefix="tokpack_bench_engine_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_bin = tmp_dir / "shard.bin"

        if args.shard is not None:
            tpk_path = args.shard.resolve()
            if not tpk_path.is_file():
                raise FileNotFoundError(f"shard not found: {tpk_path}")
            reader = tokpack.TpkShard(tpk_path)
            if reader.dtype != "uint32":
                raise ValueError(f"expected uint32 shard, got {reader.dtype}")
            total_tokens = int(reader.total_tokens)
            # Decode raw uint32 baseline file for the raw HTTP Range arm.
            with raw_bin.open("wb") as f:
                chunk = 1_048_576
                for start in range(0, total_tokens, chunk):
                    n = min(chunk, total_tokens - start)
                    f.write(reader.read_range(start, n).astype("<u4").tobytes())
            raw_bytes = raw_bin.stat().st_size
        else:
            total_tokens, raw_bytes = _generate_synthetic_zipf(
                raw_bin, args.synthetic_mb, args.vocab_size, seed=args.seed
            )
            tpk_path = tmp_dir / "shard.tpk"
            tokpack.encode_bin(
                raw_bin,
                tpk_path,
                dtype="uint32",
                vocab_size=args.vocab_size,
                block_tokens=args.block_tokens,
                codec="bigram_lz",
            )

        tpk_bytes = tpk_path.stat().st_size
        print(
            f"Streaming Engine Benchmark: tokens={total_tokens:,}, "
            f"raw={raw_bytes / 1e6:.2f} MB, tpk={tpk_bytes / 1e6:.2f} MB "
            f"({100.0 * tpk_bytes / raw_bytes:.1f}%), rtt_ms={args.rtt_ms:g}, "
            f"steps={args.steps}, batch_size={args.batch_size}, seq_len={args.seq_len}, "
            f"prefetch_batches={args.prefetch_batches}, cache_blocks={args.cache_blocks}"
        )

        files = {"shard.tpk": tpk_path, "shard.bin": raw_bin}
        results: dict[str, dict[str, Any]] = {}
        batch_files: dict[str, Path] = {}

        with _RttRangeServer(files, rtt_ms=args.rtt_ms) as srv:
            for arm, shard_name in (
                ("rust", "shard.tpk"),
                ("python", "shard.tpk"),
                ("raw", "shard.bin"),
            ):
                out_path = tmp_dir / f"batches_{arm}.pt"
                batch_files[arm] = out_path
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_worker-arm",
                    arm,
                    "--_worker-base-url",
                    srv.base_url,
                    "--_worker-shard-name",
                    shard_name,
                    "--_worker-total-tokens",
                    str(total_tokens),
                    "--_worker-out",
                    str(out_path),
                    "--steps",
                    str(args.steps),
                    "--seq-len",
                    str(args.seq_len),
                    "--batch-size",
                    str(args.batch_size),
                    "--prefetch-batches",
                    str(args.prefetch_batches),
                    "--cache-blocks",
                    str(args.cache_blocks),
                    "--seed",
                    str(args.seed),
                ]
                proc = subprocess.run(
                    cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                    env=os.environ.copy(),
                )
                results[arm] = json.loads(proc.stdout.strip().splitlines()[-1])

        # Verify bit-exactness across all arms with torch.equal.
        rust_batches = torch.load(batch_files["rust"], weights_only=True)
        py_batches = torch.load(batch_files["python"], weights_only=True)
        raw_batches = torch.load(batch_files["raw"], weights_only=True)

        rust_eq_raw = len(rust_batches) == len(raw_batches) and all(
            torch.equal(a, b) for a, b in zip(rust_batches, raw_batches, strict=True)
        )
        py_eq_raw = len(py_batches) == len(raw_batches) and all(
            torch.equal(a, b) for a, b in zip(py_batches, raw_batches, strict=True)
        )
        rust_eq_py = len(rust_batches) == len(py_batches) and all(
            torch.equal(a, b) for a, b in zip(rust_batches, py_batches, strict=True)
        )

        raw_total_bytes = results["raw"]["total_bytes"]
        raw_steady_bytes = results["raw"]["steady_bytes"]
        print()
        print(
            "| Arm | Open Reqs | Open (MB) | Open (ms) | Throughput (M tok/s) | p50 (ms) | p95 (ms) "
            "| Total Reqs | Steady (MB) | Steady vs Raw | Total (MB) | Peak RSS (MB) | Exact |"
        )
        print(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        for arm in ("rust", "python", "raw"):
            r = results[arm]
            steady_ratio = (
                r["steady_bytes"] / raw_steady_bytes if raw_steady_bytes > 0 else 0.0
            )
            exact = (
                "PASS"
                if (arm == "raw" or (arm == "rust" and rust_eq_raw) or (arm == "python" and py_eq_raw))
                else "FAIL"
            )
            print(
                f"| `{arm}` | {r['open_reqs']} | {r['open_bytes'] / 1e6:.3f} | {r['open_ms']:.1f} | "
                f"{r['mtok_s']:.3f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['total_reqs']} | "
                f"{r['steady_bytes'] / 1e6:.3f} | {100.0 * steady_ratio:.1f}% | "
                f"{r['total_bytes'] / 1e6:.3f} | {r['peak_rss_mb']:.1f} | {exact} |"
            )

        print(
            f"\nTotal egress vs raw: "
            + ", ".join(
                f"{arm}={100.0 * results[arm]['total_bytes'] / raw_total_bytes:.1f}%"
                for arm in ("rust", "python", "raw")
                if raw_total_bytes > 0
            )
        )
        print(
            f"Bit-exact check: rust==raw: {rust_eq_raw}, "
            f"python==raw: {py_eq_raw}, rust==python: {rust_eq_py}"
        )
        if not (rust_eq_raw and py_eq_raw and rust_eq_py):
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
