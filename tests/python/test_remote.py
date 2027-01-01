from __future__ import annotations

import ast
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

import tokpack

_RANGE_EXACT_RE = re.compile(r"^bytes=(\d+)-(\d+)$")
_RANGE_SUFFIX_RE = re.compile(r"^bytes=-(\d+)$")


def _sample_u16(n: int, vocab_size: int = 32768, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.zipf(1.35, size=n) - 1
    return np.clip(raw, 0, vocab_size - 1).astype(np.uint16)


def _sample_u32(n: int, vocab_size: int = 131072, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.zipf(1.25, size=n) - 1
    arr = np.clip(raw, 0, vocab_size - 1).astype(np.uint32)
    if n >= 16:
        arr[:16] = np.arange(70000, 70016, dtype=np.uint32)
    return arr


class _RangeFixtureServer:
    def __init__(self, files: dict[str, Path], *, close_every_n: int = 0) -> None:
        self.files = files
        self.close_every_n = close_every_n
        self.request_log: list[tuple[str, str | None, dict[str, str]]] = []
        self.lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:  # noqa: N802
                req_path = self.path.split("?", 1)[0]
                hdr_copy = {k.lower(): v for k, v in self.headers.items()}
                with parent.lock:
                    parent.request_log.append((req_path, "HEAD", hdr_copy))
                if req_path.startswith("/redirect/"):
                    target = "/" + req_path[len("/redirect/") :]
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                name = req_path.lstrip("/")
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                file_len = file_path.stat().st_size
                self.send_response(200)
                self.send_header("Content-Length", str(file_len))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                req_path = self.path.split("?", 1)[0]
                range_hdr = self.headers.get("Range")
                hdr_copy = {k.lower(): v for k, v in self.headers.items()}
                with parent.lock:
                    parent.request_log.append((req_path, range_hdr, hdr_copy))
                    req_num = len(parent.request_log)

                should_close = (
                    parent.close_every_n > 0 and req_num % parent.close_every_n == 0
                )

                if req_path.startswith("/redirect/"):
                    target = "/" + req_path[len("/redirect/") :]
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    if should_close:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    if should_close:
                        self.close_connection = True
                    return

                name = req_path.lstrip("/")
                file_path = parent.files.get(name)
                if file_path is None or not file_path.is_file():
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                file_len = file_path.stat().st_size
                if range_hdr is None:
                    data = file_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Accept-Ranges", "bytes")
                    if should_close:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                    if should_close:
                        self.close_connection = True
                    return

                m_exact = _RANGE_EXACT_RE.match(range_hdr.strip())
                m_suffix = _RANGE_SUFFIX_RE.match(range_hdr.strip())
                if m_exact is not None:
                    start = int(m_exact.group(1))
                    end = min(int(m_exact.group(2)), file_len - 1)
                    if file_len == 0 or start >= file_len or start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_len}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                elif m_suffix is not None:
                    suffix_len = int(m_suffix.group(1))
                    if file_len == 0 or suffix_len == 0:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_len}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    start = max(0, file_len - suffix_len)
                    end = file_len - 1
                else:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                length = end - start + 1
                with file_path.open("rb") as f:
                    f.seek(start)
                    chunk = f.read(length)

                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                if should_close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                if should_close:
                    self.close_connection = True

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

    def __enter__(self) -> _RangeFixtureServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def test_remote_module_uses_only_stdlib_numpy_and_extension() -> None:
    remote_path = (
        Path(__file__).resolve().parents[2] / "python" / "tokpack" / "remote.py"
    )
    tree = ast.parse(remote_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module is not None:
                imported.add(node.module.split(".")[0])

    allowed = set(sys.stdlib_module_names) | {"numpy"}
    assert imported <= allowed, f"unexpected third-party imports: {imported - allowed}"


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    ("dtype_name", "codec"),
    [
        ("uint16", "rans_order0"),
        ("uint16", "bigram_lz"),
        ("uint32", "rans_order0"),
        ("uint32", "bigram_lz"),
    ],
)
def test_remote_bit_exact_read_block_range_and_slicing(
    tmp_path: Path, dtype_name: str, codec: str, backend: str
) -> None:
    arr = (
        _sample_u16(25_000, vocab_size=32768, seed=11)
        if dtype_name == "uint16"
        else _sample_u32(25_000, vocab_size=131072, seed=22)
    )
    tpk_path = tmp_path / f"{codec}_{dtype_name}.tpk"
    vocab_size = 32768 if dtype_name == "uint16" else 131072
    tokpack.encode_array(arr, tpk_path, vocab_size=vocab_size, block_tokens=1024, codec=codec)
    local_shard = tokpack.TpkShard(tpk_path)

    with _RangeFixtureServer({"shard.tpk": tpk_path}) as srv:
        url = f"{srv.base_url}/shard.tpk"
        with tokpack.open_remote(url, backend=backend) as remote:
            assert remote.backend == backend
            assert remote.url == url
            assert remote.total_tokens == local_shard.total_tokens == len(arr)
            assert remote.num_blocks == local_shard.num_blocks
            assert remote.block_tokens == local_shard.block_tokens == 1024
            assert remote.dtype == local_shard.dtype == dtype_name
            assert remote.codec == local_shard.codec == codec
            assert remote.vocab_size == local_shard.vocab_size == vocab_size
            assert remote.prob_bits == local_shard.prob_bits
            assert remote.sha256 == local_shard.sha256

            assert len(remote) == len(arr)
            assert remote.shape == (len(arr),)
            assert remote.ndim == 1
            assert remote.size == len(arr)
            assert remote.nbytes == arr.nbytes

            for b in (0, 1, remote.num_blocks // 2, remote.num_blocks - 1):
                np.testing.assert_array_equal(remote.read_block(b), local_shard.read_block(b))

            # Cross-block range reads
            np.testing.assert_array_equal(remote.read_range(900, 1500), arr[900:2400])
            np.testing.assert_array_equal(
                remote.read_range(24_000, 1000), arr[24_000:25_000]
            )
            np.testing.assert_array_equal(remote.read_range(0, 0), arr[0:0])
            np.testing.assert_array_equal(remote.read_range(len(arr), 0), arr[0:0])

            # __getitem__ int & slices (matching TpkMemmap)
            assert int(remote[0]) == int(arr[0])
            assert int(remote[-1]) == int(arr[-1])
            assert int(remote[5123]) == int(arr[5123])
            np.testing.assert_array_equal(remote[1000:5500], arr[1000:5500])
            np.testing.assert_array_equal(remote[1000:5500:3], arr[1000:5500:3])
            np.testing.assert_array_equal(remote[5500:1000:-3], arr[5500:1000:-3])
            np.testing.assert_array_equal(remote[-100:], arr[-100:])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_remote_empty_shard(tmp_path: Path, backend: str) -> None:
    empty = np.empty(0, dtype=np.uint16)
    tpk_path = tmp_path / "empty.tpk"
    tokpack.encode_array(empty, tpk_path, vocab_size=4096, block_tokens=1024)

    with _RangeFixtureServer({"empty.tpk": tpk_path}) as srv:
        with tokpack.open_remote(f"{srv.base_url}/empty.tpk", backend=backend) as remote:
            assert remote.total_tokens == 0
            assert remote.num_blocks == 0
            assert len(remote) == 0
            assert remote.shape == (0,)
            assert remote.nbytes == 0
            assert len(remote.read_range(0, 0)) == 0
            assert len(remote[:]) == 0
            with pytest.raises(IndexError):
                remote.read_block(0)
            with pytest.raises(IndexError):
                _ = remote[0]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_remote_coalesced_range_single_http_request(tmp_path: Path, backend: str) -> None:
    # Make shard > 256 KiB so both backends exercise header/tail fetches separately
    arr = _sample_u32(120_000, vocab_size=131072, seed=7)
    tpk_path = tmp_path / "large.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=131072, block_tokens=1024, codec="bigram_lz")
    assert tpk_path.stat().st_size > 65_536

    with _RangeFixtureServer({"large.tpk": tpk_path}) as srv:
        with tokpack.open_remote(
            f"{srv.base_url}/large.tpk", cache_blocks=64, backend=backend
        ) as remote:
            before = remote.stats
            # Spans 4 consecutive blocks: block 2, 3, 4, 5
            got = remote.read_range(2500, 3200)
            after = remote.stats

            np.testing.assert_array_equal(got, arr[2500:5700])
            assert after.requests - before.requests == 1
            assert after.blocks_decoded - before.blocks_decoded == 4
            assert after.cache_misses - before.cache_misses == 4
            assert after.cache_hits - before.cache_hits == 0


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_remote_lru_cache_hit_zero_http_requests(tmp_path: Path, backend: str) -> None:
    arr = _sample_u16(20_000, vocab_size=32768, seed=19)
    tpk_path = tmp_path / "cached.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=32768, block_tokens=1024)

    with _RangeFixtureServer({"cached.tpk": tpk_path}) as srv:
        with tokpack.open_remote(
            f"{srv.base_url}/cached.tpk", cache_blocks=8, backend=backend
        ) as remote:
            s0 = remote.stats
            first = remote.read_range(1500, 2200)  # blocks 1, 2, 3
            s1 = remote.stats
            assert s1.requests - s0.requests == 1
            assert s1.blocks_decoded - s0.blocks_decoded == 3

            second = remote.read_range(1600, 2000)  # still blocks 1, 2, 3
            s2 = remote.stats
            np.testing.assert_array_equal(first[100:2100], second)
            assert s2.requests - s1.requests == 0
            assert s2.bytes_fetched - s1.bytes_fetched == 0
            assert s2.blocks_decoded - s1.blocks_decoded == 0
            assert s2.cache_hits - s1.cache_hits == 3

        # cache_blocks=0 disables caching
        with tokpack.open_remote(
            f"{srv.base_url}/cached.tpk", cache_blocks=0, backend=backend
        ) as uncached:
            u0 = uncached.stats
            _ = uncached.read_range(1500, 2200)
            u1 = uncached.stats
            _ = uncached.read_range(1500, 2200)
            u2 = uncached.stats
            assert u1.requests - u0.requests == 1
            assert u2.requests - u1.requests == 1
            assert u2.cache_hits == 0


def test_remote_redirect_and_headers_and_reconnect(tmp_path: Path) -> None:
    arr = _sample_u32(150_000, vocab_size=131072, seed=55)
    tpk_path = tmp_path / "redir.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=131072, block_tokens=2048)

    with _RangeFixtureServer({"redir.tpk": tpk_path}, close_every_n=1) as srv:
        headers = {"Authorization": "Bearer hf_test_token"}
        with tokpack.open_remote(
            f"{srv.base_url}/redirect/redir.tpk",
            headers=headers,
            cache_blocks=4,
            backend="python",
        ) as remote:
            got = remote.read_range(5000, 4096)
            np.testing.assert_array_equal(got, arr[5000:9096])

            # Confirm redirect updated target URL so subsequent range requests don't re-hit /redirect/
            paths = [p for p, _, _ in srv.request_log]
            assert paths[0] == "/redirect/redir.tpk"
            assert paths[-1] == "/redir.tpk"
            assert paths.count("/redirect/redir.tpk") == 1
            # Same-origin redirect preserved custom auth header
            assert all(
                hdrs.get("authorization") == "Bearer hf_test_token"
                for _, _, hdrs in srv.request_log
            )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_remote_out_of_bounds_raises_index_error(tmp_path: Path, backend: str) -> None:
    arr = _sample_u16(5_000, vocab_size=1024)
    tpk_path = tmp_path / "oob.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=1024, block_tokens=4096)

    with _RangeFixtureServer({"oob.tpk": tpk_path}) as srv:
        with tokpack.open_remote(f"{srv.base_url}/oob.tpk", backend=backend) as remote:
            with pytest.raises(IndexError):
                remote.read_block(remote.num_blocks)
            with pytest.raises(IndexError):
                remote.read_block(-1)
            with pytest.raises(IndexError):
                remote.read_range(remote.total_tokens, 1)
            with pytest.raises(IndexError):
                remote.read_range(remote.total_tokens - 5, 6)
            with pytest.raises(IndexError):
                remote.read_range(-1, 4)
            with pytest.raises(IndexError):
                remote.read_range(0, -1)
            with pytest.raises(IndexError):
                _ = remote[remote.total_tokens]
            with pytest.raises(IndexError):
                _ = remote[-remote.total_tokens - 1]


def test_remote_gapped_runs_and_model_window_doubling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tokpack.remote as remote_mod

    arr = _sample_u32(120_000, vocab_size=131072, seed=123)
    tpk_path = tmp_path / "gapped.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=131072, block_tokens=1024, codec="bigram_lz")
    assert tpk_path.stat().st_size > 65_536

    # Force initial model fetch window smaller than bigram_lz model so doubling retry runs
    monkeypatch.setattr(remote_mod, "_INITIAL_MODEL_WINDOW_BYTES", 256)

    with _RangeFixtureServer({"gapped.tpk": tpk_path}) as srv:
        with tokpack.open_remote(
            f"{srv.base_url}/gapped.tpk", cache_blocks=16, backend="python"
        ) as remote:
            # Prime block 2 in cache
            np.testing.assert_array_equal(remote.read_block(2), arr[2048:3072])
            s0 = remote.stats
            # Read blocks 0..4: missing [0, 1] and [3, 4] -> 2 contiguous HTTP requests
            got = remote.read_range(500, 4000)
            s1 = remote.stats
            np.testing.assert_array_equal(got, arr[500:4500])
            assert s1.requests - s0.requests == 2
            assert s1.cache_hits - s0.cache_hits == 1
            assert s1.cache_misses - s0.cache_misses == 4
            assert s1.blocks_decoded - s0.blocks_decoded == 4


def test_remote_rejects_200_ok_by_default_unless_opted_in(tmp_path: Path) -> None:
    arr = _sample_u16(5_000, vocab_size=1024)
    tpk_path = tmp_path / "full200.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=1024, block_tokens=4096)
    payload = tpk_path.read_bytes()

    class _NoRangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _NoRangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/full200.tpk"
        with pytest.raises(OSError, match="ignored Range request"):
            tokpack.open_remote(url, backend="python")

        with tokpack.open_remote(url, allow_full_download=True) as remote:
            np.testing.assert_array_equal(remote[:], arr)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_remote_etag_if_match_and_transient_retry(tmp_path: Path) -> None:
    arr = _sample_u32(120_000, vocab_size=131072, seed=88)
    tpk_path = tmp_path / "etag.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=131072, block_tokens=1024, codec="bigram_lz")
    payload = tpk_path.read_bytes()

    state = {"etag": '"v1"', "fail_once": True, "if_match_seen": []}

    class _EtagHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("ETag", state["etag"])
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if_match = self.headers.get("If-Match")
            if if_match is not None:
                state["if_match_seen"].append(if_match)
                if if_match != state["etag"]:
                    self.send_response(412)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if state["fail_once"] and len(state["if_match_seen"]) >= 1:
                state["fail_once"] = False
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            hdr = self.headers.get("Range") or ""
            size = len(payload)
            if hdr.startswith("bytes=-"):
                n = min(size, int(hdr[7:]))
                start, end = size - n, size - 1
            else:
                s, e = hdr[6:].split("-")
                start = int(s)
                end = int(e) if e else size - 1
            chunk = payload[start : end + 1]
            self.send_response(206)
            self.send_header("ETag", state["etag"])
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EtagHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/etag.tpk"
        with tokpack.open_remote(
            url, cache_blocks=0, max_retries=2, retry_backoff=0.01, backend="python"
        ) as remote:
            assert remote.etag == '"v1"'
            # First block read triggers one 503 retry, then succeeds with If-Match
            got = remote.read_block(0)
            np.testing.assert_array_equal(got, arr[:1024])
            assert '"v1"' in state["if_match_seen"]

            # Simulate remote object overwrite -> server returns 412 Precondition Failed
            state["etag"] = '"v2"'
            with pytest.raises(OSError, match="412 Precondition Failed"):
                remote.read_block(1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_remote_doc1_and_prefetch_ranges(tmp_path: Path, backend: str) -> None:
    arr = _sample_u32(20_000, vocab_size=131072, seed=31)
    doc_lengths = [3000, 4500, 6000, 6500]
    tpk_path = tmp_path / "docs.tpk"
    tokpack.encode_array(
        arr,
        tpk_path,
        vocab_size=131072,
        block_tokens=1024,
        codec="rans_order0",
        doc_lengths=doc_lengths,
    )

    with _RangeFixtureServer({"docs.tpk": tpk_path}) as srv:
        with tokpack.open_remote(
            f"{srv.base_url}/docs.tpk", cache_blocks=64, backend=backend
        ) as remote:
            assert remote.doc_count == 4
            assert remote.doc_range(0) == (0, 3000)
            assert remote.doc_range(2) == (7500, 13500)

            s0 = remote.stats
            remote.prefetch_ranges([(0, 3000), (13500, 18000)])
            s1 = remote.stats
            assert s1.requests > s0.requests
            assert s1.blocks_decoded > s0.blocks_decoded

            doc0 = remote.read_doc(0)
            s2 = remote.stats
            np.testing.assert_array_equal(doc0, arr[:3000])
            assert s2.requests == s1.requests

            doc2 = remote.read_doc(2)
            np.testing.assert_array_equal(doc2, arr[7500:13500])


def test_remote_rust_file_scheme_and_doc1(tmp_path: Path) -> None:
    arr = _sample_u32(8192, vocab_size=131072, seed=77)
    doc_lengths = [2048, 6144]
    tpk_path = tmp_path / "local_file.tpk"
    tokpack.encode_array(
        arr,
        tpk_path,
        vocab_size=131072,
        block_tokens=1024,
        doc_lengths=doc_lengths,
    )
    with tokpack.open_remote(tpk_path.as_uri(), backend="rust") as remote:
        assert remote.backend == "rust"
        assert remote.doc_count == 2
        np.testing.assert_array_equal(remote.read_doc(1), arr[2048:])


@pytest.mark.skipif(
    not hasattr(os, "fork") or sys.platform == "darwin",
    reason="os.fork() with reqwest/CoreFoundation is unsupported on Windows and macOS (which defaults to spawn)",
)
def test_remote_rust_fork_safe_read_and_drop(tmp_path: Path) -> None:
    arr = _sample_u32(25_000, vocab_size=131072, seed=42)
    tpk_path = tmp_path / "fork.tpk"
    expected_path = tmp_path / "expected.npy"
    np.save(expected_path, arr)
    tokpack.encode_array(arr, tpk_path, vocab_size=131072, block_tokens=1024)

    child_script = """
import gc, os, signal, sys, time
import numpy as np
import tokpack

url = sys.argv[1]
arr = np.load(sys.argv[2])

def wait_child(pid, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        got_pid, status = os.waitpid(pid, os.WNOHANG)
        if got_pid == pid:
            if os.WIFEXITED(status):
                return os.WEXITSTATUS(status)
            return -os.WTERMSIG(status)
        if time.monotonic() >= deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise RuntimeError(f"forked child {pid} hung for > {timeout}s")
        time.sleep(0.02)

remote = tokpack.open_remote(url, cache_blocks=16, backend="rust")
try:
    # Warm Tokio runtime and LRU cache in parent.
    np.testing.assert_array_equal(remote.read_range(0, 1024), arr[:1024])

    # Child 1: read a range AND drop/close the shard in the child.
    pid1 = os.fork()
    if pid1 == 0:
        code = 0
        try:
            data = remote.read_range(1024, 1024)
            if not np.array_equal(data, arr[1024:2048]):
                code = 2
            remote.close()
            del remote
            gc.collect()
        except BaseException:
            code = 3
        os._exit(code)
    rc1 = wait_child(pid1)
    assert rc1 == 0, f"child1 exited with {rc1}"

    # Child 2: do NOT read, just drop/close the inherited shard and exit.
    pid2 = os.fork()
    if pid2 == 0:
        code = 0
        try:
            remote.close()
            del remote
            gc.collect()
        except BaseException:
            code = 3
        os._exit(code)
    rc2 = wait_child(pid2)
    assert rc2 == 0, f"child2 exited with {rc2}"
finally:
    remote.close()
"""

    with _RangeFixtureServer({"fork.tpk": tpk_path}) as srv:
        url = f"{srv.base_url}/fork.tpk"
        env = dict(os.environ, NO_PROXY="127.0.0.1,localhost")
        proc = subprocess.run(
            [sys.executable, "-c", child_script, url, str(expected_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        assert proc.returncode == 0, (
            f"fork test failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )



