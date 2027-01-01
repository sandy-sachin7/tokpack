"""Coalesced HTTP/S3/HF Hub range reader for remote ``.tpk`` shards."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import http.client
import os
import re
import socket
import ssl
import threading
import time
from typing import Any, Literal, overload
import urllib.parse
import weakref

import numpy as np

from . import _tokpack

RemoteBackend = Literal["auto", "rust", "python"]

_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_INITIAL_SUFFIX_BYTES = 65_536
_INITIAL_MODEL_WINDOW_BYTES = 2 * 1024 * 1024
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$", re.IGNORECASE)
_RECONNECT_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)
_LIVE_SHARDS: weakref.WeakSet[RemoteTpkShard] = weakref.WeakSet()
_FORK_HOOK_REGISTERED = False


def _after_fork_child() -> None:
    for shard in list(_LIVE_SHARDS):
        shard._reset_after_fork()


def _register_fork_hook() -> None:
    global _FORK_HOOK_REGISTERED
    if _FORK_HOOK_REGISTERED:
        return
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork_child)
    _FORK_HOOK_REGISTERED = True


@dataclass
class RemoteStats:
    """I/O and cache counters for :class:`RemoteTpkShard`."""

    requests: int = 0
    bytes_fetched: int = 0
    blocks_decoded: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


def _validate_url(url: str) -> urllib.parse.ParseResult:
    if not isinstance(url, str) or not url:
        raise ValueError("url must be a non-empty string")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported or invalid HTTP(S) URL: {url!r}")
    return parsed


def _resolve_backend(
    url: str,
    backend: str,
    *,
    allow_full_download: bool,
) -> Literal["rust", "python"]:
    if backend not in ("auto", "rust", "python"):
        raise ValueError(
            f"unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'"
        )
    has_rust = hasattr(_tokpack, "_RustRemoteShard")
    parsed = urllib.parse.urlparse(url) if isinstance(url, str) else None
    scheme = parsed.scheme.lower() if parsed is not None else ""
    if backend == "rust":
        if not has_rust:
            raise RuntimeError(
                "backend='rust' requested, but tokpack was built without the 'remote' feature"
            )
        return "rust"
    if backend == "python":
        return "python"
    if has_rust:
        if scheme in ("s3", "gs", "r2", "file"):
            return "rust"
        if scheme in ("http", "https") and not allow_full_download:
            return "rust"
    return "python"


def _request_target(parsed: urllib.parse.ParseResult) -> str:
    path = parsed.path or "/"
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


class _KeepAliveHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _KeepAliveHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _HttpRangeClient:
    """Persistent Keep-Alive HTTP/HTTPS Range client with redirect tracking."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        allow_full_download: bool = False,
        max_retries: int = 3,
        retry_backoff: float = 0.25,
        verify_etag: bool = True,
    ) -> None:
        _validate_url(url)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout!r}")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries!r}")
        if (
            isinstance(retry_backoff, bool)
            or not isinstance(retry_backoff, (int, float))
            or retry_backoff < 0
        ):
            raise ValueError(f"retry_backoff must be >= 0, got {retry_backoff!r}")

        self._target_url = url
        self._timeout = float(timeout)
        self._allow_full_download = bool(allow_full_download)
        self._max_retries = max_retries
        self._retry_backoff = float(retry_backoff)
        self._verify_etag = bool(verify_etag)
        self._etag: str | None = None
        self._expected_total_len: int | None = None
        self._headers: dict[str, str] = (
            {str(k): str(v) for k, v in headers.items()} if headers is not None else {}
        )
        self._ssl_context = ssl.create_default_context()
        self._conn: http.client.HTTPConnection | None = None
        self._conn_key: tuple[str, str] | None = None
        self._lock = threading.Lock()
        self._closed = False

        self.requests = 0
        self.bytes_fetched = 0

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
            self._conn_key = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_conn_locked()

    def _ensure_conn_locked(
        self, parsed: urllib.parse.ParseResult
    ) -> http.client.HTTPConnection:
        scheme = parsed.scheme.lower()
        key = (scheme, parsed.netloc)
        if self._conn is not None and self._conn_key == key:
            return self._conn

        self._close_conn_locked()
        host = parsed.hostname
        if not host:
            raise ValueError(f"URL missing hostname: {parsed.geturl()!r}")
        port = parsed.port
        if scheme == "https":
            conn: http.client.HTTPConnection = _KeepAliveHTTPSConnection(
                host,
                port=port,
                timeout=self._timeout,
                context=self._ssl_context,
            )
        else:
            conn = _KeepAliveHTTPConnection(
                host,
                port=port,
                timeout=self._timeout,
            )
        self._conn = conn
        self._conn_key = key
        return conn

    def _build_headers_locked(self, range_header: str) -> dict[str, str]:
        merged: dict[str, str] = {}
        seen_lower: dict[str, str] = {}
        for k, v in self._headers.items():
            kl = k.lower()
            if kl in ("range", "host", "connection"):
                continue
            if kl in seen_lower:
                del merged[seen_lower[kl]]
            seen_lower[kl] = k
            merged[k] = v
        merged["Range"] = range_header
        merged["Connection"] = "keep-alive"
        if (
            self._verify_etag
            and self._etag is not None
            and not self._etag.startswith("W/")
            and "if-match" not in seen_lower
        ):
            merged["If-Match"] = self._etag
        return merged

    def _drop_auth_headers_locked(self) -> None:
        for k in list(self._headers):
            if k.lower() in ("authorization", "proxy-authorization"):
                del self._headers[k]

    def _send_range_locked(self, range_header: str) -> tuple[int, str, Any, bytes, str]:
        if self._closed:
            raise ValueError("I/O operation on closed RemoteTpkShard")

        current_url = self._target_url
        for redirects in range(_MAX_REDIRECTS + 1):
            parsed = _validate_url(current_url)
            target = _request_target(parsed)
            req_headers = self._build_headers_locked(range_header)

            resp: http.client.HTTPResponse | None = None
            body = b""
            max_attempts = self._max_retries + 1
            for attempt in range(max_attempts):
                conn = self._ensure_conn_locked(parsed)
                try:
                    conn.request("GET", target, headers=req_headers)
                    resp = conn.getresponse()
                    self.requests += 1
                    if resp.status == 200 and not self._allow_full_download:
                        self._close_conn_locked()
                        raise OSError(
                            f"server ignored Range request ({range_header}) and returned "
                            f"HTTP 200 OK from {current_url}; pass allow_full_download=True "
                            "to permit full-body fallback"
                        )
                    body = resp.read()
                    self.bytes_fetched += len(body)
                    if resp.status in _TRANSIENT_STATUSES and attempt + 1 < max_attempts:
                        if resp.will_close or (resp.getheader("Connection") or "").lower() == "close":
                            self._close_conn_locked()
                        delay = self._retry_backoff * (2**attempt)
                        ra = resp.getheader("Retry-After")
                        if ra is not None and ra.isdigit():
                            delay = min(float(int(ra)), 5.0)
                        if delay > 0:
                            time.sleep(delay)
                        continue
                    break
                except _RECONNECT_ERRORS:
                    self._close_conn_locked()
                    if attempt + 1 >= max_attempts:
                        raise
                    delay = self._retry_backoff * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)
                except Exception:
                    self._close_conn_locked()
                    raise

            assert resp is not None
            if resp.will_close or (resp.getheader("Connection") or "").lower() == "close":
                self._close_conn_locked()

            if resp.status in _REDIRECT_STATUSES:
                if redirects >= _MAX_REDIRECTS:
                    raise OSError(
                        f"exceeded maximum HTTP redirects ({_MAX_REDIRECTS}) for {self._target_url}"
                    )
                location = resp.getheader("Location")
                if not location:
                    raise OSError(
                        f"HTTP {resp.status} redirect missing Location header from {current_url}"
                    )
                next_url = urllib.parse.urljoin(current_url, location)
                next_parsed = _validate_url(next_url)
                if (
                    next_parsed.scheme.lower(),
                    next_parsed.netloc,
                ) != (parsed.scheme.lower(), parsed.netloc):
                    self._close_conn_locked()
                    self._drop_auth_headers_locked()
                current_url = next_url
                self._target_url = next_url
                continue

            if resp.status == 412:
                raise OSError(
                    f"remote object changed mid-session (HTTP 412 Precondition Failed "
                    f"for If-Match {self._etag!r}) from {current_url}"
                )

            if resp.status in (200, 206) and self._verify_etag:
                etag_hdr = resp.getheader("ETag")
                if etag_hdr is not None:
                    etag_val = etag_hdr.strip()
                    if etag_val:
                        if self._etag is None:
                            self._etag = etag_val
                        elif etag_val != self._etag:
                            raise OSError(
                                f"remote object ETag changed mid-session "
                                f"({self._etag!r} -> {etag_val!r}) from {current_url}"
                            )

            return resp.status, resp.reason, resp, body, current_url

        raise OSError(f"exceeded maximum HTTP redirects ({_MAX_REDIRECTS})")

    def fetch_range(self, start: int, end_inclusive: int) -> bytes:
        if start < 0 or end_inclusive < start:
            raise ValueError(f"invalid byte range [{start}, {end_inclusive}]")
        expected_len = end_inclusive - start + 1
        with self._lock:
            status, reason, resp, body, req_url = self._send_range_locked(
                f"bytes={start}-{end_inclusive}"
            )

        if status == 206:
            cr = resp.getheader("Content-Range")
            if cr is not None:
                match = _CONTENT_RANGE_RE.match(cr.strip())
                if match is None:
                    raise OSError(f"unparseable Content-Range {cr!r} from {req_url}")
                cr_start = int(match.group(1))
                cr_end = int(match.group(2))
                cr_total = int(match.group(3))
                if cr_start != start or cr_end != end_inclusive:
                    raise OSError(
                        f"mismatched 206 Content-Range {cr!r} from {req_url}: "
                        f"expected bytes {start}-{end_inclusive}"
                    )
                if (
                    self._expected_total_len is not None
                    and cr_total != self._expected_total_len
                ):
                    raise OSError(
                        f"remote object size changed mid-session "
                        f"({self._expected_total_len} -> {cr_total}) from {req_url}"
                    )
            if len(body) != expected_len:
                raise OSError(
                    f"mismatched 206 Partial Content length from {req_url}: "
                    f"expected {expected_len}, got {len(body)}"
                )
            return body
        if status == 200:
            if len(body) < end_inclusive + 1:
                raise OSError(
                    f"short 200 OK body from {req_url} for bytes={start}-{end_inclusive}: "
                    f"got {len(body)} bytes"
                )
            return body[start : end_inclusive + 1]
        raise OSError(
            f"HTTP {status} {reason} fetching bytes={start}-{end_inclusive} from {req_url}"
        )

    def fetch_suffix(self, num_bytes: int) -> tuple[bytes, int]:
        if num_bytes <= 0:
            raise ValueError(f"num_bytes must be > 0, got {num_bytes}")
        with self._lock:
            status, reason, resp, body, req_url = self._send_range_locked(
                f"bytes=-{num_bytes}"
            )

        if status == 206:
            cr = resp.getheader("Content-Range")
            if not cr:
                raise OSError(
                    f"206 Partial Content missing Content-Range header from {req_url}"
                )
            match = _CONTENT_RANGE_RE.match(cr.strip())
            if match is None:
                raise OSError(f"unparseable Content-Range {cr!r} from {req_url}")
            range_start = int(match.group(1))
            range_end = int(match.group(2))
            total_len = int(match.group(3))
            if (
                range_start > range_end
                or range_end + 1 != total_len
                or len(body) != (range_end - range_start + 1)
            ):
                raise OSError(
                    f"invalid suffix Content-Range {cr!r} (body_len={len(body)}) from {req_url}"
                )
            self._expected_total_len = total_len
            return body, total_len

        if status == 200:
            total_len = len(body)
            self._expected_total_len = total_len
            tail = body[-num_bytes:] if total_len > num_bytes else body
            return tail, total_len

        raise OSError(
            f"HTTP {status} {reason} fetching suffix bytes=-{num_bytes} from {req_url}"
        )


def _contiguous_runs(indices: list[int]) -> list[tuple[int, int]]:
    """Group sorted unique block indices into inclusive contiguous ``(start, end)`` runs."""
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    run_start = indices[0]
    run_end = indices[0]
    for idx in indices[1:]:
        if idx == run_end + 1:
            run_end = idx
        else:
            runs.append((run_start, run_end))
            run_start = idx
            run_end = idx
    runs.append((run_start, run_end))
    return runs


class RemoteTpkShard:
    """Coalesced HTTP/S3/GS/R2/HF Hub range reader with bounded LRU block caching.

    Supports both the native Rust async ``object_store`` backend (``backend="rust"``)
    and the pure-stdlib HTTP Keep-Alive fallback (``backend="python"``).
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        cache_blocks: int = 64,
        timeout: float = 30.0,
        allow_full_download: bool = False,
        max_retries: int = 3,
        retry_backoff: float = 0.25,
        verify_etag: bool = True,
        backend: RemoteBackend = "auto",
        max_concurrency: int = 8,
        aws_region: str | None = None,
        aws_endpoint: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
    ) -> None:
        if isinstance(cache_blocks, bool) or not isinstance(cache_blocks, int):
            raise ValueError(
                f"cache_blocks must be an integer, got {type(cache_blocks).__name__}"
            )
        if cache_blocks < 0:
            raise ValueError(f"cache_blocks must be >= 0, got {cache_blocks}")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout!r}")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries!r}")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency!r}")

        self._url = url
        self._cache_blocks = cache_blocks
        self._pid = os.getpid()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._blocks_decoded = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._closed = False
        self._needs_reopen = False
        self._prefetch_lock = threading.Lock()
        self._prefetch_running = False
        self._rust_shard: Any | None = None
        self._rust_kwargs: dict[str, Any] | None = None
        self._client: _HttpRangeClient | None = None
        self._decoder: _tokpack._TpkBlockDecoder | None = None

        chosen = _resolve_backend(
            url, backend, allow_full_download=allow_full_download
        )
        self._backend: Literal["rust", "python"] = chosen

        if chosen == "rust":
            hdr_dict = (
                {str(k): str(v) for k, v in headers.items()}
                if headers is not None
                else None
            )
            self._rust_kwargs = {
                "headers": hdr_dict,
                "cache_blocks": cache_blocks,
                "timeout": float(timeout),
                "max_retries": max_retries,
                "max_concurrency": max_concurrency,
                "verify_etag": bool(verify_etag),
                "aws_region": aws_region,
                "aws_endpoint": aws_endpoint,
                "aws_access_key_id": aws_access_key_id,
                "aws_secret_access_key": aws_secret_access_key,
                "aws_session_token": aws_session_token,
            }
            self._rust_shard = _tokpack._RustRemoteShard(url, **self._rust_kwargs)
            self._total_tokens = int(self._rust_shard.total_tokens)
            self._num_blocks = int(self._rust_shard.num_blocks)
            self._block_tokens = int(self._rust_shard.block_tokens)
            self._np_dtype = (
                np.dtype("<u2")
                if self._rust_shard.dtype == "uint16"
                else np.dtype("<u4")
            )
        else:
            self._client = _HttpRangeClient(
                url,
                headers=headers,
                timeout=timeout,
                allow_full_download=allow_full_download,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
                verify_etag=verify_etag,
            )
            try:
                self._decoder = self._init_decoder()
            except Exception:
                self._client.close()
                raise

            self._total_tokens = self._decoder.total_tokens
            self._num_blocks = self._decoder.num_blocks
            self._block_tokens = self._decoder.block_tokens
            self._np_dtype = (
                np.dtype("<u2") if self._decoder.dtype == "uint16" else np.dtype("<u4")
            )

        _register_fork_hook()
        _LIVE_SHARDS.add(self)

    def _reset_after_fork(self) -> None:
        self._pid = os.getpid()
        self._cache_lock = threading.Lock()
        self._cache = OrderedDict()
        self._prefetch_lock = threading.Lock()
        self._prefetch_running = False
        if self._backend == "rust":
            self._rust_shard = None
            self._needs_reopen = True
        elif self._client is not None:
            self._client._lock = threading.Lock()
            self._client._conn = None
            self._client._conn_key = None

    def _ensure_rust_open(self) -> None:
        if self._backend == "rust" and self._needs_reopen:
            assert self._rust_kwargs is not None
            self._rust_shard = _tokpack._RustRemoteShard(self._url, **self._rust_kwargs)
            self._needs_reopen = False

    def _check_fork_locked(self) -> None:
        now_pid = os.getpid()
        if self._pid != now_pid:
            self._pid = now_pid
            self._cache.clear()
            if self._backend == "rust":
                self._rust_shard = None
                self._needs_reopen = True
            elif self._client is not None:
                self._client._lock = threading.Lock()
                self._client._conn = None
                self._client._conn_key = None

    def _init_decoder(self) -> _tokpack._TpkBlockDecoder:
        assert self._client is not None
        tail_bytes, file_len = self._client.fetch_suffix(_INITIAL_SUFFIX_BYTES)
        if len(tail_bytes) < 8:
            raise ValueError(
                f"remote .tpk file too small ({file_len} bytes, need at least 8)"
            )

        footer_offset = _tokpack._TpkBlockDecoder.parse_footer_offset(
            tail_bytes[-8:], file_len
        )
        tail_start = file_len - len(tail_bytes)
        if footer_offset >= tail_start:
            rel = footer_offset - tail_start
            footer_index_bytes = tail_bytes[rel : len(tail_bytes) - 8]
        else:
            footer_index_bytes = self._client.fetch_range(footer_offset, file_len - 9)

        if footer_offset == 0:
            header_and_model = b""
        elif tail_start == 0:
            header_and_model = tail_bytes[:footer_offset]
        else:
            window = min(footer_offset, _INITIAL_MODEL_WINDOW_BYTES)
            header_and_model = self._client.fetch_range(0, window - 1)

        while True:
            try:
                return _tokpack._TpkBlockDecoder(
                    header_and_model, footer_index_bytes, footer_offset, file_len
                )
            except (ValueError, OSError):
                fetched = len(header_and_model)
                if fetched >= footer_offset or fetched == 0:
                    raise
                next_window = min(footer_offset, fetched * 2)
                header_and_model += self._client.fetch_range(fetched, next_window - 1)

    @property
    def backend(self) -> Literal["rust", "python"]:
        return self._backend

    @property
    def url(self) -> str:
        return self._url

    @property
    def etag(self) -> str | None:
        if self._rust_shard is not None:
            return self._rust_shard.etag
        assert self._client is not None
        return self._client._etag

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    @property
    def block_tokens(self) -> int:
        return self._block_tokens

    @property
    def dtype(self) -> str:
        if self._rust_shard is not None:
            return self._rust_shard.dtype
        assert self._decoder is not None
        return self._decoder.dtype

    @property
    def codec(self) -> str:
        if self._rust_shard is not None:
            return self._rust_shard.codec
        assert self._decoder is not None
        return self._decoder.codec

    @property
    def vocab_size(self) -> int:
        if self._rust_shard is not None:
            return self._rust_shard.vocab_size
        assert self._decoder is not None
        return self._decoder.vocab_size

    @property
    def prob_bits(self) -> int:
        if self._rust_shard is not None:
            return self._rust_shard.prob_bits
        assert self._decoder is not None
        return self._decoder.prob_bits

    @property
    def sha256(self) -> str:
        if self._rust_shard is not None:
            return self._rust_shard.sha256
        assert self._decoder is not None
        return self._decoder.sha256

    @property
    def tensor_shape(self) -> tuple[int, ...] | None:
        """Multimodal tensor shape ``[T, Q]`` or ``[T, H, W]``, or ``None`` for 1-D shards."""
        if self._rust_shard is not None:
            shape = self._rust_shard.tensor_shape
        else:
            assert self._decoder is not None
            shape = self._decoder.tensor_shape
        return tuple(shape) if shape is not None else None

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Decode ``num_frames`` contiguous frames starting at ``start_frame`` as a shaped NumPy array."""
        self._check_open()
        tshape = self.tensor_shape
        if tshape is None:
            raise ValueError("read_frames requires a multimodal (CodecId=3) shard")
        if (
            isinstance(start_frame, bool)
            or not isinstance(start_frame, (int, np.integer))
            or isinstance(num_frames, bool)
            or not isinstance(num_frames, (int, np.integer))
        ):
            raise TypeError("start_frame and num_frames must be integers")
        sf = int(start_frame)
        nf = int(num_frames)
        total_frames = tshape[0]
        if sf < 0 or nf < 0 or sf > total_frames or sf + nf > total_frames:
            raise IndexError(
                f"frame range ({start_frame}, {num_frames}) out of bounds for shape {tshape}"
            )
        frame_stride = 1
        for d in tshape[1:]:
            frame_stride *= d
        arr = self.read_range(sf * frame_stride, nf * frame_stride)
        return arr.reshape((nf, *tshape[1:]))

    @property
    def doc_count(self) -> int | None:
        if self._rust_shard is not None:
            return self._rust_shard.doc_count
        assert self._decoder is not None
        return self._decoder.doc_count

    @property
    def doc_index_sha256(self) -> str | None:
        """SHA-256 hex digest over the ``DOC1`` ``doc_starts`` array, or ``None`` if absent."""
        if self._rust_shard is not None:
            return self._rust_shard.doc_index_sha256
        assert self._decoder is not None
        return self._decoder.doc_index_sha256

    def doc_range(self, doc_idx: int) -> tuple[int, int]:
        """Return the half-open ``(start_token, end_token)`` range for document ``doc_idx``."""
        self._check_open()
        if isinstance(doc_idx, bool) or not isinstance(doc_idx, (int, np.integer)):
            raise TypeError(
                f"doc_idx must be an integer, got {type(doc_idx).__name__}"
            )
        idx = int(doc_idx)
        if idx < 0:
            raise IndexError(f"doc_idx {doc_idx} out of range")
        if self._rust_shard is not None:
            return self._rust_shard.doc_range(idx)
        assert self._decoder is not None
        return self._decoder.doc_range(idx)

    def read_doc(self, doc_idx: int) -> np.ndarray:
        """Decode and return all tokens of document ``doc_idx``."""
        self._check_open()
        start, end = self.doc_range(doc_idx)
        return self.read_range(start, end - start)

    def prefetch_ranges(
        self,
        ranges: Sequence[tuple[int, int]],
        *,
        wait: bool = True,
    ) -> None:
        """Prefetch and decode blocks covering half-open ``(start_tok, end_tok)`` ranges.

        When ``wait=False``, schedules background prefetching and returns immediately.
        """
        self._check_open()
        normalized = [(int(s), int(e)) for s, e in ranges]
        if self._rust_shard is not None:
            self._rust_shard.prefetch_ranges(normalized, wait=wait)
            return
        if self._cache_blocks == 0 or not normalized:
            return

        def _run_python_prefetch() -> None:
            remaining = self._cache_blocks
            for s, e in normalized:
                if self._closed or remaining <= 0:
                    break
                if s >= e or s >= self._total_tokens:
                    continue
                clamped_end = min(e, self._total_tokens)
                b0 = s // self._block_tokens
                b1 = (clamped_end - 1) // self._block_tokens
                span_blocks = b1 - b0 + 1
                if span_blocks > remaining:
                    clamped_end = min(
                        clamped_end, (b0 + remaining) * self._block_tokens
                    )
                    span_blocks = remaining
                try:
                    self.read_range(s, clamped_end - s)
                except Exception:
                    if wait:
                        raise
                    break
                remaining -= span_blocks

        if wait:
            _run_python_prefetch()
            return

        with self._prefetch_lock:
            if self._prefetch_running:
                return
            self._prefetch_running = True

        def _worker() -> None:
            try:
                _run_python_prefetch()
            finally:
                with self._prefetch_lock:
                    self._prefetch_running = False

        threading.Thread(
            target=_worker, name="tokpack-prefetch", daemon=True
        ).start()

    @property
    def shape(self) -> tuple[int]:
        return (self._total_tokens,)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return self._total_tokens

    @property
    def nbytes(self) -> int:
        return self._total_tokens * self._np_dtype.itemsize

    @property
    def stats(self) -> RemoteStats:
        if self._rust_shard is not None:
            d = self._rust_shard.stats()
            return RemoteStats(
                requests=int(d["requests"]),
                bytes_fetched=int(d["bytes_fetched"]),
                blocks_decoded=int(d["blocks_decoded"]),
                cache_hits=int(d["cache_hits"]),
                cache_misses=int(d["cache_misses"]),
            )
        assert self._client is not None
        with self._cache_lock:
            return RemoteStats(
                requests=self._client.requests,
                bytes_fetched=self._client.bytes_fetched,
                blocks_decoded=self._blocks_decoded,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
            )

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("I/O operation on closed RemoteTpkShard")
        self._ensure_rust_open()

    def read_block(self, idx: int) -> np.ndarray:
        """Decode and return block ``idx`` as a writable 1-D NumPy array."""
        self._check_open()
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"block index must be an integer, got {type(idx).__name__}")
        b = int(idx)
        if b < 0 or b >= self._num_blocks:
            raise IndexError(
                f"block index {idx} out of range (num_blocks={self._num_blocks})"
            )
        blk_start = b * self._block_tokens
        blk_len = min(self._block_tokens, self._total_tokens - blk_start)
        return self.read_range(blk_start, blk_len)

    def read_range(self, start: int, length: int) -> np.ndarray:
        """Decode and return ``length`` tokens starting at ``start``."""
        self._check_open()
        if isinstance(start, bool) or not isinstance(start, (int, np.integer)):
            raise TypeError(f"start must be an integer, got {type(start).__name__}")
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
            raise TypeError(f"length must be an integer, got {type(length).__name__}")

        s = int(start)
        n = int(length)
        if s < 0 or n < 0 or s > self._total_tokens or s + n > self._total_tokens:
            raise IndexError(
                f"range ({start}, {length}) out of bounds for total_tokens={self._total_tokens}"
            )
        if n == 0:
            return np.empty(0, dtype=self._np_dtype)

        if self._rust_shard is not None:
            raw = self._rust_shard.read_range_bytes(s, n)
            return np.frombuffer(raw, dtype=self._np_dtype)

        assert self._decoder is not None
        assert self._client is not None

        b0 = s // self._block_tokens
        b1 = (s + n - 1) // self._block_tokens

        blocks: dict[int, np.ndarray] = {}
        missing: list[int] = []
        with self._cache_lock:
            self._check_open()
            self._check_fork_locked()
            hits = 0
            misses = 0
            for b in range(b0, b1 + 1):
                cached = self._cache.get(b) if self._cache_blocks > 0 else None
                if cached is not None:
                    self._cache.move_to_end(b)
                    blocks[b] = cached
                    hits += 1
                else:
                    missing.append(b)
                    misses += 1
            self._cache_hits += hits
            self._cache_misses += misses

        decoded_missing: dict[int, np.ndarray] = {}
        for run_start, run_end in _contiguous_runs(missing):
            byte_start = self._decoder.block_byte_range(run_start)[0]
            byte_end_excl = self._decoder.block_byte_range(run_end)[1]
            payload = (
                self._client.fetch_range(byte_start, byte_end_excl - 1)
                if byte_end_excl > byte_start
                else b""
            )
            mv = memoryview(payload)
            try:
                for b in range(run_start, run_end + 1):
                    bs, be = self._decoder.block_byte_range(b)
                    raw_blk = self._decoder.decode_block_bytes(
                        b, mv[bs - byte_start : be - byte_start]
                    )
                    decoded_missing[b] = np.frombuffer(raw_blk, dtype=self._np_dtype)
            finally:
                mv.release()

        if decoded_missing:
            with self._cache_lock:
                self._check_fork_locked()
                self._blocks_decoded += len(decoded_missing)
                if self._cache_blocks > 0:
                    for b, arr in decoded_missing.items():
                        self._cache[b] = arr
                        self._cache.move_to_end(b)
                    while len(self._cache) > self._cache_blocks:
                        self._cache.popitem(last=False)
            blocks.update(decoded_missing)

        if b0 == b1:
            rel_start = s - b0 * self._block_tokens
            return np.array(blocks[b0][rel_start : rel_start + n], copy=True)

        out = np.empty(n, dtype=self._np_dtype)
        pos = 0
        for b in range(b0, b1 + 1):
            blk = blocks[b]
            blk_tok_start = b * self._block_tokens
            bs = max(0, s - blk_tok_start)
            be = min(len(blk), s + n - blk_tok_start)
            cnt = be - bs
            out[pos : pos + cnt] = blk[bs:be]
            pos += cnt
        return out

    def __len__(self) -> int:
        return self._total_tokens

    @overload
    def __getitem__(self, key: int | np.integer[Any]) -> np.unsignedinteger[Any]: ...

    @overload
    def __getitem__(self, key: slice) -> np.ndarray: ...

    def __getitem__(
        self, key: int | np.integer[Any] | slice
    ) -> np.unsignedinteger[Any] | np.ndarray:
        self._check_open()
        if isinstance(key, bool):
            raise TypeError("boolean indexing is not supported on RemoteTpkShard")

        n = self._total_tokens
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += n
            if idx < 0 or idx >= n:
                raise IndexError(f"index {key} is out of bounds for length {n}")
            return self.read_range(idx, 1)[0]

        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            if step == 1:
                if stop <= start:
                    return np.empty(0, dtype=self._np_dtype)
                return self.read_range(start, stop - start)
            if step > 0:
                if start >= stop:
                    return np.empty(0, dtype=self._np_dtype)
                last = start + ((stop - 1 - start) // step) * step
                span = self.read_range(start, last - start + 1)
                return span[::step]
            if start <= stop:
                return np.empty(0, dtype=self._np_dtype)
            count = (start - stop - 1) // (-step) + 1
            first = start + (count - 1) * step
            span = self.read_range(first, start - first + 1)
            return span[::-1][::-step]

        raise TypeError(
            f"RemoteTpkShard indices must be integers or slices, not {type(key).__name__}"
        )

    def __array__(
        self,
        dtype: np.typing.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        arr = self.read_range(0, self._total_tokens)
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        return arr

    def close(self) -> None:
        with self._cache_lock:
            self._closed = True
            self._cache.clear()
        if self._rust_shard is not None:
            self._rust_shard.clear_cache()
        if self._client is not None:
            self._client.close()

    def __enter__(self) -> RemoteTpkShard:
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"RemoteTpkShard(url={self._url!r}, backend={self._backend!r}, "
            f"dtype={self.dtype!r}, total_tokens={self._total_tokens}, "
            f"num_blocks={self._num_blocks})"
        )


def open_remote(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    cache_blocks: int = 64,
    timeout: float = 30.0,
    allow_full_download: bool = False,
    max_retries: int = 3,
    retry_backoff: float = 0.25,
    verify_etag: bool = True,
    backend: RemoteBackend = "auto",
    max_concurrency: int = 8,
    aws_region: str | None = None,
    aws_endpoint: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
) -> RemoteTpkShard:
    """Open a remote ``.tpk`` shard using coalesced byte-range reads."""
    return RemoteTpkShard(
        url,
        headers=headers,
        cache_blocks=cache_blocks,
        timeout=timeout,
        allow_full_download=allow_full_download,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        verify_etag=verify_etag,
        backend=backend,
        max_concurrency=max_concurrency,
        aws_region=aws_region,
        aws_endpoint=aws_endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
    )
