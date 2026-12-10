"""Read-only 1-D NumPy ``memmap``-compatible view over a compressed ``.tpk`` shard."""

from __future__ import annotations

from collections import OrderedDict
import os
import threading
from typing import Any, overload

import numpy as np

from . import TpkShard

_MAX_CACHED_SHARDS = 16
_FileSig = tuple[int, int, int, int, int]
_SHARD_CACHE: OrderedDict[str, tuple[_FileSig, TpkShard]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_PID = os.getpid()


def _stat_sig(resolved_path: str) -> _FileSig:
    st = os.stat(resolved_path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def clear_memmap_cache() -> None:
    """Clear the process-local LRU cache of opened :class:`TpkShard` instances."""
    global _CACHE_PID
    with _CACHE_LOCK:
        _SHARD_CACHE.clear()
        _CACHE_PID = os.getpid()


if hasattr(os, "register_at_fork"):

    def _at_fork_before() -> None:
        _CACHE_LOCK.acquire()

    def _at_fork_after_parent() -> None:
        _CACHE_LOCK.release()

    def _at_fork_after_child() -> None:
        global _CACHE_LOCK, _CACHE_PID
        _SHARD_CACHE.clear()
        _CACHE_PID = os.getpid()
        _CACHE_LOCK = threading.Lock()

    os.register_at_fork(
        before=_at_fork_before,
        after_in_parent=_at_fork_after_parent,
        after_in_child=_at_fork_after_child,
    )


def _get_cached_shard(path: str | os.PathLike[str]) -> TpkShard:
    global _CACHE_PID
    resolved_path = os.path.realpath(os.fspath(path))
    sig = _stat_sig(resolved_path)
    pid = os.getpid()
    with _CACHE_LOCK:
        if pid != _CACHE_PID:
            _SHARD_CACHE.clear()
            _CACHE_PID = pid
        entry = _SHARD_CACHE.get(resolved_path)
        if entry is not None:
            cached_sig, cached_shard = entry
            if cached_sig == sig:
                _SHARD_CACHE.move_to_end(resolved_path)
                return cached_shard
            del _SHARD_CACHE[resolved_path]

    shard = TpkShard(resolved_path)
    post_sig = _stat_sig(resolved_path)
    if post_sig != sig:
        return shard

    with _CACHE_LOCK:
        pid = os.getpid()
        if pid != _CACHE_PID:
            _SHARD_CACHE.clear()
            _CACHE_PID = pid
        entry = _SHARD_CACHE.get(resolved_path)
        if entry is not None:
            cached_sig, cached_shard = entry
            if cached_sig == post_sig:
                _SHARD_CACHE.move_to_end(resolved_path)
                return cached_shard
        _SHARD_CACHE[resolved_path] = (post_sig, shard)
        _SHARD_CACHE.move_to_end(resolved_path)
        while len(_SHARD_CACHE) > _MAX_CACHED_SHARDS:
            _SHARD_CACHE.popitem(last=False)
        return shard


class TpkMemmap:
    """Read-only 1-D ``np.memmap``-compatible view over a compressed ``.tpk`` shard.

    Implements ``len()``, ``.dtype``, ``.shape``, ``.ndim``, ``.size``, ``.nbytes``,
    ``__array__()``, integer indexing, and slice indexing (decoding only the blocks
    intersecting each requested slice). Does not implement write operations or the
    full ``numpy.ndarray`` method surface.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        cache: bool = True,
    ) -> None:
        self._path = os.fspath(path)
        self._cache = bool(cache)
        shard = _get_cached_shard(self._path) if self._cache else TpkShard(self._path)
        self._total_tokens = shard.total_tokens
        self._np_dtype = (
            np.dtype("<u2") if shard.dtype == "uint16" else np.dtype("<u4")
        )
        self._shard: TpkShard | None = shard
        self._pid = os.getpid()

    def _get_shard(self) -> TpkShard:
        pid = os.getpid()
        shard = self._shard
        if pid != self._pid or shard is None:
            shard = (
                _get_cached_shard(self._path)
                if self._cache
                else TpkShard(self._path)
            )
            self._shard = shard
            self._pid = pid
        return shard

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_shard"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache = bool(state.get("_cache", True))
        self._shard = None
        self._pid = -1

    @property
    def path(self) -> str:
        return self._path

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._np_dtype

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
    def shard(self) -> TpkShard:
        return self._get_shard()

    def verify(self) -> bool:
        """Verify all compressed blocks and the full-stream SHA-256 digest."""
        return self._get_shard().verify()

    def __len__(self) -> int:
        return self._total_tokens

    @overload
    def __getitem__(self, key: int | np.integer[Any]) -> np.unsignedinteger[Any]: ...

    @overload
    def __getitem__(self, key: slice) -> np.ndarray: ...

    def __getitem__(
        self, key: int | np.integer[Any] | slice
    ) -> np.unsignedinteger[Any] | np.ndarray:
        if isinstance(key, bool):
            raise TypeError("boolean indexing is not supported on TpkMemmap")

        n = self._total_tokens
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += n
            if idx < 0 or idx >= n:
                raise IndexError(f"index {key} is out of bounds for length {n}")
            return self._get_shard().read_range(idx, 1)[0]

        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            if step == 1:
                if stop <= start:
                    return np.empty(0, dtype=self._np_dtype)
                return self._get_shard().read_range(start, stop - start)
            if step > 0:
                if start >= stop:
                    return np.empty(0, dtype=self._np_dtype)
                last = start + ((stop - 1 - start) // step) * step
                span = self._get_shard().read_range(start, last - start + 1)
                return span[::step]
            # step < 0
            if start <= stop:
                return np.empty(0, dtype=self._np_dtype)
            count = (start - stop - 1) // (-step) + 1
            first = start + (count - 1) * step
            span = self._get_shard().read_range(first, start - first + 1)
            return span[::-1][:: -step]

        raise TypeError(
            f"TpkMemmap indices must be integers or slices, not {type(key).__name__}"
        )

    def __array__(
        self,
        dtype: np.typing.DTypeLike | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        arr = self._get_shard().read_all()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        return arr

    def __enter__(self) -> TpkMemmap:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def __repr__(self) -> str:
        return (
            f"TpkMemmap(path={self._path!r}, dtype={self._np_dtype!r}, "
            f"shape={self.shape!r})"
        )


def open_memmap(
    path: str | os.PathLike[str],
    *,
    cache: bool = True,
) -> TpkMemmap:
    """Open a ``.tpk`` shard as a read-only 1-D ``np.memmap``-compatible view.

    When ``cache=True`` (the default), reuses a process-local bounded LRU cache of
    opened :class:`TpkShard` instances keyed by resolved path and file stat metadata.
    """
    return TpkMemmap(path, cache=cache)
