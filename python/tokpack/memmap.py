"""Read-only NumPy ``memmap``-compatible view over a compressed ``.tpk`` shard."""

from __future__ import annotations

import os
from typing import Any, overload

import numpy as np

from . import TpkShard


class TpkMemmap:
    """Drop-in read-only replacement for ``np.memmap`` over a ``.tpk`` token shard.

    Supports ``len()``, ``.dtype``, ``.shape``, integer indexing, and slice indexing
    by decoding only the blocks intersecting each requested slice.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = os.fspath(path)
        shard = TpkShard(self._path)
        self._total_tokens = shard.total_tokens
        self._np_dtype = (
            np.dtype("<u2") if shard.dtype == "uint16" else np.dtype("<u4")
        )
        self._shard: TpkShard | None = shard
        self._pid = os.getpid()

    def _get_shard(self) -> TpkShard:
        pid = os.getpid()
        if pid != self._pid or self._shard is None:
            self._shard = TpkShard(self._path)
            self._pid = pid
        return self._shard

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_shard"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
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


def open_memmap(path: str | os.PathLike[str]) -> TpkMemmap:
    """Open a ``.tpk`` shard as a read-only ``np.memmap``-compatible array."""
    return TpkMemmap(path)
