"""Block-indexed token-native lossless compression bindings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import importlib.util
import os
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from . import _tokpack

if TYPE_CHECKING:
    from .dataset import TpkDataset as TpkDataset

DtypeName = Literal["uint16", "uint32"]
CodecName = Literal["bigram_lz", "rans_order0"]
_U32_LIMIT = 1 << 32


def _validate_codec(codec: str) -> None:
    if codec not in ("bigram_lz", "rans_order0"):
        raise ValueError(
            f"unsupported codec {codec!r}; expected 'bigram_lz' or 'rans_order0'"
        )


def _validate_u32_param(name: str, value: int, *, min_value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_value or value >= _U32_LIMIT:
        raise ValueError(f"{name} must be in [{min_value}, 2**32), got {value}")


def _validate_encode_params(vocab_size: int, block_tokens: int) -> None:
    _validate_u32_param("vocab_size", vocab_size, min_value=0)
    _validate_u32_param("block_tokens", block_tokens, min_value=1)


def encode_bin(
    src_bin: str | os.PathLike[str],
    dst_tpk: str | os.PathLike[str],
    dtype: DtypeName,
    vocab_size: int,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
) -> dict[str, Any]:
    """Encode a raw little-endian token ``.bin`` file into a ``.tpk`` shard."""
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)
    return _tokpack.encode_bin(
        os.fspath(src_bin),
        os.fspath(dst_tpk),
        dtype,
        vocab_size,
        block_tokens,
        codec,
    )


def encode_array(
    arr: np.ndarray,
    dst_tpk: str | os.PathLike[str],
    vocab_size: int,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
) -> dict[str, Any]:
    """Encode a 1-D ``uint16`` or ``uint32`` NumPy array into a ``.tpk`` shard."""
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"expected numpy.ndarray, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got {arr.ndim}-D")
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)

    if arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
        dtype_name: DtypeName = "uint16"
        le_dtype = np.dtype("<u2")
    elif arr.dtype.kind == "u" and arr.dtype.itemsize == 4:
        dtype_name = "uint32"
        le_dtype = np.dtype("<u4")
    else:
        raise ValueError(f"expected uint16 or uint32 dtype, got {arr.dtype}")

    arr_le = np.ascontiguousarray(arr, dtype=le_dtype)
    mv = memoryview(arr_le).cast("B")
    return _tokpack.encode_bytes(
        mv,
        os.fspath(dst_tpk),
        dtype_name,
        vocab_size,
        block_tokens,
        codec,
    )


def encode_hf_dataset(
    dataset: Iterable[Mapping[str, Any]],
    dst_tpk: str | os.PathLike[str],
    vocab_size: int,
    *,
    column: str = "input_ids",
    dtype: DtypeName | None = None,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    """Pack token sequences from a Hugging Face ``Dataset`` (or dict iterable) into a ``.tpk`` shard."""
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)

    if dtype is None:
        dtype_name: DtypeName = "uint16" if vocab_size <= 65536 else "uint32"
    elif dtype in ("uint16", "uint32"):
        dtype_name = dtype
    else:
        raise ValueError(f"unsupported dtype {dtype!r}; expected 'uint16' or 'uint32'")

    if dtype_name == "uint16" and vocab_size > 65536:
        raise ValueError(f"vocab_size {vocab_size} exceeds uint16 range; pass dtype='uint32'")

    np_dtype = np.dtype("<u2") if dtype_name == "uint16" else np.dtype("<u4")
    eos_arr: np.ndarray | None = None
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
            raise ValueError(
                f"eos_token_id must be an integer, got {type(eos_token_id).__name__}"
            )
        if eos_token_id < 0 or eos_token_id >= vocab_size:
            raise ValueError(
                f"eos_token_id {eos_token_id} out of range [0, {vocab_size})"
            )
        eos_arr = np.array([eos_token_id], dtype=np_dtype)

    chunks: list[np.ndarray] = []
    for row in dataset:
        if column not in row:
            raise KeyError(f"column {column!r} not found in dataset row")
        seq = np.asarray(row[column])
        if seq.size == 0:
            continue
        if seq.ndim != 1:
            raise ValueError(
                f"expected 1-D token sequence in column {column!r}, got {seq.ndim}-D"
            )
        if not np.issubdtype(seq.dtype, np.integer):
            raise ValueError(
                f"expected integer token IDs in column {column!r}, got {seq.dtype}"
            )
        min_val = int(seq.min())
        max_val = int(seq.max())
        if min_val < 0 or max_val >= vocab_size:
            raise ValueError(
                f"token ID out of range [0, {vocab_size}): min={min_val}, max={max_val}"
            )
        chunks.append(np.ascontiguousarray(seq, dtype=np_dtype))
        if eos_arr is not None:
            chunks.append(eos_arr)

    combined = np.concatenate(chunks) if chunks else np.empty(0, dtype=np_dtype)
    return encode_array(
        combined,
        dst_tpk,
        vocab_size=vocab_size,
        block_tokens=block_tokens,
        codec=codec,
    )


class TpkShard:
    """Memory-mapped random-access reader for a ``.tpk`` shard."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = os.fspath(path)
        self._reader = _tokpack._TpkReader(self._path)
        self._np_dtype = (
            np.dtype("<u2") if self._reader.dtype == "uint16" else np.dtype("<u4")
        )

    @property
    def path(self) -> str:
        return self._path

    @property
    def total_tokens(self) -> int:
        return self._reader.total_tokens

    @property
    def num_blocks(self) -> int:
        return self._reader.num_blocks

    @property
    def block_tokens(self) -> int:
        return self._reader.block_tokens

    @property
    def dtype(self) -> str:
        return self._reader.dtype

    @property
    def codec(self) -> str:
        return self._reader.codec

    @property
    def vocab_size(self) -> int:
        return self._reader.vocab_size

    @property
    def prob_bits(self) -> int:
        return self._reader.prob_bits

    @property
    def sha256(self) -> str:
        return self._reader.sha256

    def read_block(self, idx: int) -> np.ndarray:
        """Decode and return block ``idx`` as a writable 1-D NumPy array."""
        if idx < 0 or idx >= (1 << 64):
            raise IndexError(f"block index {idx} out of range")
        buf = self._reader.read_block_bytes(idx)
        return np.frombuffer(buf, dtype=self._np_dtype)

    def read_range(self, start: int, length: int) -> np.ndarray:
        """Decode and return ``length`` tokens starting at ``start``."""
        if start < 0 or length < 0 or start >= (1 << 64) or length >= (1 << 64):
            raise IndexError(f"range ({start}, {length}) out of bounds")
        buf = self._reader.read_range_bytes(start, length)
        return np.frombuffer(buf, dtype=self._np_dtype)

    def read_all(self) -> np.ndarray:
        """Decode and return all tokens in the shard."""
        buf = self._reader.read_all_bytes()
        return np.frombuffer(buf, dtype=self._np_dtype)

    def verify(self) -> bool:
        """Verify all compressed blocks and the full-stream SHA-256 digest."""
        return self._reader.verify()

    def __repr__(self) -> str:
        return (
            f"TpkShard(path={self._path!r}, dtype={self.dtype!r}, "
            f"total_tokens={self.total_tokens}, num_blocks={self.num_blocks})"
        )


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ValueError:
        return False


from .memmap import TpkMemmap, open_memmap

__all__ = [
    "encode_bin",
    "encode_array",
    "encode_hf_dataset",
    "TpkShard",
    "TpkMemmap",
    "open_memmap",
]
if _torch_available():
    __all__.append("TpkDataset")


def __getattr__(name: str) -> Any:
    if name == "TpkDataset":
        try:
            from .dataset import TpkDataset
        except ModuleNotFoundError as exc:
            if exc.name == "torch" or (exc.name is not None and exc.name.startswith("torch.")):
                raise AttributeError(
                    f"module {__name__!r} has no attribute {name!r} "
                    "(requires optional dependency 'torch')"
                ) from exc
            raise
        except ImportError as exc:
            if not _torch_available():
                raise AttributeError(
                    f"module {__name__!r} has no attribute {name!r} "
                    "(requires optional dependency 'torch')"
                ) from exc
            raise

        globals()["TpkDataset"] = TpkDataset
        return TpkDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
