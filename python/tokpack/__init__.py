"""Block-indexed token-native lossless compression bindings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import importlib.util
import operator
import os
import tempfile
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from . import _tokpack

if TYPE_CHECKING:
    from .dataset import TpkDataset as TpkDataset

DtypeName = Literal["uint16", "uint32"]
CodecName = Literal["bigram_lz", "rans_order0", "multimodal_rvq"]
_U32_LIMIT = 1 << 32
_HF_SPOOL_CHUNK_TOKENS = 65_536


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


def _normalize_doc_lengths(doc_lengths: Any) -> list[int] | None:
    if doc_lengths is None:
        return None
    if isinstance(doc_lengths, (str, bytes, bytearray)):
        raise ValueError("doc_lengths must be an iterable of non-negative integers")
    out: list[int] = []
    for value in doc_lengths:
        if isinstance(value, bool):
            raise ValueError("doc_lengths entries must be integers, got bool")
        try:
            length = operator.index(value)
        except TypeError as exc:
            raise ValueError(
                f"doc_lengths entries must be integers, got {type(value).__name__}"
            ) from exc
        if length < 0 or length >= _U32_LIMIT:
            raise ValueError(
                f"doc_lengths entry {length} out of range [0, 2**32)"
            )
        out.append(length)
    return out


def encode_bin(
    src_bin: str | os.PathLike[str],
    dst_tpk: str | os.PathLike[str],
    dtype: DtypeName,
    vocab_size: int,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
    doc_lengths: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Encode a raw little-endian token ``.bin`` file into a ``.tpk`` shard."""
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)
    normalized_docs = _normalize_doc_lengths(doc_lengths)
    return _tokpack.encode_bin(
        os.fspath(src_bin),
        os.fspath(dst_tpk),
        dtype,
        vocab_size,
        block_tokens,
        codec,
        normalized_docs,
    )


def encode_array(
    arr: np.ndarray,
    dst_tpk: str | os.PathLike[str],
    vocab_size: int,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
    doc_lengths: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Encode a 1-D ``uint16`` or ``uint32`` NumPy array into a ``.tpk`` shard."""
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"expected numpy.ndarray, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got {arr.ndim}-D")
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)
    normalized_docs = _normalize_doc_lengths(doc_lengths)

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
        normalized_docs,
    )


def encode_multimodal(
    array: np.ndarray,
    path: str | os.PathLike[str],
    *,
    vocab_size: int | None = None,
    block_frames: int = 256,
    doc_lengths: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Encode a 2-D ``[T, Q]`` or 3-D ``[T, H, W]`` ``uint16``/``uint32`` array with ``CodecId=3``."""
    if not isinstance(array, np.ndarray):
        raise ValueError(f"expected numpy.ndarray, got {type(array).__name__}")
    if array.ndim not in (2, 3):
        raise ValueError(
            f"expected 2-D [T, Q] or 3-D [T, H, W] array, got {array.ndim}-D"
        )
    if array.dtype.kind == "u" and array.dtype.itemsize == 2:
        dtype_name: DtypeName = "uint16"
        le_dtype = np.dtype("<u2")
    elif array.dtype.kind == "u" and array.dtype.itemsize == 4:
        dtype_name = "uint32"
        le_dtype = np.dtype("<u4")
    else:
        raise ValueError(f"expected uint16 or uint32 dtype, got {array.dtype}")

    _validate_u32_param("block_frames", block_frames, min_value=1)
    if vocab_size is None:
        vocab_size = int(array.max()) + 1 if array.size > 0 else 0
    _validate_u32_param("vocab_size", vocab_size, min_value=0)
    normalized_docs = _normalize_doc_lengths(doc_lengths)

    arr_le = np.ascontiguousarray(array, dtype=le_dtype)
    mv = memoryview(arr_le).cast("B")
    return _tokpack.encode_multimodal_bytes(
        mv,
        os.fspath(path),
        dtype_name,
        list(arr_le.shape),
        vocab_size,
        block_frames,
        normalized_docs,
    )


def _prepare_hf_encode_params(
    vocab_size: int,
    dtype: DtypeName | None,
    block_tokens: int,
    codec: CodecName,
    eos_token_id: int | None,
) -> tuple[DtypeName, np.dtype[Any], np.ndarray | None]:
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
    return dtype_name, np_dtype, eos_arr


def _iter_hf_token_chunks(
    dataset: Iterable[Mapping[str, Any]],
    column: str,
    vocab_size: int,
    np_dtype: np.dtype[Any],
    eos_arr: np.ndarray | None,
) -> Iterable[np.ndarray]:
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
        yield np.ascontiguousarray(seq, dtype=np_dtype)
        if eos_arr is not None:
            yield eos_arr


def _iter_hf_documents(
    dataset: Iterable[Mapping[str, Any]],
    column: str,
    vocab_size: int,
    np_dtype: np.dtype[Any],
    eos_arr: np.ndarray | None,
) -> Iterable[np.ndarray]:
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
        seq_arr = np.ascontiguousarray(seq, dtype=np_dtype)
        if eos_arr is None:
            yield seq_arr
        else:
            yield np.concatenate((seq_arr, eos_arr))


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
    temp_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Pack token sequences from a Hugging Face ``Dataset`` (or dict iterable) into a ``.tpk`` shard.

    Rows are validated and spooled incrementally to a temporary ``.bin`` file in
    bounded memory (~O(1) Python heap usage during iteration), then encoded via
    :func:`encode_bin`. Note that :func:`encode_bin` loads the single shard into
    memory during model construction; for corpora larger than available RAM, use
    :func:`encode_hf_shards`.
    """
    dtype_name, np_dtype, eos_arr = _prepare_hf_encode_params(
        vocab_size, dtype, block_tokens, codec, eos_token_id
    )

    dst_path = os.fspath(dst_tpk)
    dst_parent = os.path.dirname(os.path.abspath(dst_path))
    if not os.path.isdir(dst_parent):
        raise FileNotFoundError(
            f"destination parent directory does not exist: {dst_parent}"
        )
    if os.path.isdir(dst_path):
        raise IsADirectoryError(f"destination path is a directory: {dst_path}")

    spool_dir = os.fspath(temp_dir) if temp_dir is not None else dst_parent

    spool_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".tokpack_spool_",
            suffix=".bin",
            dir=spool_dir,
            delete=False,
        ) as spool_file:
            spool_path = spool_file.name
            buf: list[np.ndarray] = []
            buf_tokens = 0
            chunk: np.ndarray | None = None
            combined: np.ndarray | None = None
            for chunk in _iter_hf_token_chunks(
                dataset, column, vocab_size, np_dtype, eos_arr
            ):
                buf.append(chunk)
                buf_tokens += chunk.size
                if buf_tokens >= _HF_SPOOL_CHUNK_TOKENS:
                    combined = buf[0] if len(buf) == 1 else np.concatenate(buf)
                    spool_file.write(memoryview(combined).cast("B"))
                    combined = None
                    buf.clear()
                    buf_tokens = 0
            if buf:
                combined = buf[0] if len(buf) == 1 else np.concatenate(buf)
                spool_file.write(memoryview(combined).cast("B"))
                combined = None
                buf.clear()
            chunk = None

        return encode_bin(
            spool_path,
            dst_path,
            dtype_name,
            vocab_size,
            block_tokens=block_tokens,
            codec=codec,
        )
    finally:
        if spool_path is not None:
            try:
                os.unlink(spool_path)
            except FileNotFoundError:
                pass


def encode_hf_shards(
    dataset: Iterable[Mapping[str, Any]],
    output_dir: str | os.PathLike[str],
    vocab_size: int,
    *,
    shard_tokens: int = 100_000_000,
    prefix: str = "shard",
    column: str = "input_ids",
    dtype: DtypeName | None = None,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
    eos_token_id: int | None = None,
    embed_docs: bool = True,
) -> list[dict[str, Any]]:
    """Stream token sequences into fixed-capacity ``.tpk`` shards under ``output_dir``.

    Buffers at most ``shard_tokens`` tokens in memory at a time, flushing each
    full shard to ``<prefix>_<index:05d>.tpk`` before continuing. When
    ``embed_docs`` is true, each row's token length (excluding empty rows and
    splitting documents that cross shard boundaries) is embedded as ``DOC1``.
    Returns the metadata list for all written shards, or ``[]`` if zero tokens
    were yielded.
    """
    if isinstance(shard_tokens, bool) or not isinstance(shard_tokens, int):
        raise ValueError(
            f"shard_tokens must be an integer, got {type(shard_tokens).__name__}"
        )
    if shard_tokens < 1:
        raise ValueError(f"shard_tokens must be >= 1, got {shard_tokens}")
    if not isinstance(prefix, str) or not prefix or "/" in prefix or "\\" in prefix:
        raise ValueError(
            f"prefix must be a non-empty string without path separators, got {prefix!r}"
        )

    _, np_dtype, eos_arr = _prepare_hf_encode_params(
        vocab_size, dtype, block_tokens, codec, eos_token_id
    )
    out_dir = os.fspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    small_buf: list[np.ndarray] = []
    small_tokens = 0
    shard_parts: list[np.ndarray] = []
    shard_docs: list[int] = []
    shard_buf_tokens = 0
    shard_idx = 0
    metas: list[dict[str, Any]] = []
    written_paths: list[str] = []

    def _coalesce_small() -> None:
        nonlocal small_tokens
        if small_buf:
            shard_parts.append(
                small_buf[0] if len(small_buf) == 1 else np.concatenate(small_buf)
            )
            small_buf.clear()
            small_tokens = 0

    def _flush_shard() -> None:
        nonlocal shard_buf_tokens, shard_idx
        _coalesce_small()
        if not shard_parts:
            return
        combined = (
            shard_parts[0] if len(shard_parts) == 1 else np.concatenate(shard_parts)
        )
        shard_parts.clear()
        shard_buf_tokens = 0
        dst_tpk = os.path.join(out_dir, f"{prefix}_{shard_idx:05d}.tpk")
        written_paths.append(dst_tpk)
        docs_for_shard = list(shard_docs) if embed_docs else None
        shard_docs.clear()
        metas.append(
            encode_array(
                combined,
                dst_tpk,
                vocab_size=vocab_size,
                block_tokens=block_tokens,
                codec=codec,
                doc_lengths=docs_for_shard,
            )
        )
        shard_idx += 1

    try:
        if embed_docs:
            stream: Iterable[np.ndarray] = _iter_hf_documents(
                dataset, column, vocab_size, np_dtype, eos_arr
            )
        else:
            stream = _iter_hf_token_chunks(
                dataset, column, vocab_size, np_dtype, eos_arr
            )
        for chunk in stream:
            offset = 0
            chunk_len = chunk.size
            while offset < chunk_len:
                take = min(chunk_len - offset, shard_tokens - shard_buf_tokens)
                piece = chunk[offset : offset + take]
                if take < chunk_len:
                    piece = np.array(piece, copy=True)
                small_buf.append(piece)
                small_tokens += take
                shard_buf_tokens += take
                if embed_docs:
                    shard_docs.append(take)
                offset += take
                if shard_buf_tokens == shard_tokens:
                    _flush_shard()
                elif small_tokens >= _HF_SPOOL_CHUNK_TOKENS:
                    _coalesce_small()

        _flush_shard()
        return metas
    except BaseException:
        for path in written_paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        raise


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

    @property
    def tensor_shape(self) -> tuple[int, ...] | None:
        """Multimodal tensor shape ``[T, Q]`` or ``[T, H, W]``, or ``None`` for 1-D shards."""
        shape = self._reader.tensor_shape
        return tuple(shape) if shape is not None else None

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Decode ``num_frames`` contiguous frames starting at ``start_frame`` as a shaped NumPy array."""
        tshape = self.tensor_shape
        if tshape is None:
            raise ValueError("read_frames requires a multimodal (CodecId=3) shard")
        if (
            isinstance(start_frame, bool)
            or not isinstance(start_frame, int)
            or isinstance(num_frames, bool)
            or not isinstance(num_frames, int)
        ):
            raise TypeError("start_frame and num_frames must be integers")
        if start_frame < 0 or num_frames < 0:
            raise IndexError(
                f"frame range ({start_frame}, {num_frames}) out of bounds for shape {tshape}"
            )
        buf = self._reader.read_frames_bytes(start_frame, num_frames)
        arr = np.frombuffer(buf, dtype=self._np_dtype)
        return arr.reshape((num_frames, *tshape[1:]))

    @property
    def doc_count(self) -> int | None:
        """Number of embedded documents, or ``None`` when no ``DOC1`` index is present."""
        return self._reader.doc_count

    @property
    def doc_index_sha256(self) -> str | None:
        """SHA-256 hex digest over the ``DOC1`` ``doc_starts`` array, or ``None`` if absent."""
        return self._reader.doc_index_sha256

    def doc_range(self, idx: int) -> tuple[int, int]:
        """Return the ``(start, end)`` token range of document ``idx``."""
        if idx < 0 or idx >= (1 << 64):
            raise IndexError(f"document index {idx} out of range")
        return self._reader.doc_range(idx)

    def read_doc(self, idx: int) -> np.ndarray:
        """Decode and return document ``idx`` as a writable 1-D NumPy array."""
        if idx < 0 or idx >= (1 << 64):
            raise IndexError(f"document index {idx} out of range")
        buf = self._reader.read_doc_bytes(idx)
        return np.frombuffer(buf, dtype=self._np_dtype)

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


from .engine import DistributedTpkLoader, TpkMixSource
from .memmap import TpkMemmap, clear_memmap_cache, open_memmap
from .remote import RemoteStats, RemoteTpkShard, open_remote

__all__ = [
    "encode_bin",
    "encode_array",
    "encode_multimodal",
    "encode_hf_dataset",
    "encode_hf_shards",
    "TpkShard",
    "TpkMemmap",
    "open_memmap",
    "clear_memmap_cache",
    "RemoteTpkShard",
    "RemoteStats",
    "open_remote",
    "TpkMixSource",
    "DistributedTpkLoader",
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
