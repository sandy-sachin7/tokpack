"""Lossless two-way converter between Megatron-LM ``.bin``/``.idx`` and ``.tpk`` shards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import os
import struct
import tempfile
from typing import Any, BinaryIO

import numpy as np

from . import (
    CodecName,
    TpkShard,
    _validate_codec,
    _validate_encode_params,
    encode_bin,
)

MEGATRON_IDX_MAGIC = b"MMIDIDX\x00\x00"
MEGATRON_IDX_VERSION = 1

DTYPE_CODE_INT32 = 4
DTYPE_CODE_INT64 = 5
DTYPE_CODE_UINT16 = 8

_IDX_HEADER_STRUCT = struct.Struct("<9sQBQQ")
_STREAM_CHUNK_TOKENS = 1_048_576
_INT32_LIMIT = 1 << 31
_UINT16_LIMIT = 1 << 16
_UINT32_LIMIT = 1 << 32

_DTYPE_CODE_TO_NP: dict[int, np.dtype[Any]] = {
    DTYPE_CODE_UINT16: np.dtype("<u2"),
    DTYPE_CODE_INT32: np.dtype("<i4"),
    DTYPE_CODE_INT64: np.dtype("<i8"),
}

_DTYPE_NAME_TO_CODE: dict[str, int] = {
    "uint16": DTYPE_CODE_UINT16,
    "int32": DTYPE_CODE_INT32,
    "int64": DTYPE_CODE_INT64,
}


@dataclass
class MegatronIndex:
    """Parsed metadata from a Megatron-LM ``MMapIndexedDataset`` ``.idx`` file."""

    version: int
    dtype_code: int
    np_dtype: np.dtype[Any]
    sequence_count: int
    document_count: int
    sequence_lengths: np.ndarray
    sequence_pointers: np.ndarray
    document_indices: np.ndarray
    total_tokens: int


def _normalize_prefix(prefix: str | os.PathLike[str]) -> str:
    path = os.fspath(prefix)
    if path.endswith(".bin") or path.endswith(".idx"):
        path = path[:-4]
    if not path:
        raise ValueError("Megatron dataset prefix must not be empty")
    return path


def _validate_dtype_code(dtype_code: int) -> np.dtype[Any]:
    if isinstance(dtype_code, bool) or not isinstance(dtype_code, int):
        raise ValueError(
            f"Megatron dtype_code must be an int, got {type(dtype_code).__name__}"
        )
    np_dtype = _DTYPE_CODE_TO_NP.get(dtype_code)
    if np_dtype is None:
        raise ValueError(
            f"unsupported Megatron .idx dtype_code {dtype_code}; "
            "supported codes are 8 (uint16), 4 (int32), and 5 (int64)"
        )
    return np_dtype


def _resolve_target_dtype(
    shard_dtype: str, megatron_dtype: str | int | np.dtype[Any] | None
) -> tuple[int, np.dtype[Any]]:
    if megatron_dtype is None:
        code = DTYPE_CODE_UINT16 if shard_dtype == "uint16" else DTYPE_CODE_INT32
        return code, _DTYPE_CODE_TO_NP[code]

    if isinstance(megatron_dtype, int) and not isinstance(megatron_dtype, bool):
        return megatron_dtype, _validate_dtype_code(megatron_dtype)

    if isinstance(megatron_dtype, np.dtype):
        name = megatron_dtype.name
    elif isinstance(megatron_dtype, str):
        name = megatron_dtype
    else:
        raise ValueError(
            f"unsupported megatron_dtype {megatron_dtype!r}; "
            "expected 'uint16', 'int32', 'int64', or dtype code 8/4/5"
        )

    code = _DTYPE_NAME_TO_CODE.get(name)
    if code is None:
        raise ValueError(
            f"unsupported megatron_dtype {megatron_dtype!r}; "
            "expected 'uint16', 'int32', or 'int64'"
        )
    return code, _DTYPE_CODE_TO_NP[code]


def _write_atomic(dst_path: str, write_fn: Callable[[BinaryIO], None]) -> None:
    abs_dst = os.path.abspath(dst_path)
    parent = os.path.dirname(abs_dst)
    if not os.path.isdir(parent):
        raise FileNotFoundError(f"destination parent directory does not exist: {parent}")
    if os.path.isdir(abs_dst):
        raise IsADirectoryError(f"destination path is a directory: {dst_path}")

    base = os.path.basename(abs_dst)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{base}.tokpack_tmp_",
            dir=parent,
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            write_fn(tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dst_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass


def _megatron_document_lengths(index: MegatronIndex) -> list[int]:
    if index.sequence_count == 0:
        return []
    prefix = np.zeros(index.sequence_count + 1, dtype=np.int64)
    if index.sequence_count > 0:
        np.cumsum(index.sequence_lengths.astype(np.int64), out=prefix[1:])
    cuts = {0, index.sequence_count}
    for boundary in index.document_indices:
        value = int(boundary)
        if 0 <= value <= index.sequence_count:
            cuts.add(value)
    ordered = sorted(cuts)
    lengths = [int(prefix[b] - prefix[a]) for a, b in zip(ordered, ordered[1:])]
    return [length for length in lengths if length > 0]


def _validate_and_pack_index(index: MegatronIndex) -> bytes:
    if index.version != MEGATRON_IDX_VERSION:
        raise ValueError(
            f"unsupported Megatron .idx version {index.version}; expected {MEGATRON_IDX_VERSION}"
        )
    expected_np_dtype = _validate_dtype_code(index.dtype_code)
    if np.dtype(index.np_dtype) != expected_np_dtype:
        raise ValueError(
            f"MegatronIndex.np_dtype {index.np_dtype!r} does not match dtype_code "
            f"{index.dtype_code} ({expected_np_dtype!r})"
        )
    if index.sequence_count < 0 or index.document_count < 0:
        raise ValueError("sequence_count and document_count must be non-negative")

    raw_lengths = np.asarray(index.sequence_lengths)
    raw_pointers = np.asarray(index.sequence_pointers)
    raw_docs = np.asarray(index.document_indices)

    if raw_lengths.ndim != 1 or raw_lengths.size != index.sequence_count:
        raise ValueError(
            f"sequence_lengths must be 1-D with length {index.sequence_count}"
        )
    if raw_pointers.ndim != 1 or raw_pointers.size != index.sequence_count:
        raise ValueError(
            f"sequence_pointers must be 1-D with length {index.sequence_count}"
        )
    if raw_docs.ndim != 1 or raw_docs.size != index.document_count:
        raise ValueError(
            f"document_indices must be 1-D with length {index.document_count}"
        )

    for name, arr in (
        ("sequence_lengths", raw_lengths),
        ("sequence_pointers", raw_pointers),
        ("document_indices", raw_docs),
    ):
        if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")

    if raw_lengths.size > 0:
        min_len = int(raw_lengths.min())
        max_len = int(raw_lengths.max())
        if min_len < 0 or max_len >= _INT32_LIMIT:
            raise ValueError(
                f"sequence_lengths values must be in [0, 2**31): min={min_len}, max={max_len}"
            )
    if raw_pointers.size > 0 and int(raw_pointers.min()) < 0:
        raise ValueError("sequence_pointers must be non-negative")
    if raw_docs.size > 0:
        min_doc = int(raw_docs.min())
        max_doc = int(raw_docs.max())
        if min_doc < 0 or max_doc > index.sequence_count:
            raise ValueError(
                f"document_indices out of bounds [0, {index.sequence_count}]: "
                f"min={min_doc}, max={max_doc}"
            )
        if raw_docs.size > 1 and np.any(raw_docs[1:] < raw_docs[:-1]):
            raise ValueError("document_indices must be non-decreasing")

    seq_lengths = np.ascontiguousarray(raw_lengths, dtype=np.dtype("<i4"))
    seq_pointers = np.ascontiguousarray(raw_pointers, dtype=np.dtype("<i8"))
    doc_indices = np.ascontiguousarray(raw_docs, dtype=np.dtype("<i8"))

    computed_total = int(seq_lengths.sum(dtype=np.int64))
    if computed_total != index.total_tokens:
        raise ValueError(
            f"MegatronIndex.total_tokens {index.total_tokens} does not match "
            f"sum of sequence_lengths {computed_total}"
        )

    header = _IDX_HEADER_STRUCT.pack(
        MEGATRON_IDX_MAGIC,
        index.version,
        index.dtype_code,
        index.sequence_count,
        index.document_count,
    )
    return b"".join(
        (header, seq_lengths.tobytes(), seq_pointers.tobytes(), doc_indices.tobytes())
    )


def read_megatron_index(idx_path: str | os.PathLike[str]) -> MegatronIndex:
    """Parse and validate a Megatron-LM ``MMapIndexedDataset`` ``.idx`` file."""
    path = os.fspath(idx_path)
    with open(path, "rb") as f:
        header_bytes = f.read(_IDX_HEADER_STRUCT.size)
        if len(header_bytes) != _IDX_HEADER_STRUCT.size:
            raise ValueError(
                f"truncated Megatron .idx header: got {len(header_bytes)} bytes, "
                f"expected {_IDX_HEADER_STRUCT.size}"
            )

        magic, version, dtype_code, sequence_count, document_count = (
            _IDX_HEADER_STRUCT.unpack(header_bytes)
        )
        if magic != MEGATRON_IDX_MAGIC:
            raise ValueError(
                f"invalid Megatron .idx magic {magic!r}; expected {MEGATRON_IDX_MAGIC!r}"
            )
        if version != MEGATRON_IDX_VERSION:
            raise ValueError(
                f"unsupported Megatron .idx version {version}; expected {MEGATRON_IDX_VERSION}"
            )
        np_dtype = _validate_dtype_code(dtype_code)

        file_size = os.fstat(f.fileno()).st_size
        expected_size = (
            _IDX_HEADER_STRUCT.size
            + sequence_count * 4
            + sequence_count * 8
            + document_count * 8
        )
        if file_size != expected_size:
            raise ValueError(
                f"Megatron .idx size {file_size} does not match expected size {expected_size}"
            )

        seq_lengths = np.fromfile(f, dtype=np.dtype("<i4"), count=sequence_count)
        seq_pointers = np.fromfile(f, dtype=np.dtype("<i8"), count=sequence_count)
        doc_indices = np.fromfile(f, dtype=np.dtype("<i8"), count=document_count)

    if (
        seq_lengths.size != sequence_count
        or seq_pointers.size != sequence_count
        or doc_indices.size != document_count
    ):
        raise ValueError("truncated Megatron .idx index arrays")

    if sequence_count > 0:
        if np.any(seq_lengths < 0):
            raise ValueError("negative sequence length in Megatron .idx")
        if np.any(seq_pointers < 0):
            raise ValueError("negative sequence pointer in Megatron .idx")

    total_tokens = int(seq_lengths.sum(dtype=np.int64))
    expected_bin_bytes = total_tokens * np_dtype.itemsize
    if sequence_count > 0 and np.any(
        seq_pointers.astype(np.int64) + seq_lengths.astype(np.int64) * np_dtype.itemsize
        > expected_bin_bytes
    ):
        raise ValueError("sequence pointer/length exceeds .bin payload bounds")

    if document_count > 0:
        if np.any(doc_indices < 0) or np.any(doc_indices > sequence_count):
            raise ValueError("document index out of bounds in Megatron .idx")
        if document_count > 1 and np.any(doc_indices[1:] < doc_indices[:-1]):
            raise ValueError("non-monotonic document_indices in Megatron .idx")

    return MegatronIndex(
        version=version,
        dtype_code=dtype_code,
        np_dtype=np_dtype,
        sequence_count=sequence_count,
        document_count=document_count,
        sequence_lengths=seq_lengths,
        sequence_pointers=seq_pointers,
        document_indices=doc_indices,
        total_tokens=total_tokens,
    )


def write_megatron_index(
    idx_path: str | os.PathLike[str], index: MegatronIndex
) -> None:
    """Write a ``MegatronIndex`` to ``idx_path`` atomically via temp file + ``os.replace``."""
    payload = _validate_and_pack_index(index)
    _write_atomic(os.fspath(idx_path), lambda f: _write_all(f, payload))


def _write_all(f: BinaryIO, data: bytes) -> None:
    f.write(data)


def _validate_int32_bin(bin_path: str, total_tokens: int, vocab_size: int) -> None:
    with open(bin_path, "rb") as f:
        remaining = total_tokens
        while remaining > 0:
            take = min(remaining, _STREAM_CHUNK_TOKENS)
            chunk = np.fromfile(f, dtype=np.dtype("<i4"), count=take)
            if chunk.size != take:
                raise ValueError(
                    f"unexpected EOF reading {bin_path}: expected {take} tokens, got {chunk.size}"
                )
            min_val = int(chunk.min())
            max_val = int(chunk.max())
            if min_val < 0 or max_val >= vocab_size:
                raise ValueError(
                    f"token ID out of range [0, {vocab_size}): min={min_val}, max={max_val}"
                )
            remaining -= take


def _spool_int64_to_u32_bin(
    src_bin: str, total_tokens: int, vocab_size: int, dst_dir: str
) -> str:
    spool_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".tokpack_megatron_spool_",
            suffix=".bin",
            dir=dst_dir,
            delete=False,
        ) as spool_file:
            spool_path = spool_file.name
            with open(src_bin, "rb") as src_f:
                remaining = total_tokens
                max_allowed = min(vocab_size, _UINT32_LIMIT)
                while remaining > 0:
                    take = min(remaining, _STREAM_CHUNK_TOKENS)
                    chunk = np.fromfile(src_f, dtype=np.dtype("<i8"), count=take)
                    if chunk.size != take:
                        raise ValueError(
                            f"unexpected EOF reading {src_bin}: expected {take} tokens, got {chunk.size}"
                        )
                    min_val = int(chunk.min())
                    max_val = int(chunk.max())
                    if min_val < 0 or max_val >= max_allowed:
                        raise ValueError(
                            f"token ID out of range [0, {max_allowed}): min={min_val}, max={max_val}"
                        )
                    u32_chunk = np.ascontiguousarray(chunk, dtype=np.dtype("<u4"))
                    spool_file.write(memoryview(u32_chunk).cast("B"))
                    remaining -= take
        return spool_path
    except BaseException:
        if spool_path is not None:
            try:
                os.unlink(spool_path)
            except FileNotFoundError:
                pass
        raise


def megatron_to_tpk(
    src_prefix: str | os.PathLike[str],
    dst_tpk: str | os.PathLike[str],
    vocab_size: int,
    *,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
) -> dict[str, Any]:
    """Convert a Megatron-LM ``.bin``/``.idx`` dataset pair into a ``.tpk`` shard."""
    _validate_encode_params(vocab_size, block_tokens)
    _validate_codec(codec)

    prefix = _normalize_prefix(src_prefix)
    bin_path = f"{prefix}.bin"
    idx_path = f"{prefix}.idx"
    dst_path = os.fspath(dst_tpk)

    index = read_megatron_index(idx_path)
    doc_lengths = _megatron_document_lengths(index)
    actual_bytes = os.path.getsize(bin_path)
    expected_bytes = index.total_tokens * index.np_dtype.itemsize
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Megatron .bin byte size {actual_bytes} does not match .idx expected size "
            f"{expected_bytes} ({index.total_tokens} tokens * {index.np_dtype.itemsize} bytes)"
        )

    if index.dtype_code == DTYPE_CODE_UINT16:
        meta = encode_bin(
            bin_path,
            dst_path,
            "uint16",
            vocab_size,
            block_tokens=block_tokens,
            codec=codec,
            doc_lengths=doc_lengths,
        )
    elif index.dtype_code == DTYPE_CODE_INT32:
        _validate_int32_bin(bin_path, index.total_tokens, vocab_size)
        # Non-negative <i4 and <u4 share identical little-endian byte representations.
        meta = encode_bin(
            bin_path,
            dst_path,
            "uint32",
            vocab_size,
            block_tokens=block_tokens,
            codec=codec,
            doc_lengths=doc_lengths,
        )
    elif index.dtype_code == DTYPE_CODE_INT64:
        dst_parent = os.path.dirname(os.path.abspath(dst_path))
        if not os.path.isdir(dst_parent):
            raise FileNotFoundError(
                f"destination parent directory does not exist: {dst_parent}"
            )
        spool_path = _spool_int64_to_u32_bin(
            bin_path, index.total_tokens, vocab_size, dst_parent
        )
        try:
            meta = encode_bin(
                spool_path,
                dst_path,
                "uint32",
                vocab_size,
                block_tokens=block_tokens,
                codec=codec,
                doc_lengths=doc_lengths,
            )
        finally:
            try:
                os.unlink(spool_path)
            except FileNotFoundError:
                pass
    else:
        raise ValueError(f"unsupported Megatron dtype_code: {index.dtype_code}")

    meta["megatron_dtype_code"] = index.dtype_code
    meta["sequence_count"] = index.sequence_count
    meta["document_count"] = index.document_count
    return meta


def _build_output_index(
    shard: TpkShard,
    src_idx: str | os.PathLike[str] | None,
    target_dtype_code: int,
    target_np_dtype: np.dtype[Any],
) -> MegatronIndex:
    if src_idx is not None:
        src_index = read_megatron_index(src_idx)
        if src_index.total_tokens != shard.total_tokens:
            raise ValueError(
                f"src_idx total_tokens {src_index.total_tokens} does not match "
                f".tpk shard total_tokens {shard.total_tokens}"
            )
    else:
        if shard.doc_count is not None:
            doc_lengths = []
            for doc_idx in range(shard.doc_count):
                start, end = shard.doc_range(doc_idx)
                doc_lengths.append(end - start)
            if shard.total_tokens == 0 or not doc_lengths:
                return MegatronIndex(
                    version=MEGATRON_IDX_VERSION,
                    dtype_code=target_dtype_code,
                    np_dtype=target_np_dtype,
                    sequence_count=0,
                    document_count=1,
                    sequence_lengths=np.empty(0, dtype=np.dtype("<i4")),
                    sequence_pointers=np.empty(0, dtype=np.dtype("<i8")),
                    document_indices=np.array([0], dtype=np.dtype("<i8")),
                    total_tokens=0,
                )
            seq_lengths = np.asarray(doc_lengths, dtype=np.dtype("<i4"))
            if any(int(length) >= _INT32_LIMIT for length in doc_lengths):
                raise ValueError(
                    "DOC1 document length exceeds Megatron .idx int32 sequence limit"
                )
            seq_pointers = np.zeros(len(doc_lengths), dtype=np.dtype("<i8"))
            if len(doc_lengths) > 1:
                np.cumsum(
                    seq_lengths[:-1].astype(np.int64) * target_np_dtype.itemsize,
                    out=seq_pointers[1:],
                )
            doc_indices = np.arange(len(doc_lengths) + 1, dtype=np.dtype("<i8"))
            return MegatronIndex(
                version=MEGATRON_IDX_VERSION,
                dtype_code=target_dtype_code,
                np_dtype=target_np_dtype,
                sequence_count=len(doc_lengths),
                document_count=len(doc_indices),
                sequence_lengths=seq_lengths,
                sequence_pointers=seq_pointers,
                document_indices=doc_indices,
                total_tokens=shard.total_tokens,
            )
        return _synthesize_block_index(shard, target_dtype_code, target_np_dtype)

    if src_index.total_tokens != shard.total_tokens:
        raise ValueError(
            f"source index total_tokens {src_index.total_tokens} does not match "
            f".tpk shard total_tokens {shard.total_tokens}"
        )
    if src_index.dtype_code == target_dtype_code:
        return src_index
    seq_lengths = src_index.sequence_lengths
    seq_pointers = np.zeros(src_index.sequence_count, dtype=np.dtype("<i8"))
    if src_index.sequence_count > 1:
        np.cumsum(
            seq_lengths[:-1].astype(np.int64) * target_np_dtype.itemsize,
            out=seq_pointers[1:],
        )
    return MegatronIndex(
        version=MEGATRON_IDX_VERSION,
        dtype_code=target_dtype_code,
        np_dtype=target_np_dtype,
        sequence_count=src_index.sequence_count,
        document_count=src_index.document_count,
        sequence_lengths=seq_lengths,
        sequence_pointers=seq_pointers,
        document_indices=src_index.document_indices,
        total_tokens=src_index.total_tokens,
    )


def _synthesize_block_index(
    shard: TpkShard,
    target_dtype_code: int,
    target_np_dtype: np.dtype[Any],
) -> MegatronIndex:
    if shard.total_tokens == 0:
        return MegatronIndex(
            version=MEGATRON_IDX_VERSION,
            dtype_code=target_dtype_code,
            np_dtype=target_np_dtype,
            sequence_count=0,
            document_count=1,
            sequence_lengths=np.empty(0, dtype=np.dtype("<i4")),
            sequence_pointers=np.empty(0, dtype=np.dtype("<i8")),
            document_indices=np.array([0], dtype=np.dtype("<i8")),
            total_tokens=0,
        )

    seq_lengths = np.full(shard.num_blocks, shard.block_tokens, dtype=np.dtype("<i4"))
    rem = shard.total_tokens % shard.block_tokens
    if rem != 0:
        seq_lengths[-1] = rem
    seq_pointers = np.zeros(shard.num_blocks, dtype=np.dtype("<i8"))
    if shard.num_blocks > 1:
        np.cumsum(
            seq_lengths[:-1].astype(np.int64) * target_np_dtype.itemsize,
            out=seq_pointers[1:],
        )
    doc_indices = np.array([0, shard.num_blocks], dtype=np.dtype("<i8"))
    return MegatronIndex(
        version=MEGATRON_IDX_VERSION,
        dtype_code=target_dtype_code,
        np_dtype=target_np_dtype,
        sequence_count=shard.num_blocks,
        document_count=2,
        sequence_lengths=seq_lengths,
        sequence_pointers=seq_pointers,
        document_indices=doc_indices,
        total_tokens=shard.total_tokens,
    )


def tpk_to_megatron(
    src_tpk: str | os.PathLike[str],
    dst_prefix: str | os.PathLike[str],
    *,
    src_idx: str | os.PathLike[str] | None = None,
    megatron_dtype: str | int | np.dtype[Any] | None = None,
) -> dict[str, Any]:
    """Stream a ``.tpk`` shard into a Megatron-LM ``.bin``/``.idx`` dataset pair atomically."""
    shard = TpkShard(src_tpk)
    prefix = _normalize_prefix(dst_prefix)
    bin_path = f"{prefix}.bin"
    idx_path = f"{prefix}.idx"

    target_dtype_code, target_np_dtype = _resolve_target_dtype(
        shard.dtype, megatron_dtype
    )
    out_index = _build_output_index(
        shard, src_idx, target_dtype_code, target_np_dtype
    )
    idx_payload = _validate_and_pack_index(out_index)

    def _stream_bin(out_file: BinaryIO) -> None:
        hasher = hashlib.sha256()
        decoded_tokens = 0
        for block_idx in range(shard.num_blocks):
            block = shard.read_block(block_idx)
            raw_view = memoryview(block).cast("B")
            hasher.update(raw_view)
            decoded_tokens += block.size

            if block.size > 0:
                if target_dtype_code == DTYPE_CODE_UINT16 and shard.dtype == "uint32":
                    max_val = int(block.max())
                    if max_val >= _UINT16_LIMIT:
                        raise ValueError(
                            f"token ID {max_val} exceeds uint16 range for Megatron .bin"
                        )
                elif target_dtype_code == DTYPE_CODE_INT32 and shard.dtype == "uint32":
                    max_val = int(block.max())
                    if max_val >= _INT32_LIMIT:
                        raise ValueError(
                            f"token ID {max_val} exceeds int32 range for Megatron .bin"
                        )

            if block.dtype == target_np_dtype or (
                shard.dtype == "uint32" and target_dtype_code == DTYPE_CODE_INT32
            ):
                out_file.write(raw_view)
            else:
                converted = np.ascontiguousarray(block, dtype=target_np_dtype)
                out_file.write(memoryview(converted).cast("B"))

        if decoded_tokens != shard.total_tokens:
            raise ValueError(
                f"decoded {decoded_tokens} tokens, expected {shard.total_tokens}"
            )
        digest = hasher.hexdigest()
        if digest != shard.sha256:
            raise ValueError(
                f"SHA-256 mismatch while decoding {shard.path}: "
                f"computed {digest}, expected {shard.sha256}"
            )

    _write_atomic(bin_path, _stream_bin)
    _write_atomic(idx_path, lambda f: _write_all(f, idx_payload))

    return {
        "bin_path": bin_path,
        "idx_path": idx_path,
        "dtype": target_np_dtype.name,
        "megatron_dtype_code": target_dtype_code,
        "total_tokens": shard.total_tokens,
        "sequence_count": out_index.sequence_count,
        "document_count": out_index.document_count,
        "sha256": shard.sha256,
    }


__all__ = [
    "MEGATRON_IDX_MAGIC",
    "MEGATRON_IDX_VERSION",
    "DTYPE_CODE_INT32",
    "DTYPE_CODE_INT64",
    "DTYPE_CODE_UINT16",
    "MegatronIndex",
    "read_megatron_index",
    "write_megatron_index",
    "megatron_to_tpk",
    "tpk_to_megatron",
]
