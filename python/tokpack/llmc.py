"""Lossless two-way converter and drop-in loader for ``llm.c`` / ``modded-nanogpt`` ``.bin`` shards."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import struct
from typing import Any, BinaryIO

import numpy as np

from . import (
    CodecName,
    TpkShard,
    _validate_codec,
    _validate_encode_params,
    encode_array,
    open_memmap,
)
from .megatron import _write_atomic
from .memmap import TpkMemmap

LLMC_HEADER_INTS = 256
LLMC_HEADER_BYTES = LLMC_HEADER_INTS * 4  # 1,024 bytes

LLMC_MAGIC_GPT2 = 20240520
LLMC_MAGIC_LLAMA3 = 20240801

LLMC_VERSION_U16 = 1
LLMC_VERSION_U32 = 2
LLMC_VERSION_LLAMA3_U32 = 7

_HEADER_PREFIX_STRUCT = struct.Struct("<3i")
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class LlmcHeader:
    """Parsed 1,024-byte header from an ``llm.c`` / ``modded-nanogpt`` ``.bin`` shard."""

    magic: int
    version: int
    num_tokens: int
    dtype: str
    np_dtype: np.dtype[Any]


def _resolve_header_dtype(magic: int, version: int) -> tuple[str, np.dtype[Any]]:
    if magic == LLMC_MAGIC_GPT2 and version == LLMC_VERSION_U16:
        return "uint16", np.dtype("<u2")
    if magic == LLMC_MAGIC_GPT2 and version == LLMC_VERSION_U32:
        return "uint32", np.dtype("<u4")
    if magic == LLMC_MAGIC_LLAMA3 and version == LLMC_VERSION_LLAMA3_U32:
        return "uint32", np.dtype("<u4")
    raise ValueError(
        f"unsupported llm.c / modded-nanogpt header (magic={magic}, version={version}); "
        f"supported: ({LLMC_MAGIC_GPT2}, 1) uint16, ({LLMC_MAGIC_GPT2}, 2) uint32, "
        f"({LLMC_MAGIC_LLAMA3}, 7) uint32"
    )


def read_llmc_header(bin_path: str | os.PathLike[str]) -> LlmcHeader:
    """Parse and validate the 1,024-byte header of an ``llm.c`` / ``modded-nanogpt`` ``.bin`` shard."""
    path = os.fspath(bin_path)
    with open(path, "rb") as f:
        header_bytes = f.read(LLMC_HEADER_BYTES)
        if len(header_bytes) != LLMC_HEADER_BYTES:
            raise ValueError(
                f"truncated llm.c header in {path}: got {len(header_bytes)} bytes, "
                f"expected {LLMC_HEADER_BYTES}"
            )
        file_size = os.fstat(f.fileno()).st_size

    magic, version, num_tokens = _HEADER_PREFIX_STRUCT.unpack_from(header_bytes, 0)
    dtype_name, np_dtype = _resolve_header_dtype(magic, version)
    if num_tokens < 0:
        raise ValueError(f"negative num_tokens {num_tokens} in llm.c header: {path}")

    expected_size = LLMC_HEADER_BYTES + num_tokens * np_dtype.itemsize
    if file_size != expected_size:
        raise ValueError(
            f"llm.c shard byte size {file_size} does not match header "
            f"({LLMC_HEADER_BYTES} + {num_tokens} * {np_dtype.itemsize} = {expected_size})"
        )

    return LlmcHeader(
        magic=magic,
        version=version,
        num_tokens=num_tokens,
        dtype=dtype_name,
        np_dtype=np_dtype,
    )


def llmc_to_tpk(
    src_bin: str | os.PathLike[str],
    dst_tpk: str | os.PathLike[str],
    *,
    vocab_size: int | None = None,
    block_tokens: int = 4096,
    codec: CodecName = "bigram_lz",
) -> dict[str, Any]:
    """Convert an ``llm.c`` / ``modded-nanogpt`` ``.bin`` shard into a lossless ``.tpk`` shard."""
    _validate_codec(codec)
    src_path = os.fspath(src_bin)
    dst_path = os.fspath(dst_tpk)
    hdr = read_llmc_header(src_path)

    if hdr.num_tokens == 0:
        tokens = np.empty(0, dtype=hdr.np_dtype)
    else:
        tokens = np.memmap(
            src_path,
            dtype=hdr.np_dtype,
            mode="r",
            offset=LLMC_HEADER_BYTES,
            shape=(hdr.num_tokens,),
        )

    if vocab_size is None:
        max_tok = int(tokens.max()) if hdr.num_tokens > 0 else 0
        if hdr.dtype == "uint16":
            vocab_size = max(50304, max_tok + 1)
        elif hdr.magic == LLMC_MAGIC_LLAMA3:
            vocab_size = max(128256, max_tok + 1)
        else:
            vocab_size = max(200019, max_tok + 1)

    _validate_encode_params(vocab_size, block_tokens)
    meta = encode_array(
        tokens,
        dst_path,
        vocab_size=vocab_size,
        block_tokens=block_tokens,
        codec=codec,
    )
    meta["llmc_magic"] = hdr.magic
    meta["llmc_version"] = hdr.version
    return meta


def tpk_to_llmc(
    src_tpk: str | os.PathLike[str],
    dst_bin: str | os.PathLike[str],
    *,
    magic: int | None = None,
    version: int | None = None,
) -> dict[str, Any]:
    """Stream a ``.tpk`` shard into an ``llm.c`` / ``modded-nanogpt`` ``.bin`` shard atomically."""
    shard = TpkShard(src_tpk)
    if shard.total_tokens > _INT32_MAX:
        raise ValueError(
            f"shard total_tokens {shard.total_tokens} exceeds llm.c int32 header limit ({_INT32_MAX})"
        )

    if magic is None and version is None:
        if shard.dtype == "uint16":
            magic = LLMC_MAGIC_GPT2
            version = LLMC_VERSION_U16
        else:
            magic = LLMC_MAGIC_GPT2
            version = LLMC_VERSION_U32
    elif magic is None or version is None:
        raise ValueError("pass both magic and version, or omit both for defaults")

    target_dtype, target_np_dtype = _resolve_header_dtype(magic, version)
    if target_dtype != shard.dtype:
        raise ValueError(
            f"header (magic={magic}, version={version}) expects {target_dtype}, "
            f"but shard {shard.path!r} has dtype {shard.dtype}"
        )

    header = np.zeros(LLMC_HEADER_INTS, dtype=np.dtype("<i4"))
    header[0] = magic
    header[1] = version
    header[2] = shard.total_tokens
    header_bytes = header.tobytes()

    dst_path = os.fspath(dst_bin)

    def _stream_bin(out_file: BinaryIO) -> None:
        out_file.write(header_bytes)
        hasher = hashlib.sha256()
        decoded_tokens = 0
        for block_idx in range(shard.num_blocks):
            block = shard.read_block(block_idx)
            raw_view = memoryview(block).cast("B")
            hasher.update(raw_view)
            decoded_tokens += block.size
            if block.dtype == target_np_dtype:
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

    _write_atomic(dst_path, _stream_bin)
    return {
        "bin_path": dst_path,
        "magic": magic,
        "version": version,
        "dtype": target_dtype,
        "total_tokens": shard.total_tokens,
        "sha256": shard.sha256,
    }


def load_llmc_tokens(path: str | os.PathLike[str]) -> np.memmap[Any, Any] | TpkMemmap:
    """Drop-in replacement for ``modded-nanogpt`` / ``llm.c`` shard loading.

    Accepts either a ``.tpk`` shard (returns :class:`tokpack.TpkMemmap`) or a
    standard 1,024-byte-header ``.bin`` shard (returns a read-only ``np.memmap``
    of the token payload). Both support identical 1-D slicing and ``len()``.
    """
    p = os.fspath(path)
    if p.endswith(".tpk"):
        return open_memmap(p)
    hdr = read_llmc_header(p)
    return np.memmap(
        p,
        dtype=hdr.np_dtype,
        mode="r",
        offset=LLMC_HEADER_BYTES,
        shape=(hdr.num_tokens,),
    )


__all__ = [
    "LLMC_HEADER_BYTES",
    "LLMC_HEADER_INTS",
    "LLMC_MAGIC_GPT2",
    "LLMC_MAGIC_LLAMA3",
    "LLMC_VERSION_U16",
    "LLMC_VERSION_U32",
    "LLMC_VERSION_LLAMA3_U32",
    "LlmcHeader",
    "read_llmc_header",
    "llmc_to_tpk",
    "tpk_to_llmc",
    "load_llmc_tokens",
]
