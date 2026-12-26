#!/usr/bin/env python3
"""Council P0 ablation benchmark: frequency-rank remap + ULEB128 + seekable zstd_dict vs tokpack."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import tokpack
import zstandard as zstd

ABL_MAGIC = b"ABL1"
ABL_HEADER_STRUCT = struct.Struct("<4sBBBBIIQQQ")  # 40 bytes
TPK_HEADER_SIZE = 65
RANS_L = 1 << 16

V2_BASE_LIT = 80
V2_K_DIRECT = 1024
V2_BASE_BKT = 1104
V2_EVENT_VOCAB_SIZE = 1160
V2_EV_PROB_BITS = 13
V2_COMPACT_TIER_MIN_TOKENS = 200_000
V2_FULL_TIER_MIN_TOKENS = 2_000_000
V2_COMPACT_TIERS: tuple[tuple[int, int], ...] = ((256, 32), (1024, 16))
V2_FULL_TIERS: tuple[tuple[int, int], ...] = ((1024, 64), (3072, 32), (8192, 16))


@dataclass
class AblationResult:
    codec: str
    size_bytes: int
    size_mb: float
    pct_raw: float
    bits_per_token: float
    overhead_bytes: int
    overhead_kib: float
    index_bytes: int
    vs_tokpack_pct: float
    encode_s: float
    sha256_ok: bool


def _dtype_info(dtype_name: str) -> tuple[np.dtype[Any], int, int, str]:
    if dtype_name == "uint16":
        return np.dtype("<u2"), 2, 1, "u16_le"
    if dtype_name == "uint32":
        return np.dtype("<u4"), 4, 2, "u32_le"
    raise ValueError(f"unsupported dtype: {dtype_name}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def encode_uleb128_block(ranks: np.ndarray) -> bytes:
    """Vectorized NumPy ULEB128 encoder for a 1-D block of unsigned integer ranks."""
    r = np.asarray(ranks, dtype=np.uint32)
    if r.size == 0:
        return b""

    max_r = int(r.max())
    if max_r < (1 << 21):
        b2 = r >= (1 << 7)
        b3 = r >= (1 << 14)
        lengths = 1 + b2.astype(np.int64) + b3.astype(np.int64)
        ends = np.cumsum(lengths)
        pos0 = ends - lengths
        out = np.empty(int(ends[-1]), dtype=np.uint8)
        out[pos0] = np.where(b2, (r & 0x7F) | 0x80, r).astype(np.uint8)
        if b2.any():
            r2 = r[b2] >> 7
            m3_sub = b3[b2]
            out[pos0[b2] + 1] = np.where(m3_sub, (r2 & 0x7F) | 0x80, r2).astype(np.uint8)
        if b3.any():
            out[pos0[b3] + 2] = (r[b3] >> 14).astype(np.uint8)
        return out.tobytes()

    lengths = np.ones(r.size, dtype=np.int64)
    lengths += r >= (1 << 7)
    lengths += r >= (1 << 14)
    lengths += r >= (1 << 21)
    lengths += r >= (1 << 28)
    ends = np.cumsum(lengths)
    pos0 = ends - lengths
    out = np.empty(int(ends[-1]), dtype=np.uint8)
    out[pos0] = np.where(lengths > 1, (r & 0x7F) | 0x80, r).astype(np.uint8)
    max_len = int(lengths.max())
    for k in range(1, max_len):
        mask = lengths > k
        shifted = r[mask] >> (7 * k)
        more = lengths[mask] > (k + 1)
        out[pos0[mask] + k] = np.where(more, (shifted & 0x7F) | 0x80, shifted).astype(np.uint8)
    return out.tobytes()


def decode_uleb128_block(data: bytes | memoryview | np.ndarray) -> np.ndarray:
    """Vectorized NumPy ULEB128 decoder for a 1-D byte block."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return np.empty(0, dtype=np.uint32)
    if buf[-1] >= 0x80:
        raise ValueError("truncated ULEB128 stream")

    end_idx = np.flatnonzero(buf < 0x80)
    start_idx = np.empty_like(end_idx)
    start_idx[0] = 0
    start_idx[1:] = end_idx[:-1] + 1

    lengths = end_idx - start_idx + 1
    max_len = int(lengths.max())
    if max_len > 5:
        raise ValueError(f"ULEB128 varint exceeds 5 bytes (got {max_len})")

    ranks = (buf[start_idx] & 0x7F).astype(np.uint32)
    for k in range(1, max_len):
        mask = lengths > k
        ranks[mask] |= (buf[start_idx[mask] + k] & 0x7F).astype(np.uint32) << (7 * k)
    return ranks


def _train_zstd_block_dict(
    blocks: Sequence[bytes | memoryview],
    *,
    max_sample_blocks: int = 1000,
    target_dict_bytes: int = 590 * 1024,
) -> bytes:
    """Train a bounded zstd dictionary across up to 1,000 sampled blocks."""
    num_blocks = len(blocks)
    if num_blocks <= 0:
        return b""

    if num_blocks <= max_sample_blocks:
        sample_indices = range(num_blocks)
    else:
        sample_indices = np.linspace(0, num_blocks - 1, max_sample_blocks, dtype=np.int64).tolist()

    samples = [bytes(blocks[i]) for i in sample_indices]
    total_sample_bytes = sum(len(s) for s in samples)
    dict_size = min(target_dict_bytes, max(256, total_sample_bytes // 10))
    try:
        return zstd.train_dictionary(dict_size, samples).as_bytes()
    except zstd.ZstdError:
        return b""


def _compress_blocks_mt(
    blocks: Sequence[bytes],
    *,
    level: int,
    dict_bytes: bytes = b"",
    workers: int,
) -> list[bytes]:
    if not blocks:
        return []
    local = threading.local()

    def _compress_one(block: bytes) -> bytes:
        cctx = getattr(local, "cctx", None)
        if cctx is None:
            dict_obj = zstd.ZstdCompressionDict(dict_bytes) if dict_bytes else None
            cctx = zstd.ZstdCompressor(level=level, dict_data=dict_obj)
            local.cctx = cctx
        return cctx.compress(block)

    if workers <= 1 or len(blocks) < 32:
        return [_compress_one(b) for b in blocks]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_compress_one, blocks, chunksize=16))


def _write_abl_container(
    dst_path: Path,
    *,
    dtype_code: int,
    compression_code: int,
    uleb128_flag: int,
    vocab_size: int,
    block_tokens: int,
    total_tokens: int,
    rank_map_zstd_bytes: bytes,
    dict_bytes: bytes,
    frames: Sequence[bytes],
) -> tuple[int, int, int]:
    """Write self-contained seekable ABL1 block file.

    Returns (file_size, model_dict_map_overhead_bytes, index_bytes).
    """
    header = ABL_HEADER_STRUCT.pack(
        ABL_MAGIC,
        dtype_code,
        compression_code,
        uleb128_flag,
        0,
        vocab_size,
        block_tokens,
        total_tokens,
        len(rank_map_zstd_bytes),
        len(dict_bytes),
    )
    cursor = len(header) + len(rank_map_zstd_bytes) + len(dict_bytes)
    end_offsets: list[int] = []

    with dst_path.open("wb") as f:
        f.write(header)
        if rank_map_zstd_bytes:
            f.write(rank_map_zstd_bytes)
        if dict_bytes:
            f.write(dict_bytes)
        for frame in frames:
            f.write(frame)
            cursor += len(frame)
            end_offsets.append(cursor)
        index_arr = np.asarray(end_offsets, dtype="<u8")
        index_bytes_raw = index_arr.tobytes()
        f.write(index_bytes_raw)
        f.write(len(end_offsets).to_bytes(8, "little"))

    file_size = dst_path.stat().st_size
    overhead_bytes = len(rank_map_zstd_bytes) + len(dict_bytes)
    index_bytes = len(index_bytes_raw) + 8
    return file_size, overhead_bytes, index_bytes


def _verify_abl_container(artifact_path: Path, expected_sha256: str) -> bool:
    """Decode every block from a self-contained ABL1 file and verify full-stream SHA-256."""
    file_size = artifact_path.stat().st_size
    if file_size < ABL_HEADER_STRUCT.size + 8:
        return False

    with artifact_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mv = memoryview(mm)
        try:
            (
                magic,
                dtype_code,
                compression_code,
                uleb128_flag,
                _,
                _,
                block_tokens,
                total_tokens,
                rank_map_len,
                dict_len,
            ) = ABL_HEADER_STRUCT.unpack_from(mv, 0)
            if magic != ABL_MAGIC:
                return False
            if dtype_code == 1:
                np_dtype = np.dtype("<u2")
            elif dtype_code == 2:
                np_dtype = np.dtype("<u4")
            else:
                return False

            num_blocks = int.from_bytes(mv[file_size - 8 : file_size], "little")
            expected_blocks = (total_tokens + block_tokens - 1) // block_tokens if total_tokens else 0
            if num_blocks != expected_blocks:
                return False

            index_start = file_size - 8 - num_blocks * 8
            cursor = ABL_HEADER_STRUCT.size
            if index_start < cursor + rank_map_len + dict_len:
                return False

            rank_to_tok: np.ndarray | None = None
            if rank_map_len > 0:
                rank_map_raw = zstd.ZstdDecompressor().decompress(mv[cursor : cursor + rank_map_len])
                rank_to_tok = np.frombuffer(rank_map_raw, dtype=np_dtype)
            cursor += rank_map_len

            dctx: zstd.ZstdDecompressor | None = None
            if compression_code == 1:
                if dict_len > 0:
                    dict_obj = zstd.ZstdCompressionDict(bytes(mv[cursor : cursor + dict_len]))
                    dctx = zstd.ZstdDecompressor(dict_data=dict_obj)
                else:
                    dctx = zstd.ZstdDecompressor()
            cursor += dict_len

            end_offsets = np.frombuffer(bytes(mv[index_start : file_size - 8]), dtype="<u8")
            if num_blocks > 0 and int(end_offsets[-1]) != index_start:
                return False

            h = hashlib.sha256()
            decoded_tokens = 0
            prev = cursor
            for i in range(num_blocks):
                end = int(end_offsets[i])
                if end < prev or end > index_start:
                    return False
                payload: bytes | memoryview = mv[prev:end]
                prev = end
                if dctx is not None:
                    payload = dctx.decompress(payload)
                if uleb128_flag == 1:
                    vals = decode_uleb128_block(payload)
                else:
                    vals = np.frombuffer(payload, dtype=np_dtype)
                if rank_to_tok is not None:
                    toks = rank_to_tok[vals]
                elif isinstance(payload, memoryview):
                    toks = np.array(vals, dtype=np_dtype, copy=True)
                else:
                    toks = vals.astype(np_dtype, copy=False)
                decoded_tokens += int(toks.size)
                h.update(memoryview(toks).cast("B"))
                del toks, vals, payload

            return decoded_tokens == total_tokens and h.hexdigest() == expected_sha256
        finally:
            mv.release()


def _verify_raw_file(raw_path: Path, expected_sha256: str) -> bool:
    return _sha256_file(raw_path) == expected_sha256


def _verify_tokpack_shard(tpk_path: Path, expected_sha256: str) -> tuple[bool, int, int]:
    shard = tokpack.TpkShard(tpk_path)
    if not shard.verify():
        return False, 0, 0
    h_blocks = hashlib.sha256()
    for i in range(shard.num_blocks):
        arr = shard.read_block(i)
        h_blocks.update(memoryview(arr).cast("B"))
    if h_blocks.hexdigest() != expected_sha256:
        return False, 0, 0
    all_arr = shard.read_all()
    if hashlib.sha256(memoryview(all_arr).cast("B")).hexdigest() != expected_sha256:
        return False, 0, 0

    file_size = tpk_path.stat().st_size
    with tpk_path.open("rb") as f:
        f.seek(file_size - 8)
        footer_offset = struct.unpack("<Q", f.read(8))[0]
        f.seek(footer_offset + shard.num_blocks * 8)
        payload_len = struct.unpack("<Q", f.read(8))[0]
    model_overhead_bytes = int(footer_offset) - TPK_HEADER_SIZE - int(payload_len)
    index_bytes = file_size - int(footer_offset)
    return True, model_overhead_bytes, index_bytes


def _build_frequency_rank_map(
    tokens: np.ndarray,
    vocab_size: int,
    np_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute descending-frequency rank mapping (0 = most frequent)."""
    counts = np.bincount(tokens, minlength=vocab_size)
    active = np.flatnonzero(counts > 0).astype(np_dtype)
    order = np.argsort(-counts[active], kind="stable")
    rank_to_tok = active[order]
    tok_to_rank = np.empty(vocab_size, dtype=np.uint32)
    tok_to_rank[rank_to_tok] = np.arange(rank_to_tok.size, dtype=np.uint32)
    remapped = tok_to_rank[tokens]
    return rank_to_tok, tok_to_rank, remapped


def _format_block_label(block_tokens: int) -> str:
    if block_tokens % 1024 == 0:
        return f"{block_tokens // 1024}k"
    return str(block_tokens)


def _quantize_freq_model(counts: np.ndarray, prob_bits: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact replica of Rust `FreqModel::from_counts` quantization for `active <= scale / 4`."""
    vocab_size = int(counts.size)
    scale = 1 << prob_bits
    active_syms = np.flatnonzero(counts > 0)
    num_active = int(active_syms.size)
    if num_active == 0:
        return np.zeros(vocab_size + 1, dtype=np.uint32), np.zeros(vocab_size + 2, dtype=np.uint32), 0
    if num_active > (scale // 4):
        raise ValueError(
            f"active symbol count {num_active} exceeds scale/4 ({scale // 4}) for prob_bits={prob_bits}"
        )

    active_counts = [int(counts[s]) for s in active_syms]
    total = sum(active_counts)
    raw_q = [(c * scale) // total for c in active_counts]
    rems = [(c * scale) % total for c in active_counts]
    freqs = [max(q, 1) for q in raw_q]
    s_sum = sum(freqs)

    if s_sum < scale:
        eligible = [i for i, q in enumerate(raw_q) if q >= 1]
        eligible.sort(key=lambda i: (-rems[i], -active_counts[i], int(active_syms[i])))
        for i in eligible[: scale - s_sum]:
            freqs[i] += 1
    elif s_sum > scale:
        heap = [(-freqs[i], -active_counts[i], int(active_syms[i]), i) for i in range(num_active) if freqs[i] > 1]
        heapq.heapify(heap)
        for _ in range(s_sum - scale):
            neg_f, neg_c, sym, i = heapq.heappop(heap)
            new_f = -neg_f - 1
            freqs[i] = new_f
            if new_f > 1:
                heapq.heappush(heap, (-new_f, neg_c, sym, i))

    full_freqs = np.zeros(vocab_size + 1, dtype=np.uint32)
    full_freqs[active_syms] = np.asarray(freqs, dtype=np.uint32)
    full_cdfs = np.zeros(vocab_size + 2, dtype=np.uint32)
    full_cdfs[1:] = np.cumsum(full_freqs, dtype=np.uint32)
    return full_freqs, full_cdfs, num_active


def _encode_literal_events(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Stage-1 literal encoding: direct `< 1024` (`80..1103`) or log-bucketed (`1104..1159`)."""
    n = int(ranks.size)
    events = np.empty(n, dtype=np.uint16)
    eb = np.zeros(n, dtype=np.uint8)
    direct = ranks < V2_K_DIRECT
    events[direct] = V2_BASE_LIT + ranks[direct].astype(np.uint16)
    bkt = ~direct
    if np.any(bkt):
        r_b = ranks[bkt]
        _, exp = np.frexp(r_b.astype(np.float64))
        bl = exp - 1
        eb_b = (bl - 2).astype(np.uint8)
        sub = (r_b >> eb_b) & 3
        events[bkt] = (V2_BASE_BKT + (bl - 10) * 4 + sub).astype(np.uint16)
        eb[bkt] = eb_b
    return events, eb


def _simulate_v2_ev_rans_bytes(
    events: np.ndarray,
    ev_freqs: np.ndarray,
    ev_cdfs: np.ndarray,
    block_tokens: int,
    prob_bits: int = V2_EV_PROB_BITS,
) -> int:
    """Compute exact 4-way 32-bit rANS payload bytes across all blocks for `events`."""
    total_tokens = int(events.size)
    if total_tokens == 0:
        return 0

    num_full = total_tokens // block_tokens
    rem = total_tokens % block_tokens
    num_blocks = num_full + (1 if rem > 0 else 0)
    renorm_base = (RANS_L >> prob_bits) << 16
    total_renorm_words = 0

    def _scalar_block_words(blk: np.ndarray) -> int:
        states = [RANS_L, RANS_L, RANS_L, RANS_L]
        words = 0
        for i in range(int(blk.size) - 1, -1, -1):
            sym = int(blk[i])
            freq = int(ev_freqs[sym])
            cdf = int(ev_cdfs[sym])
            lane = i & 3
            x = states[lane]
            x_max = renorm_base * freq
            while x >= x_max:
                words += 1
                x >>= 16
            states[lane] = ((x // freq) << prob_bits) + cdf + (x % freq)
        return words

    if num_full > 0:
        if block_tokens % 4 == 0:
            steps = block_tokens // 4
            ev_3d = events[: num_full * block_tokens].reshape(num_full, steps, 4)
            x = np.full((num_full, 4), RANS_L, dtype=np.uint64)
            renorm_words = np.zeros((num_full, 4), dtype=np.uint64)
            renorm_base_u64 = np.uint64(renorm_base)
            for s in range(steps - 1, -1, -1):
                sym = ev_3d[:, s, :]
                freq = ev_freqs[sym].astype(np.uint64)
                cdf = ev_cdfs[sym].astype(np.uint64)
                x_max = renorm_base_u64 * freq
                cond = x >= x_max
                while np.any(cond):
                    renorm_words += cond
                    x = np.where(cond, x >> 16, x)
                    cond = x >= x_max
                x = ((x // freq) << prob_bits) + cdf + (x % freq)
            total_renorm_words += int(renorm_words.sum())
        else:
            for b in range(num_full):
                total_renorm_words += _scalar_block_words(events[b * block_tokens : (b + 1) * block_tokens])

    if rem > 0:
        total_renorm_words += _scalar_block_words(events[num_full * block_tokens :])

    return num_blocks * 20 + total_renorm_words * 2


def _build_exact_bigram_table(
    tokens: np.ndarray,
    rank_to_tok: np.ndarray,
    vocab_size: int,
    np_dtype: np.dtype[Any],
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Build exact tiered `BigramTable` and measure exact serialized model bytes."""
    total_tokens = int(tokens.size)
    if total_tokens < V2_COMPACT_TIER_MIN_TOKENS or vocab_size == 0 or rank_to_tok.size == 0:
        empty_i32 = np.full(vocab_size, -1, dtype=np.int32)
        empty_u64 = np.empty(0, dtype=np.uint64)
        empty_u8 = np.empty(0, dtype=np.uint8)
        return empty_i32, empty_u64, empty_u8, 0, 0, 0

    tiers = V2_COMPACT_TIERS if total_tokens < V2_FULL_TIER_MIN_TOKENS else V2_FULL_TIERS
    tok_to_slot = np.full(vocab_size, -1, dtype=np.int32)
    slot_k_list: list[int] = []
    slot_to_prev: list[int] = []
    rank_off = 0
    for tier_count, k in tiers:
        end = min(rank_off + tier_count, int(rank_to_tok.size))
        for tok in rank_to_tok[rank_off:end]:
            tok_int = int(tok)
            tok_to_slot[tok_int] = len(slot_k_list)
            slot_k_list.append(k)
            slot_to_prev.append(tok_int)
        rank_off = end
        if rank_off >= int(rank_to_tok.size):
            break

    slot_k_arr = np.asarray(slot_k_list, dtype=np.int32)
    slot_to_prev_arr = np.asarray(slot_to_prev, dtype=np.uint32)

    prev_slots = tok_to_slot[tokens[:-1]]
    mask = prev_slots >= 0
    keys = (prev_slots[mask].astype(np.uint64) << 24) | tokens[1:][mask].astype(np.uint64)
    uniq_keys, pair_counts = np.unique(keys, return_counts=True)
    slots = uniq_keys >> 24
    nexts = uniq_keys & 0xFFFFFF
    order = np.lexsort((nexts, -pair_counts, slots))
    s_slots = slots[order]
    s_nexts = nexts[order]

    change = np.flatnonzero(s_slots[1:] != s_slots[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [s_slots.size]))
    group_slots = s_slots[starts]

    rows_by_prev: dict[int, np.ndarray] = {}
    chosen_key_parts: list[np.ndarray] = []
    chosen_rank_parts: list[np.ndarray] = []
    for g_idx in range(int(group_slots.size)):
        sl = int(group_slots[g_idx])
        k = int(slot_k_arr[sl])
        st = int(starts[g_idx])
        en = min(int(ends[g_idx]), st + k)
        row_nexts = s_nexts[st:en]
        prev_tok = int(slot_to_prev_arr[sl])
        rows_by_prev[prev_tok] = row_nexts.astype(np.uint32)
        row_len = en - st
        chosen_key_parts.append((np.uint64(sl) << 24) | row_nexts.astype(np.uint64))
        chosen_rank_parts.append(np.arange(row_len, dtype=np.uint8))

    if not rows_by_prev:
        empty_u64 = np.empty(0, dtype=np.uint64)
        empty_u8 = np.empty(0, dtype=np.uint8)
        return tok_to_slot, empty_u64, empty_u8, 0, 0, 0

    table_keys = np.concatenate(chosen_key_parts)
    table_ranks = np.concatenate(chosen_rank_parts)
    key_order = np.argsort(table_keys, kind="mergesort")
    table_keys = table_keys[key_order]
    table_ranks = table_ranks[key_order]

    packed_entries_list: list[np.ndarray] = [rows_by_prev[pt] for pt in sorted(rows_by_prev)]
    packed_entries = np.concatenate(packed_entries_list).astype(np_dtype, copy=False)
    num_rows = len(rows_by_prev)
    num_entries = int(packed_entries.size)

    # `BigramLzModel::write_to` encodes `packed_entries` via `FreqModel(prob_bits=14)` + single-block rANS.
    bg_tpk = work_dir / "bg_entries_model.tpk"
    tokpack.encode_array(
        packed_entries,
        bg_tpk,
        vocab_size=vocab_size,
        block_tokens=num_entries,
        codec="rans_order0",
    )
    # Strip RansOrder0 container framing (65B header + 16B index + 8B footer_offset = 89B) and add 4B `bg_rans_len`.
    bg_model_rans_bytes = bg_tpk.stat().st_size - (TPK_HEADER_SIZE + 16 + 8) + 4
    elem_bytes = np_dtype.itemsize
    bigram_section_bytes = num_rows * (elem_bytes + 1) + bg_model_rans_bytes
    return tok_to_slot, table_keys, table_ranks, num_rows, num_entries, bigram_section_bytes


def _simulate_v2_stage2(
    *,
    events: np.ndarray,
    eb: np.ndarray,
    num_ranks: int,
    elem_bytes: int,
    block_tokens: int,
    bigram_rows: int,
    bigram_entries: int,
    bigram_section_bytes: int,
) -> dict[str, Any]:
    """Compute exact `.tpk` v2 container size and breakdown for a simulated Stage-1 event stream."""
    total_tokens = int(events.size)
    num_blocks = (total_tokens + block_tokens - 1) // block_tokens

    ev_counts = np.bincount(events, minlength=V2_EVENT_VOCAB_SIZE)
    ev_freqs, ev_cdfs, num_active_ev = _quantize_freq_model(ev_counts, V2_EV_PROB_BITS)
    ev_rans_bytes = _simulate_v2_ev_rans_bytes(events, ev_freqs, ev_cdfs, block_tokens, V2_EV_PROB_BITS)

    # Each block flushes `extra_bits` via `BitWriter::finish()` to a byte boundary.
    num_full = total_tokens // block_tokens
    rem = total_tokens % block_tokens
    if num_full > 0:
        blk_eb = eb[: num_full * block_tokens].reshape(num_full, block_tokens).sum(axis=1, dtype=np.int64)
        extra_bits_bytes = int(((blk_eb + 7) // 8).sum())
    else:
        extra_bits_bytes = 0
    if rem > 0:
        extra_bits_bytes += (int(eb[num_full * block_tokens :].sum(dtype=np.int64)) + 7) // 8

    block_headers_bytes = num_blocks * 16
    payload_bytes = block_headers_bytes + ev_rans_bytes + extra_bits_bytes

    rank_table_bytes = 4 + num_ranks * elem_bytes
    bigram_header_bytes = 8  # num_rows (u32) + num_entries (u32)
    ev_model_bytes = 4 + num_active_ev * 8
    dist_model_bytes = 4  # num_active = 0 when num_lz = 0
    model_overhead_bytes = (
        rank_table_bytes + bigram_header_bytes + bigram_section_bytes + ev_model_bytes + dist_model_bytes
    )
    index_bytes = (num_blocks + 1) * 8 + 8
    total_size_bytes = TPK_HEADER_SIZE + model_overhead_bytes + payload_bytes + index_bytes

    bigram_hits = int(np.count_nonzero(events < 64))
    direct_lits = int(np.count_nonzero((events >= V2_BASE_LIT) & (events < V2_BASE_BKT)))
    bucketed_lits = int(np.count_nonzero(events >= V2_BASE_BKT))

    return {
        "size_bytes": total_size_bytes,
        "overhead_bytes": model_overhead_bytes,
        "index_bytes": index_bytes,
        "payload_bytes": payload_bytes,
        "ev_rans_bytes": ev_rans_bytes,
        "extra_bits_bytes": extra_bits_bytes,
        "block_headers_bytes": block_headers_bytes,
        "rank_table_bytes": rank_table_bytes,
        "bigram_section_bytes": bigram_section_bytes,
        "ev_model_bytes": ev_model_bytes,
        "bigram_rows": bigram_rows,
        "bigram_entries": bigram_entries,
        "bigram_hit_pct": (bigram_hits / total_tokens) * 100.0,
        "direct_lit_pct": (direct_lits / total_tokens) * 100.0,
        "bucketed_lit_pct": (bucketed_lits / total_tokens) * 100.0,
    }


def run_component_ablation(
    *,
    input_path: Path,
    dtype_name: str,
    vocab_size: int,
    block_tokens: int,
) -> dict[str, Any]:
    """Run internal `tokpack` component ablation on `--input`."""
    np_dtype, elem_bytes, _, _ = _dtype_info(dtype_name)
    raw_bytes = input_path.stat().st_size
    if raw_bytes == 0:
        raise ValueError(f"input file is empty: {input_path}")
    if raw_bytes % elem_bytes != 0:
        raise ValueError(
            f"input size ({raw_bytes} B) is not a multiple of {dtype_name} ({elem_bytes} B)"
        )

    tokens = np.fromfile(input_path, dtype=np_dtype)
    total_tokens = int(tokens.size)
    if int(tokens.max()) >= vocab_size:
        raise ValueError(f"token id {int(tokens.max())} >= --vocab-size {vocab_size}")
    raw_sha256 = hashlib.sha256(memoryview(tokens).cast("B")).hexdigest()
    num_blocks = (total_tokens + block_tokens - 1) // block_tokens

    rank_to_tok, _, remapped_ranks = _build_frequency_rank_map(tokens, vocab_size, np_dtype)
    lit_events, lit_eb = _encode_literal_events(remapped_ranks)

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tokzip_components_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)

        # 1. raw (measured)
        raw_ok = _verify_raw_file(input_path, raw_sha256)
        records.append(
            {
                "codec": "raw",
                "kind": "measured (raw)",
                "size_bytes": raw_bytes,
                "overhead_bytes": 0,
                "index_bytes": 0,
                "encode_s": 0.0,
                "sha256_ok": raw_ok,
                "details": {},
            }
        )

        # 2. tokpack (rans_order0, CodecId=1) (measured .tpk)
        v1_path = work_dir / "shard_v1.tpk"
        t0 = time.perf_counter()
        tokpack.encode_bin(
            input_path,
            v1_path,
            dtype_name,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            codec="rans_order0",
        )
        v1_enc_s = time.perf_counter() - t0
        v1_ok, v1_ovh, v1_idx = _verify_tokpack_shard(v1_path, raw_sha256)
        records.append(
            {
                "codec": "tokpack (rans_order0, CodecId=1)",
                "kind": "measured (.tpk)",
                "size_bytes": v1_path.stat().st_size,
                "overhead_bytes": v1_ovh,
                "index_bytes": v1_idx,
                "encode_s": v1_enc_s,
                "sha256_ok": v1_ok,
                "details": {},
            }
        )

        # 3. v2_literals_only (Stage 1+2 simulation, no bigram, no LZ77)
        t0 = time.perf_counter()
        lit_sim = _simulate_v2_stage2(
            events=lit_events,
            eb=lit_eb,
            num_ranks=int(rank_to_tok.size),
            elem_bytes=elem_bytes,
            block_tokens=block_tokens,
            bigram_rows=0,
            bigram_entries=0,
            bigram_section_bytes=0,
        )
        lit_sim_s = time.perf_counter() - t0
        records.append(
            {
                "codec": "v2_literals_only (sim: rank+log-bucket+rANS)",
                "kind": "simulated (Stage-2)",
                "size_bytes": int(lit_sim["size_bytes"]),
                "overhead_bytes": int(lit_sim["overhead_bytes"]),
                "index_bytes": int(lit_sim["index_bytes"]),
                "encode_s": lit_sim_s,
                "sha256_ok": None,
                "details": lit_sim,
            }
        )

        # 4. v2_literals_plus_bigram (Stage 1+2 simulation, tiered bigram enabled, no LZ77)
        t0 = time.perf_counter()
        tok_to_slot, table_keys, table_ranks, bg_rows, bg_entries, bg_sec_bytes = _build_exact_bigram_table(
            tokens, rank_to_tok, vocab_size, np_dtype, work_dir
        )
        bg_events = lit_events.copy()
        bg_eb = lit_eb.copy()
        if table_keys.size > 0 and total_tokens > 1:
            prev_slots = tok_to_slot[tokens[:-1]]
            valid_pos = prev_slots >= 0
            # Position 0 in each block never uses bigram lookup (`if pos > 0`).
            pos_indices = np.arange(1, total_tokens, dtype=np.int64)
            valid_pos &= (pos_indices % block_tokens) != 0
            if np.any(valid_pos):
                cand_keys = (prev_slots[valid_pos].astype(np.uint64) << 24) | tokens[1:][valid_pos].astype(np.uint64)
                idx = np.searchsorted(table_keys, cand_keys)
                clamped = np.minimum(idx, table_keys.size - 1)
                hits = (idx < table_keys.size) & (table_keys[clamped] == cand_keys)
                hit_positions = pos_indices[valid_pos][hits]
                bg_events[hit_positions] = table_ranks[clamped[hits]].astype(np.uint16)
                bg_eb[hit_positions] = 0

        bg_sim = _simulate_v2_stage2(
            events=bg_events,
            eb=bg_eb,
            num_ranks=int(rank_to_tok.size),
            elem_bytes=elem_bytes,
            block_tokens=block_tokens,
            bigram_rows=bg_rows,
            bigram_entries=bg_entries,
            bigram_section_bytes=bg_sec_bytes,
        )
        bg_sim_s = time.perf_counter() - t0
        records.append(
            {
                "codec": "v2_literals_plus_bigram (sim: +tiered bigram)",
                "kind": "simulated (Stage-2)",
                "size_bytes": int(bg_sim["size_bytes"]),
                "overhead_bytes": int(bg_sim["overhead_bytes"]),
                "index_bytes": int(bg_sim["index_bytes"]),
                "encode_s": bg_sim_s,
                "sha256_ok": None,
                "details": bg_sim,
            }
        )

        # 5. tokpack (bigram_lz, CodecId=2) (measured .tpk)
        v2_path = work_dir / "shard_v2.tpk"
        t0 = time.perf_counter()
        tokpack.encode_bin(
            input_path,
            v2_path,
            dtype_name,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            codec="bigram_lz",
        )
        v2_enc_s = time.perf_counter() - t0
        v2_ok, v2_ovh, v2_idx = _verify_tokpack_shard(v2_path, raw_sha256)
        v2_bytes = v2_path.stat().st_size
        records.append(
            {
                "codec": "tokpack (bigram_lz, CodecId=2)",
                "kind": "measured (.tpk)",
                "size_bytes": v2_bytes,
                "overhead_bytes": v2_ovh,
                "index_bytes": v2_idx,
                "encode_s": v2_enc_s,
                "sha256_ok": v2_ok,
                "details": {},
            }
        )

    results: list[dict[str, Any]] = []
    prev_bpt: float | None = None
    for rec in records:
        sz = int(rec["size_bytes"])
        ovh = int(rec["overhead_bytes"])
        bpt = (sz * 8.0) / total_tokens
        delta_bpt = None if prev_bpt is None else (bpt - prev_bpt)
        prev_bpt = bpt
        results.append(
            {
                "codec": str(rec["codec"]),
                "kind": str(rec["kind"]),
                "size_bytes": sz,
                "size_mb": sz / 1e6,
                "pct_raw": (sz / raw_bytes) * 100.0,
                "bits_per_token": bpt,
                "delta_bits_per_token": delta_bpt,
                "overhead_bytes": ovh,
                "overhead_kib": ovh / 1024.0,
                "index_bytes": int(rec["index_bytes"]),
                "vs_tokpack_pct": ((sz / v2_bytes) - 1.0) * 100.0,
                "encode_s": float(rec["encode_s"]),
                "sha256_ok": rec["sha256_ok"],
                "details": rec["details"],
            }
        )

    return {
        "mode": "components",
        "input": str(input_path),
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "active_vocab": int(rank_to_tok.size),
        "total_tokens": total_tokens,
        "raw_bytes": raw_bytes,
        "raw_sha256": raw_sha256,
        "block_tokens": block_tokens,
        "num_blocks": num_blocks,
        "results": results,
    }


def run_ablation(
    *,
    input_path: Path,
    dtype_name: str,
    vocab_size: int,
    block_tokens: int,
    zstd_dict_kb: int,
    workers: int,
) -> dict[str, Any]:
    np_dtype, elem_bytes, dtype_code, raw_elem_label = _dtype_info(dtype_name)
    raw_bytes = input_path.stat().st_size
    if raw_bytes == 0:
        raise ValueError(f"input file is empty: {input_path}")
    if raw_bytes % elem_bytes != 0:
        raise ValueError(
            f"input size ({raw_bytes} B) is not a multiple of {dtype_name} ({elem_bytes} B)"
        )

    tokens = np.fromfile(input_path, dtype=np_dtype)
    total_tokens = int(tokens.size)
    if int(tokens.max()) >= vocab_size:
        raise ValueError(
            f"token id {int(tokens.max())} >= --vocab-size {vocab_size}"
        )
    raw_sha256 = hashlib.sha256(memoryview(tokens).cast("B")).hexdigest()
    num_blocks = (total_tokens + block_tokens - 1) // block_tokens
    blk_label = _format_block_label(block_tokens)
    target_dict_bytes = zstd_dict_kb * 1024

    # Prepare raw blocks and frequency-rank remapped blocks
    raw_blocks = [
        tokens[i : min(total_tokens, i + block_tokens)].tobytes()
        for i in range(0, total_tokens, block_tokens)
    ]

    t_rank0 = time.perf_counter()
    rank_to_tok, _, remapped_tokens = _build_frequency_rank_map(tokens, vocab_size, np_dtype)
    rank_map_zstd_bytes = zstd.ZstdCompressor(level=19).compress(rank_to_tok.tobytes())
    rank_prep_s = time.perf_counter() - t_rank0

    remapped_raw_arr = remapped_tokens.astype(np_dtype, copy=False)
    remapped_raw_blocks = [
        remapped_raw_arr[i : min(total_tokens, i + block_tokens)].tobytes()
        for i in range(0, total_tokens, block_tokens)
    ]

    t_uleb0 = time.perf_counter()
    uleb_blocks = [
        encode_uleb128_block(remapped_tokens[i : min(total_tokens, i + block_tokens)])
        for i in range(0, total_tokens, block_tokens)
    ]
    uleb_prep_s = time.perf_counter() - t_uleb0

    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="tokzip_ablation_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)

        # 1. raw
        raw_ok = _verify_raw_file(input_path, raw_sha256)
        records.append(
            {
                "codec": "raw",
                "size_bytes": raw_bytes,
                "overhead_bytes": 0,
                "index_bytes": 0,
                "encode_s": 0.0,
                "sha256_ok": raw_ok,
            }
        )

        # 2. zstd_block_4k (l=3)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(raw_blocks, level=3, workers=workers)
        p = work_dir / "zstd_block_l3.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=b"",
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = time.perf_counter() - t0
        records.append(
            {
                "codec": f"zstd_block_{blk_label} (l=3)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 3. zstd_dict_block_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        raw_dict_bytes = _train_zstd_block_dict(raw_blocks, target_dict_bytes=target_dict_bytes)
        frames = _compress_blocks_mt(raw_blocks, level=19, dict_bytes=raw_dict_bytes, workers=workers)
        p = work_dir / "zstd_dict_block_l19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=b"",
            dict_bytes=raw_dict_bytes,
            frames=frames,
        )
        enc_s = time.perf_counter() - t0
        records.append(
            {
                "codec": f"zstd_dict_block_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 4. rank_remap + uleb128 (raw)
        t0 = time.perf_counter()
        p = work_dir / "rank_uleb128_raw.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=0,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=uleb_blocks,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": "rank_remap + uleb128 (raw)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 5. rank_remap + uleb128 + zstd_4k (l=3)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(uleb_blocks, level=3, workers=workers)
        p = work_dir / "rank_uleb128_zstd3.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_{blk_label} (l=3)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 6. rank_remap + uleb128 + zstd_4k (l=19)
        t0 = time.perf_counter()
        frames = _compress_blocks_mt(uleb_blocks, level=19, workers=workers)
        p = work_dir / "rank_uleb128_zstd19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=b"",
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_{blk_label} (l=19)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 7. rank_remap + uleb128 + zstd_dict_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        uleb_dict_bytes = _train_zstd_block_dict(uleb_blocks, target_dict_bytes=target_dict_bytes)
        frames = _compress_blocks_mt(uleb_blocks, level=19, dict_bytes=uleb_dict_bytes, workers=workers)
        p = work_dir / "rank_uleb128_zstd_dict19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=1,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=uleb_dict_bytes,
            frames=frames,
        )
        enc_s = rank_prep_s + uleb_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + uleb128 + zstd_dict_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 8. rank_remap + u32_le/u16_le + zstd_dict_4k (l=19, 590 KiB dict)
        t0 = time.perf_counter()
        remap_raw_dict_bytes = _train_zstd_block_dict(
            remapped_raw_blocks, target_dict_bytes=target_dict_bytes
        )
        frames = _compress_blocks_mt(
            remapped_raw_blocks, level=19, dict_bytes=remap_raw_dict_bytes, workers=workers
        )
        p = work_dir / "rank_raw_zstd_dict19.abl"
        sz, ovh, idx_sz = _write_abl_container(
            p,
            dtype_code=dtype_code,
            compression_code=1,
            uleb128_flag=0,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            rank_map_zstd_bytes=rank_map_zstd_bytes,
            dict_bytes=remap_raw_dict_bytes,
            frames=frames,
        )
        enc_s = rank_prep_s + (time.perf_counter() - t0)
        records.append(
            {
                "codec": f"rank_remap + {raw_elem_label} + zstd_dict_{blk_label} (l=19, {zstd_dict_kb} KiB dict)",
                "size_bytes": sz,
                "overhead_bytes": ovh,
                "index_bytes": idx_sz,
                "encode_s": enc_s,
                "sha256_ok": _verify_abl_container(p, raw_sha256),
            }
        )

        # 9. tokpack (bigram_lz, 4K)
        tpk_path = work_dir / "shard_bigram_lz.tpk"
        t0 = time.perf_counter()
        tokpack.encode_bin(
            input_path,
            tpk_path,
            dtype_name,
            vocab_size=vocab_size,
            block_tokens=block_tokens,
            codec="bigram_lz",
        )
        enc_s = time.perf_counter() - t0
        tpk_ok, tpk_ovh, tpk_idx = _verify_tokpack_shard(tpk_path, raw_sha256)
        tpk_bytes = tpk_path.stat().st_size
        records.append(
            {
                "codec": f"tokpack (bigram_lz, {blk_label.upper()})",
                "size_bytes": tpk_bytes,
                "overhead_bytes": tpk_ovh,
                "index_bytes": tpk_idx,
                "encode_s": enc_s,
                "sha256_ok": tpk_ok,
            }
        )

    results: list[AblationResult] = []
    for rec in records:
        sz = int(rec["size_bytes"])
        ovh = int(rec["overhead_bytes"])
        results.append(
            AblationResult(
                codec=str(rec["codec"]),
                size_bytes=sz,
                size_mb=sz / 1e6,
                pct_raw=(sz / raw_bytes) * 100.0,
                bits_per_token=(sz * 8.0) / total_tokens,
                overhead_bytes=ovh,
                overhead_kib=ovh / 1024.0,
                index_bytes=int(rec["index_bytes"]),
                vs_tokpack_pct=((sz / tpk_bytes) - 1.0) * 100.0,
                encode_s=float(rec["encode_s"]),
                sha256_ok=bool(rec["sha256_ok"]),
            )
        )

    return {
        "input": str(input_path),
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "active_vocab": int(rank_to_tok.size),
        "total_tokens": total_tokens,
        "raw_bytes": raw_bytes,
        "raw_sha256": raw_sha256,
        "block_tokens": block_tokens,
        "num_blocks": num_blocks,
        "zstd_dict_kb": zstd_dict_kb,
        "rank_map_zstd_bytes": len(rank_map_zstd_bytes),
        "results": [asdict(r) for r in results],
    }


def _print_markdown(payload: dict[str, Any]) -> None:
    print(
        f"### Ablation: `{payload['input']}` "
        f"(dtype=`{payload['dtype']}`, vocab={payload['vocab_size']:,}, "
        f"active={payload['active_vocab']:,}, tokens={payload['total_tokens']:,}, "
        f"blocks={payload['num_blocks']:,} @ {payload['block_tokens']} tok/blk)"
    )
    print(
        f"- Raw SHA-256: `{payload['raw_sha256']}` | "
        f"zstd-19 rank_map: `{payload['rank_map_zstd_bytes']:,} B` "
        f"({payload['rank_map_zstd_bytes'] / 1024.0:.1f} KiB) | "
        f"Block index: `{payload['num_blocks'] * 8 + 8:,} B` "
        f"({(payload['num_blocks'] * 8 + 8) / 1024.0:.1f} KiB)"
    )
    print()
    print(
        "| Codec | Size (MB, 1e6 B) | % Raw | bits/tok | "
        "Model/Dict/Map Overhead (KiB) | vs tokpack (%) | SHA-256 |"
    )
    print("|---|---:|---:|---:|---:|---:|:---:|")
    for r in payload["results"]:
        sha_str = "PASS" if r["sha256_ok"] else "FAIL"
        vs_tpk = f"{r['vs_tokpack_pct']:+.2f}%"
        print(
            f"| {r['codec']} | {r['size_mb']:.3f} | {r['pct_raw']:.2f}% | "
            f"{r['bits_per_token']:.3f} | {r['overhead_kib']:.1f} | {vs_tpk} | {sha_str} |"
        )
    print()


def _print_components_markdown(payload: dict[str, Any]) -> None:
    print(
        f"### Component Ablation: `{payload['input']}` "
        f"(dtype=`{payload['dtype']}`, vocab={payload['vocab_size']:,}, "
        f"active={payload['active_vocab']:,}, tokens={payload['total_tokens']:,}, "
        f"blocks={payload['num_blocks']:,} @ {payload['block_tokens']} tok/blk)"
    )
    print(
        f"- Raw SHA-256: `{payload['raw_sha256']}` | "
        f"Block index: `{payload['num_blocks'] * 8 + 16:,} B` "
        f"({(payload['num_blocks'] * 8 + 16) / 1024.0:.1f} KiB)"
    )
    print()
    print(
        "| Stage / Codec | Kind | Size (MB, 1e6 B) | % Raw | bits/tok | "
        "Delta (bits/tok) | Model Overhead (KiB) | vs bigram_lz (%) | SHA-256 |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|:---:|")
    for r in payload["results"]:
        sha_val = r["sha256_ok"]
        sha_str = "N/A (sim)" if sha_val is None else ("PASS" if sha_val else "FAIL")
        delta_str = "-" if r["delta_bits_per_token"] is None else f"{r['delta_bits_per_token']:+.3f}"
        vs_tpk = f"{r['vs_tokpack_pct']:+.2f}%"
        print(
            f"| {r['codec']} | {r['kind']} | {r['size_mb']:.3f} | {r['pct_raw']:.2f}% | "
            f"{r['bits_per_token']:.3f} | {delta_str} | {r['overhead_kib']:.1f} | {vs_tpk} | {sha_str} |"
        )
    print()
    for r in payload["results"]:
        d = r.get("details") or {}
        if d:
            print(
                f"- `{r['codec']}`: direct_lit={d['direct_lit_pct']:.2f}%, "
                f"bucketed_lit={d['bucketed_lit_pct']:.2f}%, "
                f"bigram_hit={d['bigram_hit_pct']:.2f}%, "
                f"ev_rans={d['ev_rans_bytes'] / 1e6:.3f} MB, "
                f"extra_bits={d['extra_bits_bytes'] / 1e6:.3f} MB, "
                f"bigram_rows={d['bigram_rows']:,}, bigram_entries={d['bigram_entries']:,}"
            )
    print()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Council P0 ablation benchmark: frequency-rank remap + ULEB128 + zstd_dict vs tokpack."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to raw little-endian .bin token file")
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        required=True,
        help="Element dtype of input .bin",
    )
    parser.add_argument("--vocab-size", type=int, required=True, help="Vocabulary size (max token + 1)")
    parser.add_argument("--block-tokens", type=int, default=4096, help="Tokens per seekable block (default: 4096)")
    parser.add_argument("--zstd-dict-kb", type=int, default=590, help="Target zstd dict size in KiB (default: 590)")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="Worker threads for parallel block zstd compression",
    )
    parser.add_argument(
        "--components",
        action="store_true",
        help="Isolate tokpack's own internal stages (rans_order0 -> v2_literals_only -> v2_literals_plus_bigram -> bigram_lz)",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON results")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.vocab_size <= 0:
        raise ValueError("--vocab-size must be > 0")
    if args.dtype == "uint16" and args.vocab_size > 65536:
        raise ValueError("vocab_size > 65536 requires --dtype uint32")
    if args.block_tokens <= 0:
        raise ValueError("--block-tokens must be > 0")
    if args.zstd_dict_kb <= 0:
        raise ValueError("--zstd-dict-kb must be > 0")

    if args.components:
        payload = run_component_ablation(
            input_path=args.input,
            dtype_name=args.dtype,
            vocab_size=args.vocab_size,
            block_tokens=args.block_tokens,
        )
        _print_components_markdown(payload)
    else:
        payload = run_ablation(
            input_path=args.input,
            dtype_name=args.dtype,
            vocab_size=args.vocab_size,
            block_tokens=args.block_tokens,
            zstd_dict_kb=args.zstd_dict_kb,
            workers=max(1, args.workers),
        )
        _print_markdown(payload)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not all(r["sha256_ok"] is not False for r in payload["results"]):
        print("ERROR: one or more baselines failed SHA-256 verification", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
