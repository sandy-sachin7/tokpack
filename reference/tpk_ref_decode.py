#!/usr/bin/env python3
"""Independent, zero-dependency pure-Python reference decoder for TPK1 (.tpk) files.

Implements the complete `.tpk` v1 binary specification (`docs/FORMAT.md`) using
only the Python standard library, supporting both `CodecId = 1` (`RansOrder0`)
and `CodecId = 2` (`BigramLzRans`) for `uint16` and `uint32` token shards.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

MAGIC = b"TPK1"
FORMAT_VERSION = 1
HEADER_SIZE = 65
MIN_FILE_SIZE = HEADER_SIZE + 8

DTYPE_U16 = 1
DTYPE_U32 = 2
DTYPE_NAMES = {
    DTYPE_U16: "uint16",
    DTYPE_U32: "uint32",
}

CODEC_RANS_ORDER0 = 1
CODEC_BIGRAM_LZ_RANS = 2
CODEC_MULTIMODAL_RVQ_RANS = 3
CODEC_NAMES = {
    CODEC_RANS_ORDER0: "rans_order0",
    CODEC_BIGRAM_LZ_RANS: "bigram_lz",
    CODEC_MULTIMODAL_RVQ_RANS: "multimodal_rvq",
}

NUM_RLE_SYMS = 16
MAX_RVQ_GROUPS = 32
MAX_RVQ_TOTAL_MODEL_SYMBOLS = 1 << 22
MIN_V3_GROUP_BYTES = 28
RLE_BUCKETS = (
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 1),
    (7, 2),
    (11, 3),
    (19, 4),
    (35, 5),
    (67, 6),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
)

MIN_PROB_BITS = 8
MAX_PROB_BITS = 14
MAX_VOCAB_SIZE = 1 << 24
MAX_U16_VOCAB_SIZE = 65_536
MAX_BLOCK_TOKENS = 1 << 24

RANS_L = 1 << 16

MAX_BIGRAM_K = 64
MAX_BIGRAM_ENTRIES = 1 << 20
BASE_LZ = 64
MIN_LZ_LEN = 2
MAX_LZ_LEN = 17
BASE_LIT = 80
K_DIRECT = 1024
BASE_BKT = 1104
EVENT_VOCAB_SIZE = 1160
DIST_VOCAB_SIZE = 25
V2_EV_PROB_BITS = 13
V2_DIST_PROB_BITS = 10

MIN_V1_BLOCK_BYTES = 20
MIN_V2_BLOCK_BYTES = 36


@dataclass(frozen=True)
class FreqModel:
    prob_bits: int
    vocab_size: int
    is_empty: bool
    has_escape: bool
    slot_sym: tuple[int, ...]
    slot_freq: tuple[int, ...]
    slot_off: tuple[int, ...]


@dataclass(frozen=True)
class BigramLzModel:
    dtype_id: int
    vocab_size: int
    rank_to_tok: tuple[int, ...]
    bigram_rows: dict[int, tuple[int, int]]
    bigram_entries: tuple[int, ...]
    ev_model: FreqModel
    dist_model: FreqModel


@dataclass(frozen=True)
class RvqModel:
    shape_dims: tuple[int, ...]
    frame_stride: int
    vocab_size: int
    vocab_bits: int
    num_groups: int
    group_modes: tuple[int, ...]
    group_models: tuple[FreqModel, ...]


def _vocab_bits(vocab_size: int) -> int:
    return 0 if vocab_size <= 1 else (vocab_size - 1).bit_length()


def _decode_events_rans(
    data: memoryview, num_events: int, model: FreqModel
) -> list[int]:
    if len(data) < 16:
        raise ValueError("corrupt v3 rANS payload: shorter than 16 bytes")
    words_len = len(data) - 16
    if words_len & 1:
        raise ValueError("corrupt v3 rANS payload: odd word byte length")
    s0, s1, s2, s3 = struct.unpack_from("<4I", data, 0)
    if s0 < RANS_L or s1 < RANS_L or s2 < RANS_L or s3 < RANS_L:
        raise ValueError("corrupt v3 rANS payload: initial state < RANS_L")
    states = [s0, s1, s2, s3]
    num_words = words_len >> 1
    words = struct.unpack_from(f"<{num_words}H", data, 16) if num_words > 0 else ()

    prob_bits = model.prob_bits
    mask = (1 << prob_bits) - 1
    slot_sym = model.slot_sym
    slot_freq = model.slot_freq
    slot_off = model.slot_off

    word_pos = 0
    out = [0] * num_events
    for i in range(num_events):
        lane = i & 3
        s = states[lane]
        slot = s & mask
        sym = slot_sym[slot]
        s = slot_freq[slot] * (s >> prob_bits) + slot_off[slot]
        if s < RANS_L:
            if word_pos >= num_words:
                raise ValueError("corrupt v3 rANS payload: unexpected end of words")
            s = (s << 16) | words[word_pos]
            word_pos += 1
        states[lane] = s
        out[i] = sym

    if word_pos != num_words or states != [RANS_L, RANS_L, RANS_L, RANS_L]:
        raise ValueError("corrupt v3 rANS payload: unconsumed words or bad final states")
    return out


def _read_rvq_model(
    buf: memoryview,
    pos: int,
    end: int,
    vocab_size: int,
    prob_bits: int,
    total_tokens: int,
    block_tokens: int,
) -> tuple[RvqModel, int]:
    if pos + 1 > end:
        raise ValueError("unexpected EOF reading RvqModel ndims")
    ndims = buf[pos]
    pos += 1
    if ndims not in (2, 3):
        raise ValueError(f"multimodal ndims must be 2 or 3, got {ndims}")
    dims_bytes = ndims * 8
    if pos + dims_bytes > end:
        raise ValueError("unexpected EOF reading RvqModel shape_dims")
    shape_dims = struct.unpack_from(f"<{ndims}Q", buf, pos)
    pos += dims_bytes

    frame_stride = 1
    for d in shape_dims[1:]:
        if d == 0:
            raise ValueError("multimodal spatial/codebook dimension must be > 0")
        frame_stride *= d
    if shape_dims[0] * frame_stride != total_tokens:
        raise ValueError(
            f"shape product {shape_dims[0] * frame_stride} != total_tokens {total_tokens}"
        )
    if block_tokens <= 0:
        raise ValueError("block_tokens must be > 0")
    if block_tokens % frame_stride != 0:
        raise ValueError(
            f"block_tokens {block_tokens} not divisible by frame_stride {frame_stride}"
        )

    if pos + 2 > end:
        raise ValueError("unexpected EOF reading RvqModel num_groups")
    num_groups = struct.unpack_from("<H", buf, pos)[0]
    pos += 2
    if num_groups == 0 or num_groups > MAX_RVQ_GROUPS:
        raise ValueError(f"num_groups {num_groups} outside 1..={MAX_RVQ_GROUPS}")
    if num_groups > frame_stride:
        raise ValueError(f"num_groups {num_groups} exceeds frame_stride {frame_stride}")
    if ndims == 3 and num_groups != 1:
        raise ValueError(f"3D shape requires num_groups=1, got {num_groups}")

    max_ev_vocab = vocab_size + NUM_RLE_SYMS + 1
    if num_groups * max_ev_vocab > MAX_RVQ_TOTAL_MODEL_SYMBOLS:
        raise ValueError(
            f"aggregate RVQ model symbols ({num_groups} * {max_ev_vocab}) "
            f"exceed maximum {MAX_RVQ_TOTAL_MODEL_SYMBOLS}"
        )

    if pos + num_groups > end:
        raise ValueError("unexpected EOF reading RvqModel group_modes")
    group_modes = tuple(buf[pos : pos + num_groups])
    pos += num_groups
    for m in group_modes:
        if m not in (0, 1):
            raise ValueError(f"unknown RVQ group mode {m}")

    group_models: list[FreqModel] = []
    for m in group_modes:
        ev_vocab = vocab_size if m == 0 else vocab_size + NUM_RLE_SYMS
        fm, pos = _read_freq_model(buf, pos, end, ev_vocab, prob_bits)
        if total_tokens > 0 and fm.is_empty:
            raise ValueError("non-empty multimodal shard cannot use empty group FreqModel")
        group_models.append(fm)

    return (
        RvqModel(
            shape_dims=shape_dims,
            frame_stride=frame_stride,
            vocab_size=vocab_size,
            vocab_bits=_vocab_bits(vocab_size),
            num_groups=num_groups,
            group_modes=group_modes,
            group_models=tuple(group_models),
        ),
        pos,
    )


def _decode_rvq_block(
    data: memoryview, num_tokens: int, model: RvqModel
) -> list[int]:
    fs = model.frame_stride
    if fs == 0 or num_tokens % fs != 0:
        raise ValueError("corrupt v3 block: num_tokens not divisible by frame_stride")
    f = num_tokens // fs
    ng = model.num_groups
    vb = model.vocab_bits
    vocab_size = model.vocab_size
    out = [0] * num_tokens
    pos = 0

    for g in range(ng):
        if pos + 12 > len(data):
            raise ValueError("corrupt v3 block: truncated group header")
        num_events, rans_len, extra_len = struct.unpack_from("<3I", data, pos)
        pos += 12
        rans_end = pos + rans_len
        extra_end = rans_end + extra_len
        if extra_end > len(data):
            raise ValueError("corrupt v3 block: group payload exceeds block size")
        rans_slice = data[pos:rans_end]
        extra_slice = data[rans_end:extra_end]
        pos = extra_end

        mode = model.group_modes[g]
        fm = model.group_models[g]
        escape_sym = vocab_size if mode == 0 else vocab_size + NUM_RLE_SYMS
        max_events = f * len(range(g, fs, ng))
        if num_events > max_events:
            raise ValueError("corrupt v3 block: num_events exceeds group capacity")
        events = _decode_events_rans(rans_slice, num_events, fm)
        br = BitReader(extra_slice)
        ev_idx = 0

        for s in range(g, fs, ng):
            if mode == 0:
                for t in range(f):
                    if ev_idx >= len(events):
                        raise ValueError("corrupt v3 block: ran out of events")
                    ev = events[ev_idx]
                    ev_idx += 1
                    tok = br.read_bits(vb) if ev == escape_sym else ev
                    if tok >= vocab_size:
                        raise ValueError(f"corrupt v3 block: token {tok} >= vocab_size")
                    out[t * fs + s] = tok
            else:
                t = 0
                prev: int | None = None
                while t < f:
                    if ev_idx >= len(events):
                        raise ValueError("corrupt v3 block: ran out of events")
                    ev = events[ev_idx]
                    ev_idx += 1
                    if ev < vocab_size:
                        out[t * fs + s] = ev
                        prev = ev
                        t += 1
                    elif ev == escape_sym:
                        tok = br.read_bits(vb)
                        if tok >= vocab_size:
                            raise ValueError(f"corrupt v3 block: token {tok} >= vocab_size")
                        out[t * fs + s] = tok
                        prev = tok
                        t += 1
                    else:
                        if prev is None:
                            raise ValueError("corrupt v3 block: RLE repeat before first token")
                        code = ev - vocab_size
                        if code >= len(RLE_BUCKETS):
                            raise ValueError(f"corrupt v3 block: invalid RLE code {code}")
                        base, eb = RLE_BUCKETS[code]
                        run_len = base + (br.read_bits(eb) if eb > 0 else 0)
                        if run_len == 0 or t + run_len > f:
                            raise ValueError("corrupt v3 block: RLE run overflows frame count")
                        for k in range(run_len):
                            out[(t + k) * fs + s] = prev
                        t += run_len

        if ev_idx != len(events):
            raise ValueError("corrupt v3 block: unconsumed events")
        br.finish()

    if pos != len(data):
        raise ValueError("corrupt v3 block: trailing bytes after groups")
    return out


class BitReader:
    """LSB-first little-endian shift-register bitstream reader."""

    def __init__(self, data: memoryview | bytes) -> None:
        self._data = data
        self._pos = 0
        self._acc = 0
        self._bits = 0

    def read_bits(self, nbits: int) -> int:
        if nbits == 0:
            return 0
        if nbits < 0 or nbits > 24:
            raise ValueError(f"invalid bit count {nbits}")
        while self._bits < nbits:
            if self._pos >= len(self._data):
                raise ValueError("corrupt block: unexpected end of extra_bits stream")
            self._acc |= self._data[self._pos] << self._bits
            self._bits += 8
            self._pos += 1
        val = self._acc & ((1 << nbits) - 1)
        self._acc >>= nbits
        self._bits -= nbits
        return val

    def finish(self) -> None:
        if self._pos != len(self._data) or self._bits >= 8 or self._acc != 0:
            raise ValueError(
                "corrupt block: unconsumed bytes or non-zero padding in extra_bits"
            )


def _read_u32_at(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    if pos + 4 > end:
        raise ValueError("unexpected EOF reading u32")
    val = struct.unpack_from("<I", buf, pos)[0]
    return val, pos + 4


def _read_freq_model(
    buf: memoryview,
    pos: int,
    end: int,
    vocab_size: int,
    prob_bits: int,
) -> tuple[FreqModel, int]:
    if not (MIN_PROB_BITS <= prob_bits <= MAX_PROB_BITS):
        raise ValueError(f"invalid prob_bits {prob_bits}")
    if vocab_size > MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}")

    scale = 1 << prob_bits
    num_active, pos = _read_u32_at(buf, pos, end)
    if num_active > scale:
        raise ValueError(f"num_active {num_active} exceeds scale {scale}")
    if vocab_size == 0 and num_active > 0:
        raise ValueError("non-empty frequency model for vocab_size 0")
    if num_active > vocab_size + 1:
        raise ValueError(f"num_active {num_active} exceeds vocab_size + 1")

    table_bytes = num_active * 8
    if pos + table_bytes > end:
        raise ValueError("unexpected EOF reading FreqModel entries")

    if num_active == 0:
        return (
            FreqModel(
                prob_bits=prob_bits,
                vocab_size=vocab_size,
                is_empty=True,
                has_escape=False,
                slot_sym=(),
                slot_freq=(),
                slot_off=(),
            ),
            pos,
        )

    raw_entries = struct.unpack_from(f"<{num_active * 2}I", buf, pos)
    pos += table_bytes

    slot_sym = [0] * scale
    slot_freq = [0] * scale
    slot_off = [0] * scale
    prev_sym = -1
    cdf = 0
    has_escape = False

    for i in range(0, len(raw_entries), 2):
        sym = raw_entries[i]
        freq = raw_entries[i + 1]
        if sym > vocab_size:
            raise ValueError(f"symbol {sym} exceeds vocab_size {vocab_size}")
        if sym <= prev_sym:
            raise ValueError(
                f"FreqModel symbols must be strictly ascending ({sym} after {prev_sym})"
            )
        if freq == 0:
            raise ValueError(f"active symbol {sym} has zero frequency")
        if cdf + freq > scale:
            raise ValueError("FreqModel frequency sum exceeds scale")

        if sym == vocab_size:
            has_escape = True
        for off in range(freq):
            slot = cdf + off
            slot_sym[slot] = sym
            slot_freq[slot] = freq
            slot_off[slot] = off

        cdf += freq
        prev_sym = sym

    if cdf != scale:
        raise ValueError(f"FreqModel frequency sum {cdf} != scale {scale}")

    return (
        FreqModel(
            prob_bits=prob_bits,
            vocab_size=vocab_size,
            is_empty=False,
            has_escape=has_escape,
            slot_sym=tuple(slot_sym),
            slot_freq=tuple(slot_freq),
            slot_off=tuple(slot_off),
        ),
        pos,
    )


def _decode_rans_block(
    data: memoryview,
    num_tokens: int,
    model: FreqModel,
    token_width: int,
) -> list[int]:
    if num_tokens == 0:
        if len(data) != 0:
            raise ValueError("non-empty payload for zero-token block")
        return []

    if model.is_empty:
        raise ValueError("non-empty block cannot use empty FreqModel")

    max_vocab = MAX_U16_VOCAB_SIZE if token_width == 2 else MAX_VOCAB_SIZE
    if model.vocab_size > max_vocab:
        raise ValueError(f"model vocab_size {model.vocab_size} exceeds {max_vocab}")

    if len(data) < 4:
        raise ValueError("corrupt rANS block: truncated header")

    num_escapes = struct.unpack_from("<I", data, 0)[0]
    if num_escapes > num_tokens:
        raise ValueError("corrupt rANS block: num_escapes exceeds num_tokens")
    if not model.has_escape and num_escapes != 0:
        raise ValueError("corrupt rANS block: escapes present without escape symbol")

    states_start = 4 + num_escapes * token_width
    header_end = states_start + 16
    if len(data) < header_end:
        raise ValueError("corrupt rANS block: truncated escapes or states")

    words_len = len(data) - header_end
    if words_len & 1:
        raise ValueError("corrupt rANS block: odd renormalization byte length")

    s0, s1, s2, s3 = struct.unpack_from("<4I", data, states_start)
    if s0 < RANS_L or s1 < RANS_L or s2 < RANS_L or s3 < RANS_L:
        raise ValueError("corrupt rANS block: initial lane state < RANS_L")
    states = [s0, s1, s2, s3]

    if num_escapes > 0:
        esc_fmt = f"<{num_escapes}{'H' if token_width == 2 else 'I'}"
        escapes = struct.unpack_from(esc_fmt, data, 4)
    else:
        escapes = ()

    num_words = words_len >> 1
    words = struct.unpack_from(f"<{num_words}H", data, header_end) if num_words > 0 else ()

    prob_bits = model.prob_bits
    mask = (1 << prob_bits) - 1
    slot_sym = model.slot_sym
    slot_freq = model.slot_freq
    slot_off = model.slot_off
    escape_sym = model.vocab_size
    has_escape = model.has_escape
    vocab_size = model.vocab_size

    word_pos = 0
    esc_pos = 0
    out = [0] * num_tokens

    for i in range(num_tokens):
        lane = i & 3
        s = states[lane]
        slot = s & mask
        sym = slot_sym[slot]
        s = slot_freq[slot] * (s >> prob_bits) + slot_off[slot]
        if s < RANS_L:
            if word_pos >= num_words:
                raise ValueError("corrupt rANS block: unexpected end of words")
            s = (s << 16) | words[word_pos]
            word_pos += 1
        states[lane] = s

        if has_escape and sym == escape_sym:
            if esc_pos >= num_escapes:
                raise ValueError("corrupt rANS block: unexpected end of escapes")
            tok = escapes[esc_pos]
            esc_pos += 1
            if tok >= vocab_size:
                raise ValueError(f"corrupt rANS block: escaped token {tok} >= vocab_size")
            out[i] = tok
        else:
            out[i] = sym

    if (
        word_pos != num_words
        or esc_pos != num_escapes
        or states[0] != RANS_L
        or states[1] != RANS_L
        or states[2] != RANS_L
        or states[3] != RANS_L
    ):
        raise ValueError("corrupt rANS block: unconsumed data or invalid final states")

    return out


def _read_bigram_lz_model(
    buf: memoryview,
    pos: int,
    end: int,
    dtype_id: int,
    vocab_size: int,
) -> tuple[BigramLzModel, int]:
    token_width = 2 if dtype_id == DTYPE_U16 else 4
    tok_char = "H" if dtype_id == DTYPE_U16 else "I"

    num_ranks, pos = _read_u32_at(buf, pos, end)
    if num_ranks > vocab_size:
        raise ValueError(f"num_ranks {num_ranks} exceeds vocab_size {vocab_size}")
    ranks_bytes = num_ranks * token_width
    if pos + ranks_bytes > end:
        raise ValueError("unexpected EOF reading rank_to_tok")
    if num_ranks > 0:
        rank_to_tok = struct.unpack_from(f"<{num_ranks}{tok_char}", buf, pos)
        pos += ranks_bytes
        seen: set[int] = set()
        for tok in rank_to_tok:
            if tok >= vocab_size:
                raise ValueError(f"rank_to_tok token {tok} >= vocab_size {vocab_size}")
            if tok in seen:
                raise ValueError(f"duplicate token {tok} in rank_to_tok")
            seen.add(tok)
    else:
        rank_to_tok = ()

    num_rows, pos = _read_u32_at(buf, pos, end)
    num_entries, pos = _read_u32_at(buf, pos, end)
    if num_rows > vocab_size:
        raise ValueError(f"num_rows {num_rows} exceeds vocab_size {vocab_size}")
    if num_entries > MAX_BIGRAM_ENTRIES:
        raise ValueError(f"num_entries {num_entries} exceeds {MAX_BIGRAM_ENTRIES}")
    if (num_rows == 0) != (num_entries == 0):
        raise ValueError(
            f"inconsistent bigram header: num_rows={num_rows}, num_entries={num_entries}"
        )
    if num_rows > num_entries:
        raise ValueError(f"num_rows {num_rows} exceeds num_entries {num_entries}")
    if num_entries > num_rows * MAX_BIGRAM_K:
        raise ValueError(f"num_entries {num_entries} exceeds num_rows * {MAX_BIGRAM_K}")

    bigram_rows: dict[int, tuple[int, int]] = {}
    if num_rows > 0:
        rec_bytes = token_width + 1
        rows_bytes = num_rows * rec_bytes
        if pos + rows_bytes > end:
            raise ValueError("unexpected EOF reading bigram rows")
        row_struct = struct.Struct(f"<{tok_char}B")
        last_prev = -1
        running_entries = 0
        for _ in range(num_rows):
            prev_tok, row_len = row_struct.unpack_from(buf, pos)
            pos += rec_bytes
            if prev_tok >= vocab_size:
                raise ValueError(f"bigram prev_tok {prev_tok} >= vocab_size {vocab_size}")
            if prev_tok <= last_prev:
                raise ValueError(
                    f"bigram rows must have strictly ascending prev_tok ({prev_tok} after {last_prev})"
                )
            if row_len == 0 or row_len > MAX_BIGRAM_K:
                raise ValueError(f"bigram row_len {row_len} outside 1..={MAX_BIGRAM_K}")
            if running_entries + row_len > num_entries:
                raise ValueError("bigram row lengths sum past num_entries")
            bigram_rows[prev_tok] = (running_entries, row_len)
            running_entries += row_len
            last_prev = prev_tok
        if running_entries != num_entries:
            raise ValueError(
                f"bigram row lengths sum {running_entries} != num_entries {num_entries}"
            )

    if num_entries > 0:
        bg_model, pos = _read_freq_model(buf, pos, end, vocab_size, MAX_PROB_BITS)
        if bg_model.is_empty:
            raise ValueError("non-empty bigram table cannot use empty FreqModel")
        bg_rans_len, pos = _read_u32_at(buf, pos, end)
        max_bg_rans_len = 20 + num_entries * (token_width + 2)
        if bg_rans_len < 20 or bg_rans_len > max_bg_rans_len:
            raise ValueError(
                f"bg_rans_len {bg_rans_len} outside 20..={max_bg_rans_len}"
            )
        if pos + bg_rans_len > end:
            raise ValueError("unexpected EOF reading compressed bigram entries")
        bg_rans_slice = buf[pos : pos + bg_rans_len]
        pos += bg_rans_len
        decoded_entries = _decode_rans_block(
            bg_rans_slice, num_entries, bg_model, token_width
        )
        for tok in decoded_entries:
            if tok >= vocab_size:
                raise ValueError(f"decoded bigram entry {tok} >= vocab_size {vocab_size}")
        bigram_entries = tuple(decoded_entries)
    else:
        bigram_entries = ()

    ev_model, pos = _read_freq_model(buf, pos, end, EVENT_VOCAB_SIZE, V2_EV_PROB_BITS)
    dist_model, pos = _read_freq_model(buf, pos, end, DIST_VOCAB_SIZE, V2_DIST_PROB_BITS)

    return (
        BigramLzModel(
            dtype_id=dtype_id,
            vocab_size=vocab_size,
            rank_to_tok=rank_to_tok,
            bigram_rows=bigram_rows,
            bigram_entries=bigram_entries,
            ev_model=ev_model,
            dist_model=dist_model,
        ),
        pos,
    )


def _decode_bigram_lz_block(
    data: memoryview,
    num_tokens: int,
    model: BigramLzModel,
) -> list[int]:
    if num_tokens == 0:
        if len(data) != 0:
            raise ValueError("non-empty payload for zero-token v2 block")
        return []

    if len(data) < 16:
        raise ValueError("corrupt v2 block: truncated header")

    num_events, num_lz, ev_rans_len, dist_rans_len = struct.unpack_from("<4I", data, 0)
    if num_events == 0 or num_events > num_tokens or num_lz > num_events:
        raise ValueError("corrupt v2 block: invalid event/lz counts")

    min_tokens = num_events + num_lz * (MIN_LZ_LEN - 1)
    max_tokens = num_events + num_lz * (MAX_LZ_LEN - 1)
    if num_tokens < min_tokens or num_tokens > max_tokens:
        raise ValueError("corrupt v2 block: token count outside LZ length bounds")

    if ev_rans_len < MIN_V1_BLOCK_BYTES:
        raise ValueError("corrupt v2 block: ev_rans_len < 20")
    if (num_lz == 0 and dist_rans_len != 0) or (
        num_lz > 0 and dist_rans_len < MIN_V1_BLOCK_BYTES
    ):
        raise ValueError("corrupt v2 block: invalid dist_rans_len")

    ev_end = 16 + ev_rans_len
    dist_end = ev_end + dist_rans_len
    if dist_end > len(data):
        raise ValueError("corrupt v2 block: rANS sections exceed block length")

    ev_bytes = data[16:ev_end]
    dist_bytes = data[ev_end:dist_end]
    extra_bytes = data[dist_end:]

    events = _decode_rans_block(ev_bytes, num_events, model.ev_model, 2)
    dist_codes = (
        _decode_rans_block(dist_bytes, num_lz, model.dist_model, 2)
        if num_lz > 0
        else []
    )

    br = BitReader(extra_bytes)
    out = [0] * num_tokens
    pos = 0
    lz_idx = 0

    rank_to_tok = model.rank_to_tok
    num_ranks = len(rank_to_tok)
    bigram_rows = model.bigram_rows
    bigram_entries = model.bigram_entries
    vocab_size = model.vocab_size

    for ev in events:
        if ev < BASE_LZ:
            if pos == 0 or pos >= num_tokens:
                raise ValueError("corrupt v2 block: bigram event at invalid position")
            prev = out[pos - 1]
            row = bigram_rows.get(prev)
            if row is None or ev >= row[1]:
                raise ValueError("corrupt v2 block: bigram rank out of bounds")
            tok = bigram_entries[row[0] + ev]
            if tok >= vocab_size:
                raise ValueError("corrupt v2 block: bigram token out of bounds")
            out[pos] = tok
            pos += 1
        elif ev < BASE_LIT:
            ml = (ev - BASE_LZ) + MIN_LZ_LEN
            if lz_idx >= num_lz:
                raise ValueError("corrupt v2 block: missing dist_code for LZ match")
            code = dist_codes[lz_idx]
            lz_idx += 1
            if code > 24:
                raise ValueError(f"corrupt v2 block: dist_code {code} > 24")
            extra = br.read_bits(code)
            dist = (1 << code) | extra
            if dist == 0 or dist > pos or ml > num_tokens - pos:
                raise ValueError("corrupt v2 block: invalid LZ distance or match length")
            src = pos - dist
            for k in range(ml):
                out[pos + k] = out[src + k]
            pos += ml
        elif ev < BASE_BKT:
            rk = ev - BASE_LIT
            if rk >= num_ranks or pos >= num_tokens:
                raise ValueError("corrupt v2 block: direct literal rank/pos out of bounds")
            tok = rank_to_tok[rk]
            if tok >= vocab_size:
                raise ValueError("corrupt v2 block: literal token out of bounds")
            out[pos] = tok
            pos += 1
        elif ev < EVENT_VOCAB_SIZE:
            idx = ev - BASE_BKT
            bl = 10 + (idx >> 2)
            sub = idx & 3
            eb = bl - 2
            extra = br.read_bits(eb)
            rk = ((4 | sub) << eb) | extra
            if rk >= num_ranks or pos >= num_tokens:
                raise ValueError("corrupt v2 block: bucketed literal rank/pos out of bounds")
            tok = rank_to_tok[rk]
            if tok >= vocab_size:
                raise ValueError("corrupt v2 block: bucketed token out of bounds")
            out[pos] = tok
            pos += 1
        else:
            raise ValueError(f"corrupt v2 block: invalid event symbol {ev}")

    if pos != num_tokens or lz_idx != num_lz:
        raise ValueError("corrupt v2 block: decoded length or LZ count mismatch")
    br.finish()
    return out


def _parse_doc1_payload(payload: memoryview, total_tokens: int) -> list[int]:
    if len(payload) < 8:
        raise ValueError("DOC1 payload shorter than 8-byte num_docs")
    num_docs = struct.unpack_from("<Q", payload, 0)[0]
    if total_tokens == 0 and num_docs != 0:
        raise ValueError(f"empty shard DOC1 must have num_docs=0, got {num_docs}")
    if num_docs > total_tokens:
        raise ValueError(f"DOC1 num_docs {num_docs} exceeds total_tokens {total_tokens}")
    varint_bytes = len(payload) - 8
    if num_docs > varint_bytes:
        raise ValueError(
            f"DOC1 num_docs {num_docs} exceeds available {varint_bytes} payload bytes"
        )
    doc_lengths: list[int] = []
    pos = 8
    running = 0
    for doc_idx in range(num_docs):
        value = 0
        shift = 0
        while True:
            if pos >= len(payload):
                raise ValueError(f"DOC1 document {doc_idx} truncated ULEB128 varint")
            byte = payload[pos]
            pos += 1
            if shift >= 64 or (shift == 63 and (byte & 0x7E) != 0):
                raise ValueError(f"DOC1 document {doc_idx} ULEB128 varint overflows u64")
            value |= (byte & 0x7F) << shift
            if (byte & 0x80) == 0:
                break
            shift += 7
            if shift >= 64:
                raise ValueError(f"DOC1 document {doc_idx} ULEB128 varint overflows u64")
        if value == 0 or value > total_tokens:
            raise ValueError(
                f"DOC1 document {doc_idx} length {value} outside 1..={total_tokens}"
            )
        running += value
        if running > total_tokens:
            raise ValueError("DOC1 document length sum exceeds total_tokens")
        doc_lengths.append(value)
    if pos != len(payload):
        raise ValueError(f"DOC1 has {len(payload) - pos} trailing payload bytes")
    if running != total_tokens:
        raise ValueError(
            f"DOC1 document length sum {running} != total_tokens {total_tokens}"
        )
    return doc_lengths


def _parse_footer_tlvs(
    view: memoryview, ext_start: int, footer_end: int, total_tokens: int
) -> list[int] | None:
    pos = ext_start
    doc_lengths: list[int] | None = None
    while pos < footer_end:
        remaining = footer_end - pos
        if remaining < 12:
            raise ValueError(
                f"truncated TLV record header at footer byte {pos} "
                f"({remaining} bytes remain)"
            )
        tag = bytes(view[pos : pos + 4])
        payload_len = struct.unpack_from("<I", view, pos + 4)[0]
        payload_start = pos + 8
        payload_end = payload_start + payload_len
        record_end = payload_end + 4
        if record_end > footer_end:
            raise ValueError(
                f"truncated TLV record {tag!r}: need {record_end - ext_start} "
                f"extension bytes, have {footer_end - ext_start}"
            )
        stored_crc = struct.unpack_from("<I", view, payload_end)[0]
        actual_crc = zlib.crc32(view[pos:payload_end]) & 0xFFFFFFFF
        if actual_crc != stored_crc:
            raise ValueError(
                f"TLV record {tag!r} CRC32 mismatch: expected {stored_crc:#010x}, "
                f"got {actual_crc:#010x}"
            )
        if tag == b"DOC1":
            if doc_lengths is not None:
                raise ValueError("duplicate DOC1 TLV record")
            doc_lengths = _parse_doc1_payload(
                view[payload_start:payload_end], total_tokens
            )
        pos = record_end
    return doc_lengths


def decode_tpk_bytes(data: bytes | bytearray | memoryview) -> tuple[dict[str, Any], bytes]:
    """Parse, validate, decode, and SHA-256-verify an in-memory `.tpk` byte buffer."""
    view = memoryview(data)
    file_len = len(view)
    if file_len < MIN_FILE_SIZE:
        raise ValueError(f"container too short ({file_len} bytes, minimum {MIN_FILE_SIZE})")

    if view[0:4].tobytes() != MAGIC:
        raise ValueError("invalid magic bytes (expected TPK1)")

    version, dtype_id, codec_id, prob_bits = struct.unpack_from("<HBBB", view, 4)
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported format version: {version}")
    if dtype_id not in DTYPE_NAMES:
        raise ValueError(f"unknown dtype id: {dtype_id}")
    if codec_id not in CODEC_NAMES:
        raise ValueError(f"unknown codec id: {codec_id}")
    if not (MIN_PROB_BITS <= prob_bits <= MAX_PROB_BITS):
        raise ValueError(
            f"prob_bits {prob_bits} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}"
        )
    if codec_id == CODEC_BIGRAM_LZ_RANS and prob_bits != V2_EV_PROB_BITS:
        raise ValueError(
            f"BigramLzRans requires prob_bits={V2_EV_PROB_BITS}, got {prob_bits}"
        )

    vocab_size, block_tokens, total_tokens, num_blocks = struct.unpack_from(
        "<IIQQ", view, 9
    )
    sha256_bytes = view[33:65].tobytes()

    if block_tokens == 0 or block_tokens > MAX_BLOCK_TOKENS:
        raise ValueError(f"invalid block_tokens {block_tokens}")
    if dtype_id == DTYPE_U16 and vocab_size > MAX_U16_VOCAB_SIZE:
        raise ValueError(f"vocab_size {vocab_size} exceeds U16 maximum {MAX_U16_VOCAB_SIZE}")
    if vocab_size > MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}")
    if total_tokens > 0 and vocab_size == 0:
        raise ValueError("vocab_size must be > 0 when total_tokens > 0")

    expected_blocks = (
        0 if total_tokens == 0 else (total_tokens + block_tokens - 1) // block_tokens
    )
    if num_blocks != expected_blocks:
        raise ValueError(
            f"num_blocks {num_blocks} does not match expected {expected_blocks}"
        )

    footer_offset = struct.unpack_from("<Q", view, file_len - 8)[0]
    max_footer_offset = file_len - 8
    if footer_offset < HEADER_SIZE or footer_offset > max_footer_offset:
        raise ValueError(
            f"footer_offset {footer_offset} out of range {HEADER_SIZE}..={max_footer_offset}"
        )

    pos = HEADER_SIZE
    v1_model: FreqModel | None = None
    v2_model: BigramLzModel | None = None
    v3_model: RvqModel | None = None

    if codec_id == CODEC_RANS_ORDER0:
        v1_model, pos = _read_freq_model(
            view, pos, footer_offset, vocab_size, prob_bits
        )
        if total_tokens > 0 and v1_model.is_empty:
            raise ValueError("non-empty shard cannot use empty frequency model")
    elif codec_id == CODEC_BIGRAM_LZ_RANS:
        v2_model, pos = _read_bigram_lz_model(
            view, pos, footer_offset, dtype_id, vocab_size
        )
        if total_tokens > 0 and v2_model.ev_model.is_empty:
            raise ValueError("non-empty shard cannot use empty event model")
    else:
        v3_model, pos = _read_rvq_model(
            view,
            pos,
            footer_offset,
            vocab_size,
            prob_bits,
            total_tokens,
            block_tokens,
        )

    payload_start = pos
    if payload_start > footer_offset:
        raise ValueError("model section exceeds footer_offset")
    payload_len = footer_offset - payload_start

    index_len = (file_len - 8) - footer_offset
    expected_offset_bytes = (num_blocks + 1) * 8
    expected_with_crc_bytes = expected_offset_bytes + num_blocks * 4
    expected_with_meta_crc_bytes = expected_with_crc_bytes + 4
    metadata_crc32: int | None = None
    has_tlvs = False
    if index_len == expected_offset_bytes:
        block_crc32: tuple[int, ...] | None = None
    elif num_blocks > 0 and index_len == expected_with_crc_bytes:
        block_crc32 = struct.unpack_from(
            f"<{num_blocks}I", view, footer_offset + expected_offset_bytes
        )
    elif index_len == expected_with_meta_crc_bytes:
        block_crc32 = (
            struct.unpack_from(
                f"<{num_blocks}I", view, footer_offset + expected_offset_bytes
            )
            if num_blocks > 0
            else ()
        )
        metadata_crc32 = struct.unpack_from(
            "<I", view, footer_offset + expected_with_crc_bytes
        )[0]
    elif index_len > expected_with_meta_crc_bytes:
        has_tlvs = True
        block_crc32 = (
            struct.unpack_from(
                f"<{num_blocks}I", view, footer_offset + expected_offset_bytes
            )
            if num_blocks > 0
            else ()
        )
        metadata_crc32 = struct.unpack_from(
            "<I", view, footer_offset + expected_with_crc_bytes
        )[0]
    else:
        raise ValueError(
            f"expected {expected_offset_bytes}, {expected_with_crc_bytes}, "
            f"{expected_with_meta_crc_bytes}, or {expected_with_meta_crc_bytes}+TLV "
            f"BlockIndex bytes, got {index_len}"
        )

    if metadata_crc32 is not None:
        actual_meta_crc = zlib.crc32(view[:payload_start]) & 0xFFFFFFFF
        if actual_meta_crc != metadata_crc32:
            raise ValueError("metadata CRC32 mismatch")

    doc_lengths: list[int] | None = None
    if has_tlvs:
        doc_lengths = _parse_footer_tlvs(
            view,
            footer_offset + expected_with_meta_crc_bytes,
            footer_offset + index_len,
            total_tokens,
        )

    offsets = struct.unpack_from(f"<{num_blocks + 1}Q", view, footer_offset)
    if offsets[0] != 0 or offsets[-1] != payload_len:
        raise ValueError(
            f"BlockIndex must span 0..={payload_len}, got {offsets[0]}..={offsets[-1]}"
        )
    if codec_id == CODEC_RANS_ORDER0:
        min_block_bytes = MIN_V1_BLOCK_BYTES
    elif codec_id == CODEC_BIGRAM_LZ_RANS:
        min_block_bytes = MIN_V2_BLOCK_BYTES
    else:
        assert v3_model is not None
        min_block_bytes = v3_model.num_groups * MIN_V3_GROUP_BYTES
    for block_idx in range(num_blocks):
        if offsets[block_idx] > offsets[block_idx + 1]:
            raise ValueError(
                f"non-monotonic BlockIndex offsets at {block_idx}: "
                f"{offsets[block_idx]} > {offsets[block_idx + 1]}"
            )
        block_bytes = offsets[block_idx + 1] - offsets[block_idx]
        if block_bytes < min_block_bytes:
            raise ValueError(
                f"block {block_idx} payload {block_bytes} below minimum {min_block_bytes}"
            )

    token_width = 2 if dtype_id == DTYPE_U16 else 4
    tok_char = "H" if dtype_id == DTYPE_U16 else "I"
    chunks: list[bytes] = []

    for block_idx in range(num_blocks):
        block_start_tok = block_idx * block_tokens
        count = min(block_tokens, total_tokens - block_start_tok)
        blk_slice = view[
            payload_start + offsets[block_idx] : payload_start + offsets[block_idx + 1]
        ]
        if block_crc32 is not None:
            actual_crc = zlib.crc32(blk_slice) & 0xFFFFFFFF
            if actual_crc != block_crc32[block_idx]:
                raise ValueError(
                    f"block {block_idx} CRC32 mismatch: got {actual_crc:#010x}, "
                    f"expected {block_crc32[block_idx]:#010x}"
                )
        if codec_id == CODEC_RANS_ORDER0:
            assert v1_model is not None
            tokens = _decode_rans_block(blk_slice, count, v1_model, token_width)
        elif codec_id == CODEC_BIGRAM_LZ_RANS:
            assert v2_model is not None
            tokens = _decode_bigram_lz_block(blk_slice, count, v2_model)
        else:
            assert v3_model is not None
            tokens = _decode_rvq_block(blk_slice, count, v3_model)
        chunks.append(struct.pack(f"<{count}{tok_char}", *tokens))

    raw_bytes = b"".join(chunks)
    actual_sha256 = hashlib.sha256(raw_bytes).digest()
    if actual_sha256 != sha256_bytes:
        raise ValueError(
            f"SHA-256 checksum mismatch: expected {sha256_bytes.hex()}, "
            f"got {actual_sha256.hex()}"
        )

    header: dict[str, Any] = {
        "version": version,
        "dtype": DTYPE_NAMES[dtype_id],
        "dtype_id": dtype_id,
        "codec": CODEC_NAMES[codec_id],
        "codec_id": codec_id,
        "prob_bits": prob_bits,
        "vocab_size": vocab_size,
        "block_tokens": block_tokens,
        "total_tokens": total_tokens,
        "num_blocks": num_blocks,
        "sha256": sha256_bytes.hex(),
        "doc_count": None if doc_lengths is None else len(doc_lengths),
        "doc_lengths": doc_lengths,
        "tensor_shape": None if v3_model is None else list(v3_model.shape_dims),
    }
    return header, raw_bytes


def decode_tpk_file(path: str | Path) -> tuple[dict[str, Any], bytes]:
    """Read, validate, decode, and SHA-256-verify a `.tpk` file on disk."""
    data = Path(path).read_bytes()
    return decode_tpk_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-Python TPK1 (.tpk) reference decoder and SHA-256 verifier."
    )
    parser.add_argument("file", type=Path, help="Input .tpk shard path")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify header, structure, and full-stream SHA-256 without writing raw bytes",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write uncompressed little-endian raw token bytes to this path",
    )
    args = parser.parse_args(argv)

    try:
        header, raw_bytes = decode_tpk_file(args.file)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not args.verify_only and args.out is not None:
        args.out.write_bytes(raw_bytes)

    docs_msg = (
        f" docs={header['doc_count']}" if header["doc_count"] is not None else ""
    )
    print(
        f"OK {args.file}: codec={header['codec']} dtype={header['dtype']} "
        f"tokens={header['total_tokens']} blocks={header['num_blocks']}{docs_msg} "
        f"sha256={header['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
