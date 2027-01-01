# `.tpk` binary container specification (v1)

This document defines the exact byte-level wire format of `.tpk` (`TPK1` v1) files produced and read by `tokpack-core` (including the additive `DOC1` footer TLV extension introduced in v1.5). All multi-byte integers are little-endian.

## File layout

A `.tpk` file consists of five contiguous sections:

```text
+---------------------------+
| Header (65 bytes)         |  offset 0
+---------------------------+
| Model Section             |  offset 65 .. payload_start
+---------------------------+
| Block Payloads            |  offset payload_start .. footer_offset
+---------------------------+
| BlockIndex                |  offset footer_offset .. file_len - 8
+---------------------------+
| footer_offset (u64, 8 B)  |  offset file_len - 8 .. file_len
+---------------------------+
```

Minimum valid file length is `73` bytes (`HEADER_SIZE + 8`), though every valid file also includes a serialized model section and at least one `u64` entry in `BlockIndex`.

A remote HTTP or S3 reader can seek any block in O(1) range requests:

1. Fetch bytes `0..65` (`Header`) and the final 8 bytes (`footer_offset`).
2. Fetch `BlockIndex` at `footer_offset .. file_len - 8`.
3. Derive `payload_start = footer_offset - offsets[num_blocks]`.
4. Fetch the model section at `65 .. payload_start` once per shard.
5. Fetch block `i` at `(payload_start + offsets[i]) .. (payload_start + offsets[i + 1])`.

## 1. Header (`HEADER_SIZE = 65` bytes)

| Offset | Size | Field | Type | Constraints |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | `magic` | `[u8; 4]` | Must equal ASCII `"TPK1"` (`0x54 0x50 0x4B 0x31`) |
| 4 | 2 | `version` | `u16` | Must equal `1` |
| 6 | 1 | `dtype` | `u8` | `1` = `U16` (little-endian `u16`), `2` = `U32` (little-endian `u32`) |
| 7 | 1 | `codec` | `u8` | `1` = `RansOrder0`, `2` = `BigramLzRans`, `3` = `MultimodalRvqRans` |
| 8 | 1 | `prob_bits` | `u8` | Must be in `8..=14` (`13` required for `BigramLzRans` and `MultimodalRvqRans`) |
| 9 | 4 | `vocab_size` | `u32` | `<= 65_536` for `U16`, `<= 16_777_216` (`MAX_VOCAB_SIZE`) for `U32`; must be `> 0` if `total_tokens > 0` |
| 13 | 4 | `block_tokens` | `u32` | Must be in `1..=16_777_216` (`MAX_BLOCK_TOKENS`) |
| 17 | 8 | `total_tokens` | `u64` | Total token count in the shard (`0` allowed for empty shards) |
| 25 | 8 | `num_blocks` | `u64` | Must equal `ceil(total_tokens / block_tokens)` (`0` if `total_tokens == 0`) |
| 33 | 32 | `sha256` | `[u8; 32]` | SHA-256 digest of the uncompressed raw little-endian token byte stream |

Block `i` (`0 <= i < num_blocks`) contains `block_tokens` tokens, except the final block `num_blocks - 1` which contains `total_tokens - (num_blocks - 1) * block_tokens` tokens (`1..=block_tokens`).

## 2. Footer `BlockIndex` and trailer

- `BlockIndex` starts with `num_blocks + 1` little-endian `u64` byte offsets relative to `payload_start`.
- Offsets must be monotonically non-decreasing, with `offsets[0] == 0` and `offsets[num_blocks] == footer_offset - payload_start`.
- Starting in `v1.0.0-rc1`, when `num_blocks > 0`, `BlockIndex` appends `num_blocks` little-endian `u32` IEEE 802.3 CRC-32 checksums (polynomial `0xEDB88320`, matching `zlib.crc32`) computed over each compressed block payload `payload[offsets[i]..offsets[i + 1]]`.
- Starting in `v1.0.0`, `BlockIndex` also appends a 4-byte little-endian `metadata_crc32: u32` (IEEE 802.3 CRC-32 over `header[0..65] || model_bytes`). For empty shards (`num_blocks == 0`), the 0-entry per-block CRC table is omitted and `metadata_crc32` immediately follows `offsets[0]`.
- Decoders accept three exact legacy `BlockIndex` lengths:
  1. `(num_blocks + 1) * 8`: legacy `TPK1` without CRCs.
  2. `(num_blocks + 1) * 8 + num_blocks * 4` (when `num_blocks > 0`): `v1.0.0-rc1` with per-block CRC-32s.
  3. `(num_blocks + 1) * 8 + num_blocks * 4 + 4`: full `v1.0.0` with per-block CRC-32s and `metadata_crc32`.
- The baseline footer length is `base_len = (num_blocks + 1) * 8 + (num_blocks * 4 if num_blocks > 0 else 0) + 4`.
- If the footer is longer than `base_len`, the trailing bytes `footer_index_bytes[base_len..]` are zero or more TLV extension records (see below).
- The final 8 bytes of the file store `footer_offset: u64`, which must satisfy `HEADER_SIZE <= footer_offset <= file_len - 8`.

### Additive footer extension policy

`TPK1` evolves strictly through additive footer extensions: decoders determine the active footer layout from the exact byte length `(file_len - 8) - footer_offset`, and legacy `(num_blocks + 1) * 8`-byte footers remain readable indefinitely. Any breaking change to the header, model section, block encoding, or existing footer fields requires a new magic string (`TPK2`).

### Footer TLV extension records

An extended footer appends TLV records immediately after `metadata_crc32`:

```text
+-----------------------------------+
| tag: [u8; 4]                      |  e.g. ASCII "DOC1"
| payload_len: u32 (little-endian)  |  exact byte length of payload
| payload: [u8; payload_len]        |  extension-specific bytes
| ext_crc32: u32 (little-endian)    |  IEEE CRC-32 over tag || payload_len || payload
+-----------------------------------+
```

Validation rules:

- Records are walked strictly to the exact end of the footer slice. Truncated records or trailing bytes return a `CorruptFooter` error.
- `ext_crc32` is verified before parsing the payload.
- Unknown tags with a valid `ext_crc32` are skipped cleanly for forward compatibility.
- Duplicate known tags (including duplicate `DOC1`) return a `CorruptFooter` error.

### `DOC1` embedded document index

`DOC1` (`tag = "DOC1"`) stores document boundaries in token coordinates:

```text
num_docs: u64 (little-endian)
doc_lengths: [ULEB128 varint; num_docs]   # unsigned LEB128, up to 10 bytes each
```

Validation rules:

- If `total_tokens == 0`, `num_docs` must be `0`.
- `num_docs <= total_tokens` (prevents unbounded allocation on malicious footers).
- Each decoded document length must satisfy `1 <= doc_len <= total_tokens`.
- The running sum of document lengths is computed with overflow checking and must equal `total_tokens` exactly.
- Malformed or overflowing varints, truncated varint payloads, and trailing payload bytes are rejected.
- Readers store prefix sums `doc_starts` (length `num_docs + 1`) for O(1) `doc_range(i)` lookups.

## 3. Codec 1: `RansOrder0` (`codec = 1`)

### Model section (`FreqModel`)

Serializes active symbol frequencies in sparse ascending symbol order:

```text
num_active: u32
entries: [(sym: u32, freq: u32); num_active]
```

Validation rules:

- `scale = 1 << prob_bits`.
- `escape_sym = vocab_size` (valid `sym` values are `0..=vocab_size`).
- `num_active <= scale` and `num_active <= vocab_size + 1`.
- `sym` values must be strictly ascending, every `freq >= 1`.
- If `num_active == 0`: valid only when `total_tokens == 0`.
- If `num_active > 0`: `sum(freq) == scale` strictly.

### Block payload (4-way interleaved 32-bit rANS)

- If `num_tokens == 0`: payload is empty (0 bytes).
- Otherwise:

```text
num_escapes: u32
escapes:     [u16 or u32; num_escapes]   (forward decode order, width matches dtype)
states:      [u32; 4]                    (initial decoder states for lanes 0..3; each >= 65536)
rans_words:  [u16; M]                    (forward decode order, 16-bit renorm words)
```

Constants: `RANS_L = 1 << 16` (`65_536`), `mask = (1 << prob_bits) - 1`.

Token `i` (`0 <= i < num_tokens`) belongs to lane `i & 3`. For each token in forward decode order:

1. `slot = state & mask`.
2. Look up `sym` owning `slot` (`cdfs[sym] <= slot < cdfs[sym] + freqs[sym]`).
3. Update `state = freqs[sym] * (state >> prob_bits) + (slot - cdfs[sym])`.
4. If `state < RANS_L`, pop the next `u16` word `w` from `rans_words` and set `state = (state << 16) | w`.
5. If `sym == escape_sym`, pop the next raw token from `escapes`; otherwise emit `sym`.

After decoding `num_tokens` tokens, all four states must equal `RANS_L`, `rans_words` must be fully consumed, and `escapes` must be fully consumed.

## 4. Codec 2: `BigramLzRans` (`codec = 2`)

Requires `header.prob_bits == 13`.

### Event and distance alphabets

| Symbol range | Meaning |
| --- | --- |
| `0..64` | Bigram hit at rank `r = ev` for previous token `prev` (`pos > 0` required) |
| `64..80` | Intra-block Token-LZ match of length `ml = (ev - 64) + 2` (`2..=17` tokens) |
| `80..1104` | Direct literal at frequency rank `rk = ev - 80` (`0..1024`) |
| `1104..1160` | Rank-bucketed literal (`idx = ev - 1104`, `bl = 10 + (idx >> 2)`, `sub = idx & 3`, `eb = bl - 2` extra bits in `8..=21`, `rk = ((4 \| sub) << eb) \| read_bits(eb)`) |

- Event alphabet size: `EVENT_VOCAB_SIZE = 1160`, encoded with `FreqModel` at `V2_EV_PROB_BITS = 13` (`scale = 8192`).
- LZ distance bucket alphabet size: `DIST_VOCAB_SIZE = 25` (`code` in `0..=24`, followed by `code` extra bits in the bitstream, `dist = (1 << code) | read_bits(code)`), encoded with `FreqModel` at `V2_DIST_PROB_BITS = 10` (`scale = 1024`).

### Model section (`BigramLzModel`)

```text
num_ranks:          u32
rank_to_tok:        [u16 or u32; num_ranks]       (unique tokens < vocab_size, descending unigram rank)
num_rows:           u32                           (<= vocab_size, <= num_entries)
num_entries:        u32                           (<= 1_048_576, <= num_rows * 64)
rows:               [(prev_tok: u16/u32, row_len: u8); num_rows]  (strictly ascending prev_tok, row_len in 1..=64)
bg_model:           FreqModel (present iff num_entries > 0, vocab_size, prob_bits = 14)
bg_rans_len:        u32       (present iff num_entries > 0, <= 20 + num_entries * (token_width + 2))
bg_rans_bytes:      [u8; bg_rans_len] (Codec 1 rANS block encoding the flat bigram successor entries)
ev_model:           FreqModel (EVENT_VOCAB_SIZE = 1160, prob_bits = 13)
dist_model:         FreqModel (DIST_VOCAB_SIZE = 25, prob_bits = 10)
```

### Block payload (two-stage decode)

- If `num_tokens == 0`: payload is empty (0 bytes).
- Otherwise:

```text
num_events:      u32   (1 <= num_events <= num_tokens)
num_lz:          u32   (0 <= num_lz <= num_events)
ev_rans_len:     u32
dist_rans_len:   u32   (must be 0 if num_lz == 0)
ev_rans_bytes:   [u8; ev_rans_len]    (Codec 1 u16 rANS stream for events[0..num_events])
dist_rans_bytes: [u8; dist_rans_len]  (Codec 1 u16 rANS stream for dist_codes[0..num_lz])
extra_bits:      [u8; remaining]      (little-endian packed bitstream, LSB-first per byte, zero-padded)
```

Stage 1 decodes `events` and `dist_codes` using the Codec 1 4-way rANS decoder. Stage 2 walks `events` forward from `pos = 0`, reconstructing literals, bigram lookups, and LZ matches (supporting overlapping run-length matches where `dist < ml`). Decoding succeeds only if `pos == num_tokens`, `lz_idx == num_lz`, all bytes of `extra_bits` are consumed, and any remaining padding bits in the final byte are zero.

---

## Codec 3: `MultimodalRvqRans` (`codec = 3`)

Designed for seekable 2D Audio RVQ `[T, Q]` (Mimi/EnCodec/DAC) and 3D Video VQ `[T, H, W]` (Cosmos/Chameleon/Emu3) discrete token shards.

- Uses the standard `TPK1` header (`prob_bits = 13`, `scale = 8192`), full-stream SHA-256 over the flattened row-major little-endian token stream, per-block CRC-32, `metadata_crc32`, and optional `DOC1` TLV footer.
- `frame_stride = product(shape_dims[1..]) >= 1` and `block_tokens % frame_stride == 0`, so every block stores an exact integer number of frames (`frames_per_block = block_tokens / frame_stride`).

### `RvqModel` binary layout

| Field | Type | Description |
| --- | --- | --- |
| `ndims` | `u8` | `2` (`[T, Q]`) or `3` (`[T, H, W]`) |
| `shape_dims` | `[u64 LE; ndims]` | Tensor dimensions; product must equal `header.total_tokens` |
| `num_groups` | `u16 LE` | `Q` (`1..=32`) for 2D audio RVQ with `Q <= 32`, else `1` |
| `group_modes` | `[u8; num_groups]` | `0 = Literal`, `1 = TemporalRepeatRle` |
| `group_models` | `[FreqModel; num_groups]` | Quantized tables with `ev_vocab = vocab_size` (mode 0) or `vocab_size + NUM_RLE_SYMS` (mode 1) |

Validation rules:

- `ndims` must be `2` or `3`.
- All spatial/codebook dimensions (`shape_dims[1..]`) must be `> 0`.
- `frame_stride = product(shape_dims[1..])` (overflow-checked) and `shape_dims[0] * frame_stride == header.total_tokens`.
- `block_tokens > 0` and `block_tokens % frame_stride == 0`.
- `MAX_RVQ_GROUPS = 32`: `num_groups` must be in `1..=32` and `num_groups <= frame_stride`.
- For 3D video shapes (`ndims == 3`), `num_groups` must equal `1`.
- `MAX_RVQ_TOTAL_MODEL_SYMBOLS = 1 << 22` (`4_194_304`): `num_groups * (vocab_size + NUM_RLE_SYMS + 1) <= 4_194_304`, where `NUM_RLE_SYMS = 16` (caps dense `freqs + cdfs` tables to `<= 32 MiB`, safe on `wasm32`).
- Each `group_modes[g]` must be `0` (`Literal`) or `1` (`TemporalRepeatRle`).
- For `TemporalRepeatRle`, `ev_vocab = vocab_size + NUM_RLE_SYMS` must not overflow `u32` and must satisfy `ev_vocab <= MAX_VOCAB_SIZE` (`16_777_216`).
- If `header.total_tokens > 0`, every group's `FreqModel` must be non-empty.

### Block Layout (Codec 3)

For each group `g in 0..num_groups` in order, encoding all streams `s` with `s % num_groups == g` de-interleaved into contiguous temporal streams of length `F = count / frame_stride`:

| Field | Type | Description |
| --- | --- | --- |
| `num_events` | `u32 LE` | Number of events in group `g` (`<= F * num_streams_in_group`) |
| `rans_len` | `u32 LE` | Byte length of headerless 4-way rANS stream (`16 + 2 * words`) |
| `extra_len` | `u32 LE` | Byte length of LSB-first `extra_bits` stream |
| `rans_bytes` | `[u8; rans_len]` | Four initial `u32 LE` states (`>= 1 << 16`) + `u16 LE` renormalization words |
| `extra_bytes` | `[u8; extra_len]` | Extra bits for RLE run lengths and `ceil(log2(vocab_size))`-bit escaped literals |

Minimum bytes per group is `MIN_V3_GROUP_BYTES = 28` (`12`-byte group header + `16`-byte rANS initial states).

Decoders validate `num_events <= F * len(range(g, frame_stride, num_groups))` before allocating event buffers, and verify `rans_len` and `extra_len` fit within the block payload.

`TemporalRepeatRle` encodes consecutive repeats of the previous frame's token at the same spatial/codebook position using `NUM_RLE_SYMS = 16` log-bucketed run-length symbols (`vocab_size..vocab_size + 16`), with maximum single-symbol run length `MAX_RLE_RUN = 8194`:

| Code | Base run | Extra bits | Run range |
| ---: | ---: | ---: | --- |
| `0` | `1` | `0` | `1` |
| `1` | `2` | `0` | `2` |
| `2` | `3` | `0` | `3` |
| `3` | `4` | `0` | `4` |
| `4` | `5` | `1` | `5..=6` |
| `5` | `7` | `2` | `7..=10` |
| `6` | `11` | `3` | `11..=18` |
| `7` | `19` | `4` | `19..=34` |
| `8` | `35` | `5` | `35..=66` |
| `9` | `67` | `6` | `67..=130` |
| `10` | `131` | `7` | `131..=258` |
| `11` | `259` | `8` | `259..=514` |
| `12` | `515` | `9` | `515..=1026` |
| `13` | `1027` | `10` | `1027..=2050` |
| `14` | `2051` | `11` | `2051..=4098` |
| `15` | `4099` | `12` | `4099..=8194` |

Runs strictly longer than `MAX_RLE_RUN = 8194` are split into multiple consecutive RLE symbols (for example, a run of `8205` emits `8194` followed by `11`).

Escaped literals (`ev == escape_sym`, where `escape_sym = ev_vocab`) read exact `vocab_bits = ceil(log2(vocab_size))` raw bits from `extra_bytes` (LSB-first) instead of full 32-bit integers. The decoded token must satisfy `tok < vocab_size`. After decoding all streams in a group, all four rANS states must equal `RANS_L = 1 << 16`, `rans_bytes` and `extra_bytes` must be fully consumed, and any trailing padding bits in the final byte of `extra_bytes` must be zero.
