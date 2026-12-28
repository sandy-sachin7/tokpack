use std::io::{self, Read, Write};

#[cfg(feature = "native")]
use rayon::prelude::*;

use crate::rans::{
    decode_block_u16, decode_block_u32, encode_block_u16, encode_block_u32, DecodeTable,
};
use crate::{Dtype, FreqModel, TokpackError, MAX_PROB_BITS, MAX_VOCAB_SIZE};

/// Maximum number of bigram successor entries per `prev` token row.
pub const MAX_BIGRAM_K: usize = 64;

/// Maximum total bigram entries permitted in a shard model to bound allocations.
pub const MAX_BIGRAM_ENTRIES: usize = 1 << 20;

/// Starting event symbol for LZ match lengths (`MIN_LZ_LEN..=MAX_LZ_LEN` -> `64..=79`).
pub const BASE_LZ: u16 = 64;

/// Minimum supported intra-block LZ match length.
pub const MIN_LZ_LEN: usize = 2;

/// Maximum supported intra-block LZ match length.
pub const MAX_LZ_LEN: usize = 17;

/// Starting event symbol for direct frequency-ranked literals (`0..K_DIRECT` -> `80..=1103`).
pub const BASE_LIT: u16 = 80;

/// Number of direct literal rank symbols before log-bucketed encoding.
pub const K_DIRECT: usize = 1024;

/// Starting event symbol for rank-bucketed literals (`1104..=1159`, `bl = 10..=23`, 4 sub-buckets each).
pub const BASE_BKT: u16 = 1104;

/// Total size of the Layer 1.5 primary event alphabet (`0..1160`).
pub const EVENT_VOCAB_SIZE: u32 = 1160;

/// Total size of the Layer 1.5 LZ distance bucket alphabet (`0..25`).
pub const DIST_VOCAB_SIZE: u32 = 25;

/// Quantization precision for the Layer 1.5 primary event model (`64 KB` L2-hot `DecodeTable`).
pub const V2_EV_PROB_BITS: u8 = 13;

/// Quantization precision for the Layer 1.5 LZ distance model (`8 KB` L1-hot `DecodeTable`).
pub const V2_DIST_PROB_BITS: u8 = 10;

/// Minimum token count required to build the compact bigram table tier.
#[cfg(feature = "native")]
const COMPACT_TIER_MIN_TOKENS: usize = 200_000;

/// Minimum token count required to build the full bigram table tier.
#[cfg(feature = "native")]
const FULL_TIER_MIN_TOKENS: usize = 2_000_000;

/// Maximum number of token transitions scattered per wave to bound memory on huge shards.
#[cfg(feature = "native")]
const WAVE_PAIRS: usize = 4_000_000;

/// 64-bit little-endian shift-register bit writer for auxiliary extra bits.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    /// Creates an empty little-endian bit writer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends the low `nbits` (`0..=24`) of `val` into the little-endian bitstream.
    #[inline(always)]
    pub fn write_bits(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        debug_assert!(nbits <= 24, "write_bits supports 0..=24 bits, got {nbits}");
        let n = u32::from(nbits);
        let masked = u64::from(val) & ((1u64 << n) - 1);
        self.acc |= masked << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    /// Flushes remaining buffered bits (zero-padded to byte boundary) and returns the encoded bytes.
    pub fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.buf
    }
}

/// 64-bit little-endian shift-register bit reader for auxiliary extra bits.
#[derive(Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    /// Wraps an immutable byte slice as a little-endian bit reader.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    /// Reads `nbits` (`0..=24`) from the little-endian bitstream.
    #[inline(always)]
    pub fn read_bits(&mut self, nbits: u8) -> Result<u32, TokpackError> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 24 {
            return Err(TokpackError::CorruptBlock(0));
        }
        let n = u32::from(nbits);
        if self.bits < n {
            if self.pos + 8 <= self.data.len() {
                let word =
                    u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
                self.acc |= word << self.bits;
                self.pos += ((63 - self.bits) >> 3) as usize;
                self.bits |= 56;
            } else {
                while self.pos < self.data.len() && self.bits <= 56 {
                    self.acc |= u64::from(self.data[self.pos]) << self.bits;
                    self.bits += 8;
                    self.pos += 1;
                }
                if self.bits < n {
                    return Err(TokpackError::CorruptBlock(0));
                }
            }
        }
        let val = (self.acc as u32) & ((1u32 << n) - 1);
        self.acc >>= n;
        self.bits -= n;
        Ok(val)
    }

    /// Verifies that no unread whole bytes or non-zero padding bits remain at end of stream.
    pub fn finish(&self) -> Result<(), TokpackError> {
        if self.pos != self.data.len() || self.bits >= 8 || self.acc != 0 {
            return Err(TokpackError::CorruptBlock(0));
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

#[cfg(feature = "native")]
trait BigramToken: Copy + Sync + private::Sealed {
    const MAX_VOCAB: u32;
    fn to_u32(self) -> u32;
}

#[cfg(feature = "native")]
impl BigramToken for u16 {
    const MAX_VOCAB: u32 = 65_536;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
}

#[cfg(feature = "native")]
impl BigramToken for u32 {
    const MAX_VOCAB: u32 = MAX_VOCAB_SIZE;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }
}

/// Tiered top-K order-1 bigram successor table indexed by `prev_tok` (`0..vocab_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigramTable {
    pub entries: Vec<u32>,
    pub row_start: Vec<u32>,
    pub row_len: Vec<u8>,
}

#[cfg(feature = "native")]
struct ChunkRle {
    offsets: Vec<usize>,
    entries: Vec<(u32, u64)>,
}

impl BigramTable {
    /// Builds a tiered top-K bigram table from `u16` tokens and frequency-sorted `rank_to_tok`.
    #[cfg(feature = "native")]
    pub fn build_u16(
        tokens: &[u16],
        rank_to_tok: &[u32],
        vocab_size: u32,
    ) -> Result<Self, TokpackError> {
        build_bigram_table(tokens, rank_to_tok, vocab_size)
    }

    /// Builds a tiered top-K bigram table from `u32` tokens and frequency-sorted `rank_to_tok`.
    #[cfg(feature = "native")]
    pub fn build_u32(
        tokens: &[u32],
        rank_to_tok: &[u32],
        vocab_size: u32,
    ) -> Result<Self, TokpackError> {
        build_bigram_table(tokens, rank_to_tok, vocab_size)
    }

    /// Returns the bigram rank `0..row_len[prev]` if `next` is in `prev`'s successor row.
    #[inline]
    pub fn lookup_rank(&self, prev: u32, next: u32) -> Option<u16> {
        let prev_idx = prev as usize;
        let len = *self.row_len.get(prev_idx)? as usize;
        if len == 0 {
            return None;
        }
        let start = *self.row_start.get(prev_idx)? as usize;
        let row = self.entries.get(start..start + len)?;
        for (rank, &tok) in row.iter().enumerate() {
            if tok == next {
                return Some(rank as u16);
            }
        }
        None
    }

    /// Returns the successor token at `(prev, rank)` if `rank < row_len[prev]`.
    #[inline]
    pub fn get(&self, prev: u32, rank: usize) -> Option<u32> {
        let prev_idx = prev as usize;
        let len = *self.row_len.get(prev_idx)? as usize;
        if rank >= len {
            return None;
        }
        let start = *self.row_start.get(prev_idx)? as usize;
        self.entries.get(start + rank).copied()
    }
}

fn validate_vocab_for_dtype(dtype: Dtype, vocab_size: u32) -> Result<(), TokpackError> {
    if vocab_size > MAX_VOCAB_SIZE {
        return Err(TokpackError::InvalidModel(format!(
            "vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}"
        )));
    }
    if matches!(dtype, Dtype::U16) && vocab_size > 65_536 {
        return Err(TokpackError::InvalidModel(format!(
            "vocab_size {vocab_size} exceeds U16 maximum 65536"
        )));
    }
    Ok(())
}

fn validate_rank_to_tok(rank_to_tok: &[u32], vocab_size: u32) -> Result<(), TokpackError> {
    if rank_to_tok.len() > vocab_size as usize {
        return Err(TokpackError::InvalidModel(format!(
            "rank_to_tok length {} exceeds vocab_size {vocab_size}",
            rank_to_tok.len()
        )));
    }
    if rank_to_tok.is_empty() {
        return Ok(());
    }
    let mut seen: Vec<u64> =
        try_vec_zeroed((vocab_size as usize).div_ceil(64), "rank_to_tok seen")?;
    for &tok in rank_to_tok {
        if tok >= vocab_size {
            return Err(TokpackError::InvalidModel(format!(
                "rank_to_tok token {tok} out of bounds for vocab_size {vocab_size}"
            )));
        }
        let word = (tok >> 6) as usize;
        let bit = 1u64 << (tok & 63);
        if (seen[word] & bit) != 0 {
            return Err(TokpackError::InvalidModel(format!(
                "duplicate token {tok} in rank_to_tok"
            )));
        }
        seen[word] |= bit;
    }
    Ok(())
}

#[cfg(feature = "native")]
fn build_bigram_table<T: BigramToken>(
    tokens: &[T],
    rank_to_tok: &[u32],
    vocab_size: u32,
) -> Result<BigramTable, TokpackError> {
    if vocab_size > T::MAX_VOCAB {
        return Err(TokpackError::InvalidModel(format!(
            "vocab_size {vocab_size} exceeds maximum {}",
            T::MAX_VOCAB
        )));
    }
    validate_rank_to_tok(rank_to_tok, vocab_size)?;

    let empty_table = || BigramTable {
        entries: Vec::new(),
        row_start: vec![0u32; vocab_size as usize],
        row_len: vec![0u8; vocab_size as usize],
    };

    if tokens.len() < COMPACT_TIER_MIN_TOKENS || vocab_size == 0 || rank_to_tok.is_empty() {
        for &tok in tokens {
            let v = tok.to_u32();
            if v >= vocab_size {
                return Err(TokpackError::InvalidModel(format!(
                    "token {v} out of bounds for vocab_size {vocab_size}"
                )));
            }
        }
        return Ok(empty_table());
    }

    const COMPACT_TIERS: [(usize, u8); 2] = [(256, 32), (1024, 16)];
    const FULL_TIERS: [(usize, u8); 3] = [(1024, 64), (3072, 32), (8192, 16)];
    let tiers: &[(usize, u8)] = if tokens.len() < FULL_TIER_MIN_TOKENS {
        &COMPACT_TIERS
    } else {
        &FULL_TIERS
    };

    let mut tok_to_slot = vec![u16::MAX; vocab_size as usize];
    let mut slot_k: Vec<u8> = Vec::new();
    let mut rank_offset = 0usize;
    for &(tier_count, k) in tiers {
        let end = (rank_offset + tier_count).min(rank_to_tok.len());
        for &tok in &rank_to_tok[rank_offset..end] {
            let slot = slot_k.len() as u16;
            tok_to_slot[tok as usize] = slot;
            slot_k.push(k);
        }
        rank_offset = end;
        if rank_offset >= rank_to_tok.len() {
            break;
        }
    }

    let num_selected = slot_k.len();
    if num_selected == 0 {
        return Ok(empty_table());
    }

    // Validate token 0 explicitly; parallel chunks validate `tokens[i + 1]` (and `tokens[i]`).
    if let Some(&first) = tokens.first() {
        let v = first.to_u32();
        if v >= vocab_size {
            return Err(TokpackError::InvalidModel(format!(
                "token {v} out of bounds for vocab_size {vocab_size}"
            )));
        }
    }

    let pair_count = tokens.len() - 1;
    let mut slot_acc: Vec<Vec<(u32, u64)>> = vec![Vec::new(); num_selected];
    let mut wave_start = 0usize;

    while wave_start < pair_count {
        let wave_end = (wave_start + WAVE_PAIRS).min(pair_count);
        let wave_pairs = wave_end - wave_start;
        let num_chunks = rayon::current_num_threads().clamp(1, 16).min(wave_pairs);
        let chunk_len = wave_pairs.div_ceil(num_chunks);

        let chunks: Vec<ChunkRle> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| -> Result<ChunkRle, TokpackError> {
                let start = wave_start + chunk_idx * chunk_len;
                let end = (start + chunk_len).min(wave_end);
                if start >= end {
                    return Ok(ChunkRle {
                        offsets: vec![0usize; num_selected + 1],
                        entries: Vec::new(),
                    });
                }

                let mut counts = vec![0usize; num_selected];
                for i in start..end {
                    let prev = tokens[i].to_u32();
                    let next = tokens[i + 1].to_u32();
                    if prev >= vocab_size || next >= vocab_size {
                        return Err(TokpackError::InvalidModel(format!(
                            "token out of bounds for vocab_size {vocab_size}"
                        )));
                    }
                    let slot = tok_to_slot[prev as usize];
                    if slot != u16::MAX {
                        counts[slot as usize] += 1;
                    }
                }

                let mut offsets = Vec::with_capacity(num_selected + 1);
                offsets.push(0);
                let mut total = 0usize;
                for &c in &counts {
                    total += c;
                    offsets.push(total);
                }

                let mut buf = vec![0u32; total];
                let mut cursors = offsets[..num_selected].to_vec();
                for i in start..end {
                    let prev = tokens[i].to_u32();
                    let slot = tok_to_slot[prev as usize];
                    if slot != u16::MAX {
                        let s = slot as usize;
                        let idx = cursors[s];
                        buf[idx] = tokens[i + 1].to_u32();
                        cursors[s] = idx + 1;
                    }
                }

                let mut rle_offsets = Vec::with_capacity(num_selected + 1);
                rle_offsets.push(0);
                let mut entries: Vec<(u32, u64)> = Vec::new();
                for slot in 0..num_selected {
                    let s = offsets[slot];
                    let e = offsets[slot + 1];
                    if s < e {
                        let slice = &mut buf[s..e];
                        slice.sort_unstable();
                        let mut i = 0usize;
                        while i < slice.len() {
                            let tok = slice[i];
                            let mut j = i + 1;
                            while j < slice.len() && slice[j] == tok {
                                j += 1;
                            }
                            entries.push((tok, (j - i) as u64));
                            i = j;
                        }
                    }
                    rle_offsets.push(entries.len());
                }

                Ok(ChunkRle {
                    offsets: rle_offsets,
                    entries,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        slot_acc.par_iter_mut().enumerate().for_each(|(slot, acc)| {
            let extra: usize = chunks
                .iter()
                .map(|ch| ch.offsets[slot + 1] - ch.offsets[slot])
                .sum();
            if extra == 0 {
                return;
            }
            acc.reserve(extra);
            for ch in &chunks {
                let s = ch.offsets[slot];
                let e = ch.offsets[slot + 1];
                if s < e {
                    acc.extend_from_slice(&ch.entries[s..e]);
                }
            }
            coalesce_sorted_counts(acc);
        });

        wave_start = wave_end;
    }

    let slot_rows: Vec<Vec<u32>> = slot_acc
        .into_par_iter()
        .enumerate()
        .map(|(slot, mut counts)| {
            let k = slot_k[slot] as usize;
            if k == 0 || counts.is_empty() {
                return Vec::new();
            }
            let cmp = |a: &(u32, u64), b: &(u32, u64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
            if counts.len() > k {
                counts.select_nth_unstable_by(k, cmp);
                counts.truncate(k);
            }
            counts.sort_unstable_by(cmp);
            counts.into_iter().map(|(tok, _)| tok).collect()
        })
        .collect();

    let total_entries: usize = slot_rows.iter().map(Vec::len).sum();
    if total_entries > MAX_BIGRAM_ENTRIES {
        return Err(TokpackError::InvalidModel(format!(
            "total bigram entries {total_entries} exceeds maximum {MAX_BIGRAM_ENTRIES}"
        )));
    }

    let mut entries = Vec::with_capacity(total_entries);
    let mut row_start = vec![0u32; vocab_size as usize];
    let mut row_len = vec![0u8; vocab_size as usize];
    for prev_tok in 0..vocab_size as usize {
        let slot = tok_to_slot[prev_tok];
        if slot != u16::MAX {
            let row = &slot_rows[slot as usize];
            if !row.is_empty() {
                row_start[prev_tok] = entries.len() as u32;
                row_len[prev_tok] = row.len() as u8;
                entries.extend_from_slice(row);
            }
        }
    }

    Ok(BigramTable {
        entries,
        row_start,
        row_len,
    })
}

/// Pre-validated immutable packed `u16` lookup tables for hot Stage 2 `CodecId::BigramLzRans` decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastV2U16Tables {
    vocab_size: u32,
    rank_to_tok_u16: Box<[u16]>,
    entries_u16: Box<[u16]>,
    packed_rows: Box<[u32]>,
}

impl FastV2U16Tables {
    /// Returns the validated vocabulary size (`<= 65_536`).
    #[inline(always)]
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Returns the pre-validated rank-to-token table (every entry `< vocab_size`).
    #[inline(always)]
    pub fn rank_to_tok_u16(&self) -> &[u16] {
        &self.rank_to_tok_u16
    }

    /// Returns the pre-validated flattened bigram successor entries (every entry `< vocab_size`).
    #[inline(always)]
    pub fn entries_u16(&self) -> &[u16] {
        &self.entries_u16
    }

    /// Returns packed row descriptors `(start << 7) | len` indexed by `prev` (`0..vocab_size`).
    #[inline(always)]
    pub fn packed_rows(&self) -> &[u32] {
        &self.packed_rows
    }
}

/// Shard-level model metadata and pre-validated decode tables for `CodecId::BigramLzRans`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigramLzModel {
    pub dtype: Dtype,
    pub vocab_size: u32,
    pub rank_to_tok: Vec<u32>,
    pub bigram: BigramTable,
    pub ev_model: FreqModel,
    pub dist_model: FreqModel,
    pub ev_table: Option<DecodeTable>,
    pub dist_table: Option<DecodeTable>,
}

impl BigramLzModel {
    /// Validates and packs `u16` Stage 2 lookup tables for immutable, bounds-checked-once fast decoding.
    pub fn build_fast_u16_tables(&self) -> Result<FastV2U16Tables, TokpackError> {
        if self.dtype != Dtype::U16 {
            return Err(TokpackError::InvalidModel(format!(
                "build_fast_u16_tables requires Dtype::U16, got {:?}",
                self.dtype
            )));
        }
        validate_model_parts(
            self.dtype,
            self.vocab_size,
            &self.rank_to_tok,
            &self.bigram,
            &self.ev_model,
            &self.dist_model,
        )?;
        if self.bigram.entries.len() > MAX_BIGRAM_ENTRIES {
            return Err(TokpackError::InvalidModel(format!(
                "bigram entries length {} exceeds maximum {MAX_BIGRAM_ENTRIES}",
                self.bigram.entries.len()
            )));
        }

        let mut entries_u16 = Vec::with_capacity(self.bigram.entries.len());
        for &tok in &self.bigram.entries {
            if tok >= self.vocab_size {
                return Err(TokpackError::InvalidModel(format!(
                    "bigram entry {tok} out of bounds for vocab_size {}",
                    self.vocab_size
                )));
            }
            entries_u16.push(tok as u16);
        }

        let rank_to_tok_u16: Vec<u16> = self.rank_to_tok.iter().map(|&t| t as u16).collect();

        let mut packed_rows = Vec::with_capacity(self.vocab_size as usize);
        for prev_tok in 0..self.vocab_size as usize {
            let len = self.bigram.row_len[prev_tok] as usize;
            if len == 0 {
                packed_rows.push(0);
            } else {
                let start = self.bigram.row_start[prev_tok] as usize;
                let end = start.checked_add(len).ok_or_else(|| {
                    TokpackError::InvalidModel("bigram row end overflow".to_string())
                })?;
                if start >= MAX_BIGRAM_ENTRIES || end > entries_u16.len() {
                    return Err(TokpackError::InvalidModel(format!(
                        "bigram row {start}..{end} out of bounds for entries len {}",
                        entries_u16.len()
                    )));
                }
                packed_rows.push(((start as u32) << 7) | (len as u32));
            }
        }

        Ok(FastV2U16Tables {
            vocab_size: self.vocab_size,
            rank_to_tok_u16: rank_to_tok_u16.into_boxed_slice(),
            entries_u16: entries_u16.into_boxed_slice(),
            packed_rows: packed_rows.into_boxed_slice(),
        })
    }
    /// Validates shard models and builds optional pre-validated rANS decode tables.
    pub fn new(
        dtype: Dtype,
        vocab_size: u32,
        rank_to_tok: Vec<u32>,
        bigram: BigramTable,
        ev_model: FreqModel,
        dist_model: FreqModel,
    ) -> Result<Self, TokpackError> {
        validate_model_parts(
            dtype,
            vocab_size,
            &rank_to_tok,
            &bigram,
            &ev_model,
            &dist_model,
        )?;
        let ev_table = build_optional_decode_table(&ev_model)?;
        let dist_table = build_optional_decode_table(&dist_model)?;
        Ok(Self {
            dtype,
            vocab_size,
            rank_to_tok,
            bigram,
            ev_model,
            dist_model,
            ev_table,
            dist_table,
        })
    }

    /// Serializes `BigramLzModel` with an Order-0 rANS-compressed bigram table.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), TokpackError> {
        validate_model_parts(
            self.dtype,
            self.vocab_size,
            &self.rank_to_tok,
            &self.bigram,
            &self.ev_model,
            &self.dist_model,
        )?;

        let num_ranks = u32::try_from(self.rank_to_tok.len()).map_err(|_| {
            TokpackError::InvalidModel("rank_to_tok length exceeds u32::MAX".into())
        })?;
        w.write_all(&num_ranks.to_le_bytes())?;
        write_tokens_le(w, self.dtype, &self.rank_to_tok)?;

        let mut active_rows: Vec<(u32, u8)> = Vec::new();
        let mut packed_entries: Vec<u32> = Vec::new();
        for prev_tok in 0..self.vocab_size {
            let len = self.bigram.row_len[prev_tok as usize];
            if len > 0 {
                let start = self.bigram.row_start[prev_tok as usize] as usize;
                let end = start + len as usize;
                active_rows.push((prev_tok, len));
                packed_entries.extend_from_slice(&self.bigram.entries[start..end]);
            }
        }

        let num_rows = u32::try_from(active_rows.len())
            .map_err(|_| TokpackError::InvalidModel("num_rows exceeds u32::MAX".into()))?;
        let num_entries = u32::try_from(packed_entries.len())
            .map_err(|_| TokpackError::InvalidModel("num_entries exceeds u32::MAX".into()))?;
        w.write_all(&num_rows.to_le_bytes())?;
        w.write_all(&num_entries.to_le_bytes())?;

        if !active_rows.is_empty() {
            write_active_rows(w, self.dtype, &active_rows)?;
        }

        if !packed_entries.is_empty() {
            let (bg_model, bg_rans) = match self.dtype {
                Dtype::U16 => {
                    let entries_u16: Vec<u16> =
                        packed_entries.iter().map(|&tok| tok as u16).collect();
                    let bg_model =
                        FreqModel::from_tokens_u16(&entries_u16, self.vocab_size, MAX_PROB_BITS)?;
                    let bg_rans = encode_block_u16(&entries_u16, &bg_model)?;
                    (bg_model, bg_rans)
                }
                Dtype::U32 => {
                    let bg_model = FreqModel::from_tokens_u32(
                        &packed_entries,
                        self.vocab_size,
                        MAX_PROB_BITS,
                    )?;
                    let bg_rans = encode_block_u32(&packed_entries, &bg_model)?;
                    (bg_model, bg_rans)
                }
            };
            bg_model.write_to(w)?;
            let bg_rans_len = u32::try_from(bg_rans.len()).map_err(|_| {
                TokpackError::InvalidModel("compressed bigram payload exceeds u32::MAX".into())
            })?;
            w.write_all(&bg_rans_len.to_le_bytes())?;
            w.write_all(&bg_rans)?;
        }

        self.ev_model.write_to(w)?;
        self.dist_model.write_to(w)?;
        Ok(())
    }

    /// Reads, validates, and constructs a `BigramLzModel` from `r`.
    pub fn read_from(
        r: &mut impl Read,
        dtype: Dtype,
        vocab_size: u32,
    ) -> Result<Self, TokpackError> {
        validate_vocab_for_dtype(dtype, vocab_size)?;

        let num_ranks = read_u32_le(r)?;
        if num_ranks > vocab_size {
            return Err(TokpackError::InvalidModel(format!(
                "num_ranks {num_ranks} exceeds vocab_size {vocab_size}"
            )));
        }
        let rank_to_tok = read_unique_rank_tokens(r, dtype, vocab_size, num_ranks as usize)?;

        let num_rows = read_u32_le(r)?;
        let num_entries = read_u32_le(r)?;
        if num_rows > vocab_size {
            return Err(TokpackError::InvalidModel(format!(
                "num_rows {num_rows} exceeds vocab_size {vocab_size}"
            )));
        }
        if num_entries as usize > MAX_BIGRAM_ENTRIES {
            return Err(TokpackError::InvalidModel(format!(
                "num_entries {num_entries} exceeds maximum {MAX_BIGRAM_ENTRIES}"
            )));
        }
        if (num_rows == 0) != (num_entries == 0) {
            return Err(TokpackError::InvalidModel(format!(
                "inconsistent bigram header: num_rows={num_rows}, num_entries={num_entries}"
            )));
        }
        if num_rows > num_entries {
            return Err(TokpackError::InvalidModel(format!(
                "inconsistent bigram header: num_rows {num_rows} exceeds num_entries {num_entries}"
            )));
        }
        if u64::from(num_entries) > u64::from(num_rows) * (MAX_BIGRAM_K as u64) {
            return Err(TokpackError::InvalidModel(format!(
                "inconsistent bigram header: num_entries {num_entries} exceeds num_rows {num_rows} * MAX_BIGRAM_K ({MAX_BIGRAM_K})"
            )));
        }

        let mut row_start = try_vec_zeroed(vocab_size as usize, "row_start")?;
        let mut row_len = try_vec_zeroed(vocab_size as usize, "row_len")?;
        if num_rows > 0 {
            read_active_rows(
                r,
                dtype,
                vocab_size,
                num_rows as usize,
                num_entries as usize,
                &mut row_start,
                &mut row_len,
            )?;
        }

        let entries = if num_entries > 0 {
            let bg_model = FreqModel::read_from(r, vocab_size, MAX_PROB_BITS)?;
            if bg_model.cdfs.last().copied() != Some(bg_model.scale()) {
                return Err(TokpackError::InvalidModel(
                    "non-empty bigram table cannot use empty frequency model".to_string(),
                ));
            }
            let bg_rans_len = read_u32_le(r)? as usize;
            let max_bg_rans_len = 20 + (num_entries as usize) * (token_byte_width(dtype) + 2);
            if bg_rans_len < 20 {
                return Err(TokpackError::InvalidModel(format!(
                    "compressed bigram payload length {bg_rans_len} below minimum 20"
                )));
            }
            if bg_rans_len > max_bg_rans_len {
                return Err(TokpackError::InvalidModel(format!(
                    "compressed bigram payload length {bg_rans_len} exceeds maximum {max_bg_rans_len}"
                )));
            }
            let bg_rans = read_exact_bounded(r, bg_rans_len)?;
            let map_decode_err = |err: TokpackError| match err {
                TokpackError::CorruptBlock(_) => {
                    TokpackError::InvalidModel("corrupt compressed bigram table".to_string())
                }
                other => other,
            };
            let decoded = match dtype {
                Dtype::U16 => {
                    let mut out_u16 = try_vec_zeroed(num_entries as usize, "bigram entries")?;
                    decode_block_u16(&bg_rans, num_entries as usize, &bg_model, &mut out_u16)
                        .map_err(map_decode_err)?;
                    out_u16.into_iter().map(u32::from).collect::<Vec<u32>>()
                }
                Dtype::U32 => {
                    let mut out_u32 = try_vec_zeroed(num_entries as usize, "bigram entries")?;
                    decode_block_u32(&bg_rans, num_entries as usize, &bg_model, &mut out_u32)
                        .map_err(map_decode_err)?;
                    out_u32
                }
            };
            if let Some(&bad) = decoded.iter().find(|&&tok| tok >= vocab_size) {
                return Err(TokpackError::InvalidModel(format!(
                    "decoded bigram entry {bad} out of bounds for vocab_size {vocab_size}"
                )));
            }
            decoded
        } else {
            Vec::new()
        };

        let ev_model = FreqModel::read_from(r, EVENT_VOCAB_SIZE, V2_EV_PROB_BITS)?;
        let dist_model = FreqModel::read_from(r, DIST_VOCAB_SIZE, V2_DIST_PROB_BITS)?;
        let ev_table = build_optional_decode_table(&ev_model)?;
        let dist_table = build_optional_decode_table(&dist_model)?;

        Ok(Self {
            dtype,
            vocab_size,
            rank_to_tok,
            bigram: BigramTable {
                entries,
                row_start,
                row_len,
            },
            ev_model,
            dist_model,
            ev_table,
            dist_table,
        })
    }
}

#[cfg(feature = "native")]
fn coalesce_sorted_counts(acc: &mut Vec<(u32, u64)>) {
    if acc.len() <= 1 {
        return;
    }
    acc.sort_unstable_by_key(|&(tok, _)| tok);
    let mut write = 0usize;
    for read in 1..acc.len() {
        if acc[read].0 == acc[write].0 {
            acc[write].1 += acc[read].1;
        } else {
            write += 1;
            acc[write] = acc[read];
        }
    }
    acc.truncate(write + 1);
}

fn validate_sub_freq_model(
    model: &FreqModel,
    expected_vocab: u32,
    expected_prob_bits: u8,
    label: &str,
) -> Result<(), TokpackError> {
    if model.vocab_size != expected_vocab {
        return Err(TokpackError::InvalidModel(format!(
            "{label} vocab_size {} does not match expected {expected_vocab}",
            model.vocab_size
        )));
    }
    if model.prob_bits != expected_prob_bits {
        return Err(TokpackError::InvalidModel(format!(
            "{label} prob_bits {} does not match expected {expected_prob_bits}",
            model.prob_bits
        )));
    }
    let scale = model.scale();
    let expected_freqs_len = expected_vocab as usize + 1;
    if model.freqs.len() != expected_freqs_len
        || model.cdfs.len() != expected_freqs_len + 1
        || model.cum2sym.len() != scale as usize
    {
        return Err(TokpackError::InvalidModel(format!(
            "{label} table dimensions do not match vocab_size={expected_vocab}, prob_bits={expected_prob_bits}"
        )));
    }
    let total = model.cdfs.last().copied().unwrap_or(u32::MAX);
    if total != 0 && total != scale {
        return Err(TokpackError::InvalidModel(format!(
            "{label} frequency sum {total} must be 0 or {scale}"
        )));
    }
    Ok(())
}

fn build_optional_decode_table(model: &FreqModel) -> Result<Option<DecodeTable>, TokpackError> {
    if model.cdfs.last().copied() == Some(model.scale()) {
        Ok(Some(DecodeTable::from_model(model)?))
    } else {
        Ok(None)
    }
}

fn validate_model_parts(
    dtype: Dtype,
    vocab_size: u32,
    rank_to_tok: &[u32],
    bigram: &BigramTable,
    ev_model: &FreqModel,
    dist_model: &FreqModel,
) -> Result<(), TokpackError> {
    validate_vocab_for_dtype(dtype, vocab_size)?;
    validate_rank_to_tok(rank_to_tok, vocab_size)?;

    if bigram.row_start.len() != vocab_size as usize || bigram.row_len.len() != vocab_size as usize
    {
        return Err(TokpackError::InvalidModel(format!(
            "bigram row metadata lengths ({}, {}) do not match vocab_size {vocab_size}",
            bigram.row_start.len(),
            bigram.row_len.len()
        )));
    }

    let mut total_entries = 0usize;
    for prev_tok in 0..vocab_size as usize {
        let len = bigram.row_len[prev_tok] as usize;
        if len > MAX_BIGRAM_K {
            return Err(TokpackError::InvalidModel(format!(
                "bigram row_len {len} for token {prev_tok} exceeds MAX_BIGRAM_K ({MAX_BIGRAM_K})"
            )));
        }
        if len > 0 {
            let start = bigram.row_start[prev_tok] as usize;
            let end = start
                .checked_add(len)
                .ok_or_else(|| TokpackError::InvalidModel("bigram row end overflow".to_string()))?;
            let row = bigram.entries.get(start..end).ok_or_else(|| {
                TokpackError::InvalidModel(format!(
                    "bigram row {start}..{end} out of bounds for entries len {}",
                    bigram.entries.len()
                ))
            })?;
            if let Some(&bad) = row.iter().find(|&&tok| tok >= vocab_size) {
                return Err(TokpackError::InvalidModel(format!(
                    "bigram entry {bad} out of bounds for vocab_size {vocab_size}"
                )));
            }
            total_entries += len;
        }
    }
    if total_entries > MAX_BIGRAM_ENTRIES {
        return Err(TokpackError::InvalidModel(format!(
            "total bigram entries {total_entries} exceeds maximum {MAX_BIGRAM_ENTRIES}"
        )));
    }

    validate_sub_freq_model(ev_model, EVENT_VOCAB_SIZE, V2_EV_PROB_BITS, "ev_model")?;
    validate_sub_freq_model(dist_model, DIST_VOCAB_SIZE, V2_DIST_PROB_BITS, "dist_model")?;
    Ok(())
}

fn try_vec_zeroed<T: Copy + Default>(len: usize, label: &str) -> Result<Vec<T>, TokpackError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        TokpackError::InvalidModel(format!("{label} allocation of {len} elements failed"))
    })?;
    v.resize(len, T::default());
    Ok(v)
}

fn read_u32_le(r: &mut impl Read) -> Result<u32, TokpackError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_exact_bounded(r: &mut impl Read, len: usize) -> Result<Vec<u8>, TokpackError> {
    let mut buf = Vec::with_capacity(len.min(65_536));
    let n = r.take(len as u64).read_to_end(&mut buf)?;
    if n < len {
        return Err(TokpackError::Io(io::Error::from(
            io::ErrorKind::UnexpectedEof,
        )));
    }
    Ok(buf)
}

fn token_byte_width(dtype: Dtype) -> usize {
    match dtype {
        Dtype::U16 => 2,
        Dtype::U32 => 4,
    }
}

fn decode_tok_le(dtype: Dtype, bytes: &[u8]) -> u32 {
    match dtype {
        Dtype::U16 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        Dtype::U32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
    }
}

fn write_tokens_le(w: &mut impl Write, dtype: Dtype, tokens: &[u32]) -> Result<(), TokpackError> {
    let mut buf = Vec::with_capacity(tokens.len() * token_byte_width(dtype));
    match dtype {
        Dtype::U16 => {
            for &tok in tokens {
                buf.extend_from_slice(&(tok as u16).to_le_bytes());
            }
        }
        Dtype::U32 => {
            for &tok in tokens {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
        }
    }
    w.write_all(&buf)?;
    Ok(())
}

fn write_active_rows(
    w: &mut impl Write,
    dtype: Dtype,
    rows: &[(u32, u8)],
) -> Result<(), TokpackError> {
    let rec_bytes = token_byte_width(dtype) + 1;
    let mut buf = Vec::with_capacity(rows.len() * rec_bytes);
    match dtype {
        Dtype::U16 => {
            for &(prev_tok, len) in rows {
                buf.extend_from_slice(&(prev_tok as u16).to_le_bytes());
                buf.push(len);
            }
        }
        Dtype::U32 => {
            for &(prev_tok, len) in rows {
                buf.extend_from_slice(&prev_tok.to_le_bytes());
                buf.push(len);
            }
        }
    }
    w.write_all(&buf)?;
    Ok(())
}

fn read_unique_rank_tokens(
    r: &mut impl Read,
    dtype: Dtype,
    vocab_size: u32,
    num_ranks: usize,
) -> Result<Vec<u32>, TokpackError> {
    if num_ranks == 0 {
        return Ok(Vec::new());
    }
    let tok_bytes = token_byte_width(dtype);
    let mut rank_to_tok = Vec::with_capacity(num_ranks.min(4096));
    let mut seen: Vec<u64> =
        try_vec_zeroed((vocab_size as usize).div_ceil(64), "rank_to_tok seen")?;
    let mut buf = [0u8; 4096 * 4];
    let mut remaining = num_ranks;
    while remaining > 0 {
        let chunk_toks = remaining.min(4096);
        let byte_len = chunk_toks * tok_bytes;
        r.read_exact(&mut buf[..byte_len])?;
        for chunk in buf[..byte_len].chunks_exact(tok_bytes) {
            let tok = decode_tok_le(dtype, chunk);
            if tok >= vocab_size {
                return Err(TokpackError::InvalidModel(format!(
                    "rank_to_tok token {tok} out of bounds for vocab_size {vocab_size}"
                )));
            }
            let word = (tok >> 6) as usize;
            let bit = 1u64 << (tok & 63);
            if (seen[word] & bit) != 0 {
                return Err(TokpackError::InvalidModel(format!(
                    "duplicate token {tok} in rank_to_tok"
                )));
            }
            seen[word] |= bit;
            rank_to_tok.push(tok);
        }
        remaining -= chunk_toks;
    }
    Ok(rank_to_tok)
}

fn read_active_rows(
    r: &mut impl Read,
    dtype: Dtype,
    vocab_size: u32,
    num_rows: usize,
    num_entries: usize,
    row_start: &mut [u32],
    row_len: &mut [u8],
) -> Result<(), TokpackError> {
    let tok_bytes = token_byte_width(dtype);
    let rec_bytes = tok_bytes + 1;
    let mut buf = [0u8; 4096 * 5];
    let mut remaining = num_rows;
    let mut last_prev: Option<u32> = None;
    let mut running_entries = 0usize;

    while remaining > 0 {
        let chunk_rows = remaining.min(4096);
        let byte_len = chunk_rows * rec_bytes;
        r.read_exact(&mut buf[..byte_len])?;
        for rec in buf[..byte_len].chunks_exact(rec_bytes) {
            let prev_tok = decode_tok_le(dtype, &rec[..tok_bytes]);
            let len = rec[tok_bytes];
            if prev_tok >= vocab_size {
                return Err(TokpackError::InvalidModel(format!(
                    "bigram row prev_tok {prev_tok} out of bounds for vocab_size {vocab_size}"
                )));
            }
            if let Some(last) = last_prev {
                if prev_tok <= last {
                    return Err(TokpackError::InvalidModel(format!(
                        "bigram rows must have strictly ascending prev_tok (got {prev_tok} after {last})"
                    )));
                }
            }
            if len == 0 || len as usize > MAX_BIGRAM_K {
                return Err(TokpackError::InvalidModel(format!(
                    "bigram row_len {len} out of supported range 1..={MAX_BIGRAM_K}"
                )));
            }
            let next_running = running_entries + len as usize;
            if next_running > num_entries {
                return Err(TokpackError::InvalidModel(format!(
                    "bigram row lengths sum past num_entries ({num_entries})"
                )));
            }
            row_start[prev_tok as usize] = running_entries as u32;
            row_len[prev_tok as usize] = len;
            running_entries = next_running;
            last_prev = Some(prev_tok);
        }
        remaining -= chunk_rows;
    }

    if running_entries != num_entries {
        return Err(TokpackError::InvalidModel(format!(
            "bigram row lengths sum to {running_entries}, expected {num_entries}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MAX_VOCAB_SIZE;
    use std::io::Cursor;

    fn sample_rank_to_tok(vocab_size: u32, count: usize) -> Vec<u32> {
        (0..count as u32).take(vocab_size as usize).collect()
    }

    #[test]
    fn test_bitstream_roundtrip_and_bounds() {
        // Empty bitstream
        let empty = BitWriter::new().finish();
        assert!(empty.is_empty());
        let mut r_empty = BitReader::new(&empty);
        assert_eq!(r_empty.read_bits(0).unwrap(), 0);
        r_empty.finish().unwrap();
        assert!(matches!(
            r_empty.read_bits(1),
            Err(TokpackError::CorruptBlock(0))
        ));

        // Deterministic PRNG writes across 0..=24 bits
        let mut writer = BitWriter::new();
        let mut expected: Vec<(u8, u32)> = Vec::new();
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let bit_widths = [0u8, 1, 2, 3, 5, 7, 8, 9, 13, 15, 16, 17, 23, 24];
        for i in 0..5000usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nbits = bit_widths[i % bit_widths.len()];
            let mask = if nbits == 0 { 0 } else { (1u32 << nbits) - 1 };
            let raw = (state >> 32) as u32;
            let val = raw & mask;
            // Occasionally pass dirty upper bits to verify write_bits masks cleanly.
            let passed = if i % 7 == 0 { raw } else { val };
            writer.write_bits(passed, nbits);
            expected.push((nbits, val));
        }

        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        for (idx, &(nbits, exp)) in expected.iter().enumerate() {
            let got = reader
                .read_bits(nbits)
                .unwrap_or_else(|e| panic!("read_bits failed at {idx} (nbits={nbits}): {e:?}"));
            assert_eq!(got, exp, "mismatch at index {idx} (nbits={nbits})");
        }
        reader
            .finish()
            .expect("exact bitstream should finish cleanly");

        // Reject >24 bits
        let mut r_oob = BitReader::new(&bytes);
        assert!(matches!(
            r_oob.read_bits(25),
            Err(TokpackError::CorruptBlock(0))
        ));

        // Truncated stream fails on read
        let mut r_trunc = BitReader::new(&bytes[..bytes.len() - 1]);
        let mut saw_err = false;
        for &(nbits, _) in &expected {
            if let Err(err) = r_trunc.read_bits(nbits) {
                assert!(matches!(err, TokpackError::CorruptBlock(0)));
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "truncated bitstream must fail");

        // Trailing non-zero padding bits in final partial byte rejected by finish()
        let mut w_pad = BitWriter::new();
        w_pad.write_bits(0b10101, 5);
        let mut pad_bytes = w_pad.finish();
        assert_eq!(pad_bytes.len(), 1);
        pad_bytes[0] |= 0x80;
        let mut r_pad = BitReader::new(&pad_bytes);
        assert_eq!(r_pad.read_bits(5).unwrap(), 0b10101);
        assert!(matches!(r_pad.finish(), Err(TokpackError::CorruptBlock(0))));

        // Trailing unread whole byte rejected by finish()
        let mut extra_byte = bytes.clone();
        extra_byte.push(0);
        let mut r_extra = BitReader::new(&extra_byte);
        for &(nbits, _) in &expected {
            r_extra.read_bits(nbits).unwrap();
        }
        assert!(matches!(
            r_extra.finish(),
            Err(TokpackError::CorruptBlock(0))
        ));
    }

    #[test]
    fn test_bitreader_64bit_refill_boundaries() {
        // Test exact buffer lengths spanning the 8-byte refill boundary: 7, 8, 9, 15, 16 bytes.
        for &target_len in &[7usize, 8, 9, 15, 16] {
            for total_bits in (target_len * 8 - 7)..=(target_len * 8) {
                // Mix bit widths 1..=24 to hit various `self.bits` offsets (0..=23) at refill.
                for &pattern_step in &[1u8, 3, 7, 9, 13, 17, 24] {
                    let mut writer = BitWriter::new();
                    let mut ops: Vec<(u8, u32)> = Vec::new();
                    let mut rem = total_bits;
                    let mut seed: u32 = 0xA5A5_5A5A ^ (total_bits as u32);
                    while rem > 0 {
                        let w = pattern_step.min(rem as u8);
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let mask = if w == 32 { u32::MAX } else { (1u32 << w) - 1 };
                        let val = (seed >> 8) & mask;
                        writer.write_bits(val, w);
                        ops.push((w, val));
                        rem -= w as usize;
                    }
                    let bytes = writer.finish();
                    assert_eq!(bytes.len(), target_len);

                    let mut reader = BitReader::new(&bytes);
                    for (idx, &(w, exp)) in ops.iter().enumerate() {
                        let got = reader.read_bits(w).unwrap_or_else(|e| {
                            panic!("len={target_len} bits={total_bits} step={pattern_step} op={idx}: {e:?}")
                        });
                        assert_eq!(
                            got, exp,
                            "mismatch len={target_len} bits={total_bits} step={pattern_step} op={idx}"
                        );
                    }
                    reader.finish().unwrap_or_else(|e| {
                        panic!("finish failed len={target_len} bits={total_bits} step={pattern_step}: {e:?}")
                    });

                    // Reading past the end of the byte buffer must fail cleanly.
                    let pad_bits = target_len * 8 - total_bits;
                    assert!(matches!(
                        reader.read_bits((pad_bits + 1) as u8),
                        Err(TokpackError::CorruptBlock(0))
                    ));

                    // Appending a trailing zero byte must fail finish() even across 8-byte refill.
                    let mut with_extra = bytes.clone();
                    with_extra.push(0);
                    let mut r_extra = BitReader::new(&with_extra);
                    for &(w, _) in &ops {
                        r_extra.read_bits(w).unwrap();
                    }
                    assert!(
                        matches!(r_extra.finish(), Err(TokpackError::CorruptBlock(0))),
                        "trailing byte not rejected len={target_len} bits={total_bits} step={pattern_step}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_fast_u16_tables_validation() {
        let vocab_size = 128u32;
        let ev_model =
            FreqModel::from_tokens_u16(&[BASE_LIT], EVENT_VOCAB_SIZE, V2_EV_PROB_BITS).unwrap();
        let dist_model =
            FreqModel::from_counts(&[0u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS).unwrap();

        let mut row_start = vec![0u32; vocab_size as usize];
        let mut row_len = vec![0u8; vocab_size as usize];
        row_start[5] = 0;
        row_len[5] = 2;
        row_start[10] = 2;
        row_len[10] = 1;
        let bigram = BigramTable {
            entries: vec![7, 8, 9],
            row_start,
            row_len,
        };
        let model = BigramLzModel::new(
            Dtype::U16,
            vocab_size,
            (0..vocab_size).collect(),
            bigram,
            ev_model.clone(),
            dist_model.clone(),
        )
        .unwrap();
        let fast = model.build_fast_u16_tables().unwrap();
        assert_eq!(fast.vocab_size(), vocab_size);
        assert_eq!(fast.entries_u16(), &[7u16, 8, 9]);
        assert_eq!(fast.packed_rows()[5], 2); // (0 << 7) | 2
        assert_eq!(fast.packed_rows()[10], (2 << 7) | 1);
        assert_eq!(fast.packed_rows()[0], 0);

        // U32 rejected
        let mut u32_model = model.clone();
        u32_model.dtype = Dtype::U32;
        assert!(matches!(
            u32_model.build_fast_u16_tables(),
            Err(TokpackError::InvalidModel(_))
        ));

        // Mutated OOB entry rejected
        let mut bad_entry_model = model.clone();
        bad_entry_model.bigram.entries[0] = vocab_size;
        assert!(matches!(
            bad_entry_model.build_fast_u16_tables(),
            Err(TokpackError::InvalidModel(_))
        ));

        // Mutated OOB row slice rejected
        let mut bad_row_model = model;
        bad_row_model.bigram.row_start[10] = 10;
        assert!(matches!(
            bad_row_model.build_fast_u16_tables(),
            Err(TokpackError::InvalidModel(_))
        ));
    }

    #[test]
    fn test_bigram_table_tiers_and_lookup() {
        // 1. Empty tier (< 200_000 tokens)
        let small_tokens: Vec<u16> = (0..199_999u32).map(|i| (i % 100) as u16).collect();
        let ranks_small = sample_rank_to_tok(100, 100);
        let empty_tbl = BigramTable::build_u16(&small_tokens, &ranks_small, 100).unwrap();
        assert!(empty_tbl.entries.is_empty());
        assert_eq!(empty_tbl.row_start.len(), 100);
        assert_eq!(empty_tbl.row_len.len(), 100);
        assert!(empty_tbl.row_len.iter().all(|&l| l == 0));
        assert_eq!(empty_tbl.lookup_rank(0, 1), None);
        assert_eq!(empty_tbl.get(0, 0), None);

        // 2. Compact tier (200_000..2_000_000 tokens): [(256, 32), (1024, 16)]
        let vocab_u16 = 1_500u32;
        let mut tokens_mid = Vec::with_capacity(220_000);
        for rep in 0..40u16 {
            for _ in 0..40 {
                tokens_mid.push(0);
                tokens_mid.push(100 + rep);
            }
        }
        for rep in 0..20u16 {
            for _ in 0..20 {
                tokens_mid.push(300);
                tokens_mid.push(200 + rep);
            }
        }
        for rep in 0..5u16 {
            for _ in 0..20 {
                tokens_mid.push(1350);
                tokens_mid.push(400 + rep);
            }
        }
        while tokens_mid.len() < 220_000 {
            let idx = tokens_mid.len() as u16;
            tokens_mid.push(1 + (idx % 200));
        }

        let ranks_mid = sample_rank_to_tok(vocab_u16, vocab_u16 as usize);
        let mid_tbl = BigramTable::build_u16(&tokens_mid, &ranks_mid, vocab_u16).unwrap();
        assert_eq!(mid_tbl.row_len[0], 32);
        assert_eq!(mid_tbl.row_len[300], 16);
        assert_eq!(mid_tbl.row_len[1350], 0);
        // Tie-breaking check: all 40 successors of 0 had equal frequency -> lowest token IDs kept first.
        assert_eq!(mid_tbl.get(0, 0), Some(100));
        assert_eq!(mid_tbl.get(0, 31), Some(131));

        for prev in 0..vocab_u16 {
            let len = mid_tbl.row_len[prev as usize] as usize;
            for rank in 0..len {
                let next = mid_tbl
                    .get(prev, rank)
                    .expect("valid rank must return Some");
                assert_eq!(mid_tbl.lookup_rank(prev, next), Some(rank as u16));
            }
            assert_eq!(mid_tbl.get(prev, len), None);
        }
        assert_eq!(mid_tbl.lookup_rank(vocab_u16, 0), None);
        assert_eq!(mid_tbl.get(vocab_u16, 0), None);

        // 3. Large tier (>= 2_000_000 tokens): [(1024, 64), (3072, 32), (8192, 16)]
        let vocab_large = 13_000u32;
        let mut tokens_large = Vec::with_capacity(2_000_100);
        for rep in 0..70u16 {
            for _ in 0..10 {
                tokens_large.push(0);
                tokens_large.push(500 + rep);
            }
        }
        for rep in 0..40u16 {
            for _ in 0..10 {
                tokens_large.push(1024);
                tokens_large.push(600 + rep);
            }
        }
        for rep in 0..20u16 {
            for _ in 0..10 {
                tokens_large.push(4096);
                tokens_large.push(700 + rep);
            }
        }
        for rep in 0..5u16 {
            for _ in 0..10 {
                tokens_large.push(12288);
                tokens_large.push(800 + rep);
            }
        }
        while tokens_large.len() < 2_000_100 {
            let idx = tokens_large.len() as u16;
            tokens_large.push(1 + (idx % 500));
        }
        let ranks_large = sample_rank_to_tok(vocab_large, vocab_large as usize);
        let large_tbl = BigramTable::build_u16(&tokens_large, &ranks_large, vocab_large).unwrap();
        assert_eq!(large_tbl.row_len[0], 64);
        assert_eq!(large_tbl.row_len[1024], 32);
        assert_eq!(large_tbl.row_len[4096], 16);
        assert_eq!(large_tbl.row_len[12288], 0);

        // 4. u32 tokens > 65_535
        let vocab_u32 = 128_256u32;
        let mut tokens_u32 = Vec::with_capacity(200_100);
        let high_prev = 80_000u32;
        let high_next_a = 120_000u32;
        let high_next_b = 128_255u32;
        for _ in 0..50 {
            tokens_u32.push(high_prev);
            tokens_u32.push(high_next_a);
        }
        for _ in 0..25 {
            tokens_u32.push(high_prev);
            tokens_u32.push(high_next_b);
        }
        while tokens_u32.len() < 200_100 {
            tokens_u32.push(70_000 + (tokens_u32.len() as u32 % 500));
        }
        let mut ranks_u32 = vec![high_prev, high_next_a, high_next_b];
        for t in 70_000..70_500u32 {
            ranks_u32.push(t);
        }
        let u32_tbl = BigramTable::build_u32(&tokens_u32, &ranks_u32, vocab_u32).unwrap();
        assert_eq!(u32_tbl.row_len[high_prev as usize], 2);
        assert_eq!(u32_tbl.get(high_prev, 0), Some(high_next_a));
        assert_eq!(u32_tbl.get(high_prev, 1), Some(high_next_b));
        assert_eq!(u32_tbl.lookup_rank(high_prev, high_next_a), Some(0));
        assert_eq!(u32_tbl.lookup_rank(high_prev, high_next_b), Some(1));
    }

    #[test]
    fn test_bigram_lz_model_roundtrip_u16_and_u32() {
        // 1. U16 realistic skewed model with rANS-compressed bigram table
        let vocab_u16 = 2_048u32;
        let mut tokens_u16 = Vec::with_capacity(210_000);
        for i in 0..210_000usize {
            let prev = ((i * 17) % 150) as u16;
            let next = ((i * 7 + (prev as usize) * 3) % 40) as u16;
            tokens_u16.push(prev);
            tokens_u16.push(next);
        }
        tokens_u16.truncate(210_000);
        let rank_to_tok_u16 = sample_rank_to_tok(vocab_u16, vocab_u16 as usize);
        let bigram_u16 = BigramTable::build_u16(&tokens_u16, &rank_to_tok_u16, vocab_u16).unwrap();
        assert!(!bigram_u16.entries.is_empty());

        let mut ev_counts = vec![0u64; EVENT_VOCAB_SIZE as usize];
        ev_counts[0] = 500;
        ev_counts[80] = 300;
        ev_counts[1104] = 50;
        let ev_model = FreqModel::from_counts(&ev_counts, V2_EV_PROB_BITS).unwrap();

        let mut dist_counts = vec![0u64; DIST_VOCAB_SIZE as usize];
        dist_counts[0] = 200;
        dist_counts[5] = 100;
        let dist_model = FreqModel::from_counts(&dist_counts, V2_DIST_PROB_BITS).unwrap();

        let model_u16 = BigramLzModel::new(
            Dtype::U16,
            vocab_u16,
            rank_to_tok_u16,
            bigram_u16.clone(),
            ev_model.clone(),
            dist_model.clone(),
        )
        .unwrap();
        assert!(model_u16.ev_table.is_some());
        assert!(model_u16.dist_table.is_some());

        let mut buf = Vec::new();
        model_u16.write_to(&mut buf).unwrap();

        let mut ev_buf = Vec::new();
        ev_model.write_to(&mut ev_buf).unwrap();
        let mut dist_buf = Vec::new();
        dist_model.write_to(&mut dist_buf).unwrap();
        let active_rows_count = bigram_u16.row_len.iter().filter(|&&l| l > 0).count();
        let fixed_overhead = 4
            + model_u16.rank_to_tok.len() * 2
            + 8
            + active_rows_count * 3
            + ev_buf.len()
            + dist_buf.len();
        let bigram_section_bytes = buf.len() - fixed_overhead;
        let raw_entries_bytes = bigram_u16.entries.len() * 2;
        assert!(
            bigram_section_bytes < raw_entries_bytes,
            "compressed bigram section ({bigram_section_bytes}) should shrink below raw entries ({raw_entries_bytes})"
        );

        let decoded_u16 =
            BigramLzModel::read_from(&mut Cursor::new(&buf), Dtype::U16, vocab_u16).unwrap();
        assert_eq!(decoded_u16, model_u16);

        // 2. U32 model with tokens > 65_535
        let vocab_u32 = 100_000u32;
        let mut tokens_u32 = Vec::with_capacity(205_000);
        for i in 0..205_000usize {
            tokens_u32.push(80_000 + ((i * 13) % 80) as u32);
        }
        let rank_to_tok_u32: Vec<u32> = (80_000..80_200).collect();
        let bigram_u32 = BigramTable::build_u32(&tokens_u32, &rank_to_tok_u32, vocab_u32).unwrap();
        assert!(!bigram_u32.entries.is_empty());
        assert!(bigram_u32.entries.iter().all(|&t| t >= 80_000));

        let model_u32 = BigramLzModel::new(
            Dtype::U32,
            vocab_u32,
            rank_to_tok_u32,
            bigram_u32,
            ev_model.clone(),
            dist_model,
        )
        .unwrap();
        let mut buf32 = Vec::new();
        model_u32.write_to(&mut buf32).unwrap();
        let decoded_u32 =
            BigramLzModel::read_from(&mut Cursor::new(&buf32), Dtype::U32, vocab_u32).unwrap();
        assert_eq!(decoded_u32, model_u32);

        // 3. Empty shard model (ev_table = None, dist_table = None)
        let empty_ev =
            FreqModel::from_counts(&vec![0u64; EVENT_VOCAB_SIZE as usize], V2_EV_PROB_BITS)
                .unwrap();
        let empty_dist =
            FreqModel::from_counts(&vec![0u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS)
                .unwrap();
        let empty_bigram = BigramTable::build_u16(&[], &[], 0).unwrap();
        let empty_model = BigramLzModel::new(
            Dtype::U16,
            0,
            Vec::new(),
            empty_bigram,
            empty_ev,
            empty_dist.clone(),
        )
        .unwrap();
        assert!(empty_model.ev_table.is_none());
        assert!(empty_model.dist_table.is_none());
        let mut empty_buf = Vec::new();
        empty_model.write_to(&mut empty_buf).unwrap();
        let decoded_empty =
            BigramLzModel::read_from(&mut Cursor::new(&empty_buf), Dtype::U16, 0).unwrap();
        assert_eq!(decoded_empty, empty_model);

        // 4. Non-empty shard with zero LZ matches (ev_table = Some, dist_table = None)
        let zero_lz = BigramLzModel::new(
            Dtype::U16,
            100,
            vec![1, 2, 3],
            BigramTable::build_u16(&[1, 2, 3], &[1, 2, 3], 100).unwrap(),
            ev_model,
            empty_dist,
        )
        .unwrap();
        assert!(zero_lz.ev_table.is_some());
        assert!(zero_lz.dist_table.is_none());
        let mut zero_lz_buf = Vec::new();
        zero_lz.write_to(&mut zero_lz_buf).unwrap();
        let decoded_zero_lz =
            BigramLzModel::read_from(&mut Cursor::new(&zero_lz_buf), Dtype::U16, 100).unwrap();
        assert_eq!(decoded_zero_lz, zero_lz);
    }

    #[test]
    fn test_bigram_lz_model_rejects_corrupt_and_oversized() {
        let vocab_size = 16u32;
        let empty_ev =
            FreqModel::from_counts(&vec![0u64; EVENT_VOCAB_SIZE as usize], V2_EV_PROB_BITS)
                .unwrap();
        let empty_dist =
            FreqModel::from_counts(&vec![0u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS)
                .unwrap();

        // 1. Oversized vocab_size
        let err = BigramLzModel::read_from(&mut Cursor::new(&[]), Dtype::U32, MAX_VOCAB_SIZE + 1)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
        let err = BigramLzModel::read_from(&mut Cursor::new(&[]), Dtype::U16, 65_537).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let build_raw_prefix = |ranks: &[u16], rows: &[(u16, u8)], num_entries: u32| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&(ranks.len() as u32).to_le_bytes());
            for &r in ranks {
                buf.extend_from_slice(&r.to_le_bytes());
            }
            buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            buf.extend_from_slice(&num_entries.to_le_bytes());
            for &(prev, len) in rows {
                buf.extend_from_slice(&prev.to_le_bytes());
                buf.push(len);
            }
            buf
        };

        // 2. num_ranks > vocab_size
        let mut too_many_ranks = Vec::new();
        too_many_ranks.extend_from_slice(&(vocab_size + 1).to_le_bytes());
        let err =
            BigramLzModel::read_from(&mut Cursor::new(&too_many_ranks), Dtype::U16, vocab_size)
                .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 3. OOB rank_to_tok
        let oob_rank = build_raw_prefix(&[vocab_size as u16], &[], 0);
        let err = BigramLzModel::read_from(&mut Cursor::new(&oob_rank), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 4. Duplicate rank_to_tok
        let dup_rank = build_raw_prefix(&[3, 5, 3], &[], 0);
        let err = BigramLzModel::read_from(&mut Cursor::new(&dup_rank), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 5. Oversized num_bigram_entries
        let mut over_entries = Vec::new();
        over_entries.extend_from_slice(&0u32.to_le_bytes());
        over_entries.extend_from_slice(&1u32.to_le_bytes());
        over_entries.extend_from_slice(&((MAX_BIGRAM_ENTRIES as u32) + 1).to_le_bytes());
        let err = BigramLzModel::read_from(&mut Cursor::new(&over_entries), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 6. num_rows > vocab_size
        let mut over_rows = Vec::new();
        over_rows.extend_from_slice(&0u32.to_le_bytes());
        over_rows.extend_from_slice(&(vocab_size + 1).to_le_bytes());
        over_rows.extend_from_slice(&1u32.to_le_bytes());
        let err = BigramLzModel::read_from(&mut Cursor::new(&over_rows), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 7. Invalid row_len > MAX_BIGRAM_K (65) and row_len == 0
        let bad_row_len = build_raw_prefix(&[], &[(0, 65)], 65);
        let err = BigramLzModel::read_from(&mut Cursor::new(&bad_row_len), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let zero_row_len = build_raw_prefix(&[], &[(0, 0)], 0);
        let err = BigramLzModel::read_from(&mut Cursor::new(&zero_row_len), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 8. Non-ascending prev_tok and mismatched sum(row_len)
        let non_asc = build_raw_prefix(&[], &[(5, 1), (5, 1)], 2);
        let err = BigramLzModel::read_from(&mut Cursor::new(&non_asc), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let sum_mismatch = build_raw_prefix(&[], &[(1, 2), (2, 2)], 5);
        let err = BigramLzModel::read_from(&mut Cursor::new(&sum_mismatch), Dtype::U16, vocab_size)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 9. Inconsistent bigram header counts rejected upfront before row allocation
        let no_rows_with_entries = build_raw_prefix(&[], &[], 2);
        let err = BigramLzModel::read_from(
            &mut Cursor::new(&no_rows_with_entries),
            Dtype::U16,
            vocab_size,
        )
        .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let mut rows_gt_entries = Vec::new();
        rows_gt_entries.extend_from_slice(&0u32.to_le_bytes()); // num_ranks
        rows_gt_entries.extend_from_slice(&3u32.to_le_bytes()); // num_rows
        rows_gt_entries.extend_from_slice(&2u32.to_le_bytes()); // num_entries
        let err =
            BigramLzModel::read_from(&mut Cursor::new(&rows_gt_entries), Dtype::U16, vocab_size)
                .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let mut entries_exceed_k_cap = Vec::new();
        entries_exceed_k_cap.extend_from_slice(&0u32.to_le_bytes()); // num_ranks
        entries_exceed_k_cap.extend_from_slice(&1u32.to_le_bytes()); // num_rows
        entries_exceed_k_cap.extend_from_slice(&((MAX_BIGRAM_K as u32) + 1).to_le_bytes());
        let err = BigramLzModel::read_from(
            &mut Cursor::new(&entries_exceed_k_cap),
            Dtype::U16,
            vocab_size,
        )
        .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 10. Tight bg_rans_len cap (for small num_entries) and corrupt/empty bg_model/bg_rans
        let mut tight_rans_len = build_raw_prefix(&[], &[(0, 2)], 2);
        let bg_model = FreqModel::from_tokens_u16(&[1, 2], vocab_size, MAX_PROB_BITS).unwrap();
        bg_model.write_to(&mut tight_rans_len).unwrap();
        let tight_cap = 20 + 2 * (2 + 2); // 28 bytes for U16 with num_entries=2
        tight_rans_len.extend_from_slice(&((tight_cap as u32) + 1).to_le_bytes());
        let err =
            BigramLzModel::read_from(&mut Cursor::new(&tight_rans_len), Dtype::U16, vocab_size)
                .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // Empty bg_model when num_entries > 0 -> InvalidModel
        let mut empty_bg_model_buf = build_raw_prefix(&[], &[(0, 2)], 2);
        let empty_bg_model =
            FreqModel::from_counts(&vec![0u64; vocab_size as usize], MAX_PROB_BITS).unwrap();
        empty_bg_model.write_to(&mut empty_bg_model_buf).unwrap();
        let err = BigramLzModel::read_from(
            &mut Cursor::new(&empty_bg_model_buf),
            Dtype::U16,
            vocab_size,
        )
        .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // Corrupt bg_rans payload -> InvalidModel (not CorruptBlock)
        let mut corrupt_bg_rans = build_raw_prefix(&[], &[(0, 2)], 2);
        bg_model.write_to(&mut corrupt_bg_rans).unwrap();
        corrupt_bg_rans.extend_from_slice(&12u32.to_le_bytes());
        corrupt_bg_rans.extend_from_slice(&[0xFFu8; 12]);
        let err =
            BigramLzModel::read_from(&mut Cursor::new(&corrupt_bg_rans), Dtype::U16, vocab_size)
                .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let mut corrupt_bg_rans_u32 = Vec::new();
        corrupt_bg_rans_u32.extend_from_slice(&0u32.to_le_bytes()); // num_ranks
        corrupt_bg_rans_u32.extend_from_slice(&1u32.to_le_bytes()); // num_rows
        corrupt_bg_rans_u32.extend_from_slice(&2u32.to_le_bytes()); // num_entries
        corrupt_bg_rans_u32.extend_from_slice(&0u32.to_le_bytes()); // prev_tok = 0 (u32)
        corrupt_bg_rans_u32.push(2); // row_len = 2
        let bg_model_u32 = FreqModel::from_tokens_u32(&[1, 2], vocab_size, MAX_PROB_BITS).unwrap();
        bg_model_u32.write_to(&mut corrupt_bg_rans_u32).unwrap();
        corrupt_bg_rans_u32.extend_from_slice(&12u32.to_le_bytes());
        corrupt_bg_rans_u32.extend_from_slice(&[0xFFu8; 12]);
        let err = BigramLzModel::read_from(
            &mut Cursor::new(&corrupt_bg_rans_u32),
            Dtype::U32,
            vocab_size,
        )
        .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 11. Truncated buffers return TokpackError::Io
        let valid_empty = BigramLzModel::new(
            Dtype::U16,
            vocab_size,
            vec![0, 1],
            BigramTable::build_u16(&[], &[], vocab_size).unwrap(),
            empty_ev,
            empty_dist,
        )
        .unwrap();
        let mut full = Vec::new();
        valid_empty.write_to(&mut full).unwrap();
        for trunc_len in [0usize, 2, 6, 12, full.len() - 1] {
            let err = BigramLzModel::read_from(
                &mut Cursor::new(&full[..trunc_len]),
                Dtype::U16,
                vocab_size,
            )
            .unwrap_err();
            assert!(
                matches!(err, TokpackError::Io(_)),
                "trunc_len={trunc_len} expected Io, got {err:?}"
            );
        }
    }

    #[test]
    fn test_bigram_table_multi_wave_and_degenerate_single_token() {
        // 4,100,000 tokens crosses the WAVE_PAIRS = 4_000_000 boundary and exercises
        // degenerate single-token chunk RLE collapse.
        let vocab_size = 16u32;
        let mut tokens = vec![7u16; 4_100_000];
        // Place distinct transitions in wave 1, on the wave boundary, and in wave 2
        // to verify cross-wave u64 merging.
        tokens[10] = 3;
        tokens[4_000_000] = 5;
        tokens[4_050_000] = 3;
        tokens[4_050_001] = 3;
        let ranks: Vec<u32> = (0..vocab_size).collect();
        let tbl = BigramTable::build_u16(&tokens, &ranks, vocab_size).unwrap();
        assert_eq!(tbl.row_len[7], 3);
        assert_eq!(tbl.get(7, 0), Some(7));
        assert_eq!(tbl.get(7, 1), Some(3));
        assert_eq!(tbl.get(7, 2), Some(5));
        assert_eq!(tbl.row_len[3], 2);
        assert_eq!(tbl.get(3, 0), Some(7));
        assert_eq!(tbl.get(3, 1), Some(3));
        assert_eq!(tbl.row_len[5], 1);
        assert_eq!(tbl.get(5, 0), Some(7));
    }
}
