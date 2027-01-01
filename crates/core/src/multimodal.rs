use std::io::{Read, Write};

use crate::bigram_model::{BitReader, BitWriter};
use crate::rans::DecodeTable;
use crate::{FreqModel, TokpackError, MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS};

/// Lower bound of the 32-bit rANS normalized state interval `[RANS_L, u32::MAX]`.
const RANS_L: u32 = 1 << 16;

/// Default frequency quantization precision for `CodecId::MultimodalRvqRans` (`scale = 8192`).
pub const V3_PROB_BITS: u8 = 13;

/// Number of run-length symbols reserved for `TemporalRepeatRle` mode.
pub const NUM_RLE_SYMS: u32 = 16;

/// Maximum run length encodable by a single RLE symbol (`4099 + (1 << 12) - 1 = 8194`).
pub const MAX_RLE_RUN: u32 = 8194;

/// Maximum per-codebook groups for 2D `[T, Q]` audio RVQ shards.
pub const MAX_RVQ_GROUPS: usize = 32;

/// Aggregate cap on model symbols across all RVQ groups (`4,194,304`),
/// bounding dense `freqs + cdfs` tables to `<= 32 MiB` (safe even on `wasm32`).
pub const MAX_RVQ_TOTAL_MODEL_SYMBOLS: u64 = 1 << 22;

/// Minimum bytes per group inside a `CodecId::MultimodalRvqRans` block:
/// `num_events (4) + rans_len (4) + extra_len (4) + 4 initial rANS states (16)`.
pub const MIN_V3_GROUP_BYTES: u64 = 28;

/// Run-length bucket definitions: `(base_run, extra_bits)`.
const RLE_BUCKETS: [(u32, u8); 16] = [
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
];

/// Minimum empirical temporal repeat rate to choose `TemporalRepeatRle` over `Literal`.
const TEMPORAL_REPEAT_THRESHOLD: f64 = 0.08;

/// Per-group coding mode for `CodecId::MultimodalRvqRans`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RvqGroupMode {
    Literal = 0,
    TemporalRepeatRle = 1,
}

impl TryFrom<u8> for RvqGroupMode {
    type Error = TokpackError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Literal),
            1 => Ok(Self::TemporalRepeatRle),
            other => Err(TokpackError::InvalidModel(format!(
                "unknown RVQ group mode: {other}"
            ))),
        }
    }
}

/// Number of bits needed to represent any token in `0..vocab_size`.
#[inline]
pub fn vocab_bits(vocab_size: u32) -> u8 {
    if vocab_size <= 1 {
        0
    } else {
        (32 - (vocab_size - 1).leading_zeros()) as u8
    }
}

#[inline]
fn encode_rle_run(run: u32) -> (u32, u8, u32) {
    debug_assert!((1..=MAX_RLE_RUN).contains(&run));
    if run <= 4 {
        return (run - 1, 0, 0);
    }
    let off = run - 3;
    let code = (32 - off.leading_zeros()) + 2;
    let idx = code as usize;
    let (base, eb) = RLE_BUCKETS[idx];
    (code, eb, run - base)
}

#[inline]
fn decode_rle_run(code: u32, br: &mut BitReader<'_>) -> Result<u32, TokpackError> {
    let idx = code as usize;
    if idx >= RLE_BUCKETS.len() {
        return Err(TokpackError::CorruptBlock(0));
    }
    let (base, eb) = RLE_BUCKETS[idx];
    let extra = if eb > 0 { br.read_bits(eb)? } else { 0 };
    Ok(base + extra)
}

/// Ensures every RLE run-length code observed in `counts` keeps `freq >= 1`
/// so rare long runs are never folded into `escape_sym` (which only carries literals).
fn ensure_active_rle_syms(
    fm: &mut FreqModel,
    counts: &[u64],
    vocab_size: u32,
) -> Result<(), TokpackError> {
    let start = vocab_size as usize;
    let end = (start + NUM_RLE_SYMS as usize).min(counts.len());
    let mut changed = false;
    for (sym, &c) in counts.iter().enumerate().take(end).skip(start) {
        if c > 0 && fm.freqs[sym] == 0 {
            let (donor, &donor_freq) = fm
                .freqs
                .iter()
                .enumerate()
                .filter(|&(i, &f)| i < start || i >= end || f > 1)
                .max_by_key(|&(_, f)| f)
                .ok_or_else(|| {
                    TokpackError::InvalidModel("no donor symbol to reserve RLE mass".to_string())
                })?;
            if donor_freq <= 1 {
                return Err(TokpackError::InvalidModel(
                    "insufficient probability mass to reserve active RLE symbol".to_string(),
                ));
            }
            fm.freqs[donor] -= 1;
            fm.freqs[sym] = 1;
            changed = true;
        }
    }
    if changed {
        let scale = fm.scale();
        let mut acc = 0u32;
        fm.cdfs[0] = 0;
        for (sym, &f) in fm.freqs.iter().enumerate() {
            acc += f;
            fm.cdfs[sym + 1] = acc;
        }
        debug_assert_eq!(acc, scale);
        for (sym, &f) in fm.freqs.iter().enumerate() {
            if f > 0 {
                let s = fm.cdfs[sym] as usize;
                let e = fm.cdfs[sym + 1] as usize;
                fm.cum2sym[s..e].fill(sym as u32);
            }
        }
    }
    Ok(())
}

/// Computes `frame_stride = product(shape[1..])` with strict validation.
pub fn validate_shape(
    shape: &[u64],
    total_tokens: u64,
    block_tokens: u32,
) -> Result<u64, TokpackError> {
    if shape.len() != 2 && shape.len() != 3 {
        return Err(TokpackError::InvalidModel(format!(
            "multimodal ndims must be 2 or 3, got {}",
            shape.len()
        )));
    }
    let mut frame_stride: u64 = 1;
    for &dim in &shape[1..] {
        if dim == 0 {
            return Err(TokpackError::InvalidModel(
                "multimodal spatial/codebook dimensions must be > 0".to_string(),
            ));
        }
        frame_stride = frame_stride.checked_mul(dim).ok_or_else(|| {
            TokpackError::InvalidModel("multimodal frame_stride overflows u64".to_string())
        })?;
    }
    let product = shape[0].checked_mul(frame_stride).ok_or_else(|| {
        TokpackError::InvalidModel("multimodal shape product overflows u64".to_string())
    })?;
    if product != total_tokens {
        return Err(TokpackError::InvalidModel(format!(
            "shape product {product} does not match total_tokens {total_tokens}"
        )));
    }
    if block_tokens == 0 {
        return Err(TokpackError::CorruptHeader(
            "block_tokens must be > 0".to_string(),
        ));
    }
    if u64::from(block_tokens) % frame_stride != 0 {
        return Err(TokpackError::InvalidModel(format!(
            "block_tokens {block_tokens} is not a multiple of frame_stride {frame_stride}"
        )));
    }
    Ok(frame_stride)
}

/// Determines `num_groups` for a validated shape: `Q` for 2D `[T, Q]` with `Q <= 32`, else `1`.
pub fn default_num_groups(shape: &[u64]) -> u16 {
    if shape.len() == 2 && shape[1] <= MAX_RVQ_GROUPS as u64 {
        shape[1] as u16
    } else {
        1
    }
}

/// Model section for `CodecId::MultimodalRvqRans`.
#[derive(Debug, Clone)]
pub struct RvqModel {
    pub shape_dims: Vec<u64>,
    pub frame_stride: u64,
    pub prob_bits: u8,
    pub vocab_size: u32,
    pub vocab_bits: u8,
    pub num_groups: u16,
    pub group_modes: Vec<RvqGroupMode>,
    pub group_models: Vec<FreqModel>,
    pub group_tables: Vec<Option<DecodeTable>>,
}

impl RvqModel {
    /// Trains an `RvqModel` from a row-major flat token slice with shape `shape`.
    pub fn train(
        tokens: &[u32],
        shape: &[u64],
        vocab_size: u32,
        prob_bits: u8,
        block_tokens: u32,
    ) -> Result<Self, TokpackError> {
        if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&prob_bits) {
            return Err(TokpackError::InvalidModel(format!(
                "prob_bits {prob_bits} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}"
            )));
        }
        if vocab_size > MAX_VOCAB_SIZE {
            return Err(TokpackError::InvalidModel(format!(
                "vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}"
            )));
        }
        let total_tokens = u64::try_from(tokens.len())
            .map_err(|_| TokpackError::InvalidModel("token count exceeds u64".to_string()))?;
        let frame_stride = validate_shape(shape, total_tokens, block_tokens)?;
        let num_groups = default_num_groups(shape);
        let max_ev_vocab = u64::from(vocab_size) + u64::from(NUM_RLE_SYMS) + 1;
        if u64::from(num_groups).saturating_mul(max_ev_vocab) > MAX_RVQ_TOTAL_MODEL_SYMBOLS {
            return Err(TokpackError::InvalidModel(format!(
                "aggregate RVQ model symbols ({num_groups} * {max_ev_vocab}) exceed maximum {MAX_RVQ_TOTAL_MODEL_SYMBOLS}"
            )));
        }
        let ng = num_groups as usize;
        let vb = vocab_bits(vocab_size);

        if total_tokens == 0 {
            let mut group_modes = Vec::with_capacity(ng);
            let mut group_models = Vec::with_capacity(ng);
            let mut group_tables = Vec::with_capacity(ng);
            let empty_counts = vec![0u64; vocab_size as usize];
            for _ in 0..ng {
                group_modes.push(RvqGroupMode::Literal);
                group_models.push(FreqModel::from_counts(&empty_counts, prob_bits)?);
                group_tables.push(None);
            }
            return Ok(Self {
                shape_dims: shape.to_vec(),
                frame_stride,
                prob_bits,
                vocab_size,
                vocab_bits: vb,
                num_groups,
                group_modes,
                group_models,
                group_tables,
            });
        }

        // Validate token bounds and compute per-group empirical temporal repeat rate.
        let fs = frame_stride as usize;
        let frames_per_block = (u64::from(block_tokens) / frame_stride) as usize;
        let total_frames = shape[0] as usize;

        let mut repeat_hits = vec![0u64; ng];
        let mut repeat_total = vec![0u64; ng];

        for block_start_frame in (0..total_frames).step_by(frames_per_block) {
            let f = (total_frames - block_start_frame).min(frames_per_block);
            let base = block_start_frame * fs;
            if f == 0 {
                continue;
            }
            // Validate frame 0 tokens
            for &tok in &tokens[base..base + fs] {
                if tok >= vocab_size {
                    return Err(TokpackError::InvalidModel(format!(
                        "token {tok} out of bounds for vocab_size {vocab_size}"
                    )));
                }
            }
            for t in 1..f {
                let row = base + t * fs;
                let prev_row = base + (t - 1) * fs;
                for s in 0..fs {
                    let tok = tokens[row + s];
                    if tok >= vocab_size {
                        return Err(TokpackError::InvalidModel(format!(
                            "token {tok} out of bounds for vocab_size {vocab_size}"
                        )));
                    }
                    let g = s % ng;
                    repeat_total[g] += 1;
                    if tok == tokens[prev_row + s] {
                        repeat_hits[g] += 1;
                    }
                }
            }
        }

        let rle_fits = vocab_size
            .checked_add(NUM_RLE_SYMS)
            .is_some_and(|v| v <= MAX_VOCAB_SIZE);
        let mut group_modes = Vec::with_capacity(ng);
        for g in 0..ng {
            let rate = if repeat_total[g] == 0 {
                0.0
            } else {
                repeat_hits[g] as f64 / repeat_total[g] as f64
            };
            let mode = if rle_fits && rate >= TEMPORAL_REPEAT_THRESHOLD {
                RvqGroupMode::TemporalRepeatRle
            } else {
                RvqGroupMode::Literal
            };
            group_modes.push(mode);
        }

        // Accumulate exact symbol frequencies per group across blocks.
        let mut group_counts: Vec<Vec<u64>> = (0..ng)
            .map(|g| {
                let ev_vocab = match group_modes[g] {
                    RvqGroupMode::Literal => vocab_size as usize,
                    RvqGroupMode::TemporalRepeatRle => vocab_size as usize + NUM_RLE_SYMS as usize,
                };
                vec![0u64; ev_vocab]
            })
            .collect();

        for block_start_frame in (0..total_frames).step_by(frames_per_block) {
            let f = (total_frames - block_start_frame).min(frames_per_block);
            let base = block_start_frame * fs;
            for s in 0..fs {
                let g = s % ng;
                let counts = &mut group_counts[g];
                match group_modes[g] {
                    RvqGroupMode::Literal => {
                        for t in 0..f {
                            let tok = tokens[base + t * fs + s] as usize;
                            counts[tok] += 1;
                        }
                    }
                    RvqGroupMode::TemporalRepeatRle => {
                        let first = tokens[base + s];
                        counts[first as usize] += 1;
                        let mut prev = first;
                        let mut t = 1usize;
                        while t < f {
                            let tok = tokens[base + t * fs + s];
                            if tok == prev {
                                let mut run: u32 = 1;
                                while t + (run as usize) < f
                                    && tokens[base + (t + run as usize) * fs + s] == prev
                                {
                                    run += 1;
                                }
                                let mut rem = run;
                                while rem > 0 {
                                    let chunk = rem.min(MAX_RLE_RUN);
                                    let (code, _, _) = encode_rle_run(chunk);
                                    counts[(vocab_size + code) as usize] += 1;
                                    rem -= chunk;
                                }
                                t += run as usize;
                            } else {
                                counts[tok as usize] += 1;
                                prev = tok;
                                t += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut group_models = Vec::with_capacity(ng);
        let mut group_tables = Vec::with_capacity(ng);
        for (g, counts) in group_counts.into_iter().enumerate() {
            let mut fm = FreqModel::from_counts(&counts, prob_bits)?;
            if group_modes[g] == RvqGroupMode::TemporalRepeatRle {
                ensure_active_rle_syms(&mut fm, &counts, vocab_size)?;
            }
            let table = if fm.cdfs.last().copied() == Some(fm.scale()) {
                Some(DecodeTable::from_model(&fm)?)
            } else {
                None
            };
            group_models.push(fm);
            group_tables.push(table);
        }

        Ok(Self {
            shape_dims: shape.to_vec(),
            frame_stride,
            prob_bits,
            vocab_size,
            vocab_bits: vb,
            num_groups,
            group_modes,
            group_models,
            group_tables,
        })
    }

    /// Serializes the `RvqModel` section into `w`.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), TokpackError> {
        let ndims = self.shape_dims.len();
        if ndims != 2 && ndims != 3 {
            return Err(TokpackError::InvalidModel(format!(
                "multimodal ndims must be 2 or 3, got {ndims}"
            )));
        }
        w.write_all(&[ndims as u8])?;
        for &dim in &self.shape_dims {
            w.write_all(&dim.to_le_bytes())?;
        }
        w.write_all(&self.num_groups.to_le_bytes())?;
        for &mode in &self.group_modes {
            w.write_all(&[mode as u8])?;
        }
        for fm in &self.group_models {
            fm.write_to(w)?;
        }
        Ok(())
    }

    /// Reads and strictly validates an `RvqModel` from `r`.
    pub fn read_from(
        r: &mut impl Read,
        vocab_size: u32,
        prob_bits: u8,
        total_tokens: u64,
        block_tokens: u32,
    ) -> Result<Self, TokpackError> {
        if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&prob_bits) {
            return Err(TokpackError::InvalidModel(format!(
                "prob_bits {prob_bits} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}"
            )));
        }
        if vocab_size > MAX_VOCAB_SIZE {
            return Err(TokpackError::InvalidModel(format!(
                "vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}"
            )));
        }

        let mut ndims_buf = [0u8; 1];
        r.read_exact(&mut ndims_buf)?;
        let ndims = ndims_buf[0] as usize;
        if ndims != 2 && ndims != 3 {
            return Err(TokpackError::InvalidModel(format!(
                "multimodal ndims must be 2 or 3, got {ndims}"
            )));
        }

        let mut shape_dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            shape_dims.push(u64::from_le_bytes(b));
        }

        let frame_stride = validate_shape(&shape_dims, total_tokens, block_tokens)?;

        let mut ng_buf = [0u8; 2];
        r.read_exact(&mut ng_buf)?;
        let num_groups = u16::from_le_bytes(ng_buf);
        if num_groups == 0 || (num_groups as usize) > MAX_RVQ_GROUPS {
            return Err(TokpackError::InvalidModel(format!(
                "num_groups {num_groups} outside 1..={MAX_RVQ_GROUPS}"
            )));
        }
        if (num_groups as u64) > frame_stride {
            return Err(TokpackError::InvalidModel(format!(
                "num_groups {num_groups} exceeds frame_stride {frame_stride}"
            )));
        }
        if ndims == 3 && num_groups != 1 {
            return Err(TokpackError::InvalidModel(format!(
                "3D video shape requires num_groups=1, got {num_groups}"
            )));
        }

        let max_ev_vocab = u64::from(vocab_size) + u64::from(NUM_RLE_SYMS) + 1;
        if u64::from(num_groups).saturating_mul(max_ev_vocab) > MAX_RVQ_TOTAL_MODEL_SYMBOLS {
            return Err(TokpackError::InvalidModel(format!(
                "aggregate RVQ model symbols ({num_groups} * {max_ev_vocab}) exceed maximum {MAX_RVQ_TOTAL_MODEL_SYMBOLS}"
            )));
        }

        let ng = num_groups as usize;
        let mut mode_bytes = vec![0u8; ng];
        r.read_exact(&mut mode_bytes)?;
        let mut group_modes = Vec::with_capacity(ng);
        for b in mode_bytes {
            group_modes.push(RvqGroupMode::try_from(b)?);
        }

        let mut group_models = Vec::with_capacity(ng);
        let mut group_tables = Vec::with_capacity(ng);
        for &mode in &group_modes {
            let ev_vocab = match mode {
                RvqGroupMode::Literal => vocab_size,
                RvqGroupMode::TemporalRepeatRle => {
                    let v = vocab_size.checked_add(NUM_RLE_SYMS).ok_or_else(|| {
                        TokpackError::InvalidModel("ev_vocab overflows u32".to_string())
                    })?;
                    if v > MAX_VOCAB_SIZE {
                        return Err(TokpackError::InvalidModel(format!(
                            "ev_vocab {v} exceeds maximum {MAX_VOCAB_SIZE}"
                        )));
                    }
                    v
                }
            };
            let fm = FreqModel::read_from(r, ev_vocab, prob_bits)?;
            let is_nonempty = fm.cdfs.last().copied() == Some(fm.scale());
            if total_tokens > 0 && !is_nonempty {
                return Err(TokpackError::InvalidModel(
                    "non-empty multimodal shard cannot use empty group FreqModel".to_string(),
                ));
            }
            let table = if is_nonempty {
                Some(DecodeTable::from_model(&fm)?)
            } else {
                None
            };
            group_models.push(fm);
            group_tables.push(table);
        }

        Ok(Self {
            shape_dims,
            frame_stride,
            prob_bits,
            vocab_size,
            vocab_bits: vocab_bits(vocab_size),
            num_groups,
            group_modes,
            group_models,
            group_tables,
        })
    }

    /// Validates structural invariants of this `RvqModel`.
    pub fn validate(&self) -> Result<(), TokpackError> {
        let ng = self.num_groups as usize;
        if ng == 0 || ng > MAX_RVQ_GROUPS {
            return Err(TokpackError::InvalidModel(format!(
                "num_groups {ng} outside 1..={MAX_RVQ_GROUPS}"
            )));
        }
        if self.frame_stride == 0 || (self.num_groups as u64) > self.frame_stride {
            return Err(TokpackError::InvalidModel(format!(
                "invalid frame_stride {} for num_groups {}",
                self.frame_stride, self.num_groups
            )));
        }
        if self.group_modes.len() != ng
            || self.group_models.len() != ng
            || self.group_tables.len() != ng
        {
            return Err(TokpackError::InvalidModel(format!(
                "group vector length mismatch for num_groups={ng}: modes={}, models={}, tables={}",
                self.group_modes.len(),
                self.group_models.len(),
                self.group_tables.len()
            )));
        }
        if self.vocab_bits != vocab_bits(self.vocab_size) {
            return Err(TokpackError::InvalidModel(format!(
                "vocab_bits {} does not match vocab_size {}",
                self.vocab_bits, self.vocab_size
            )));
        }
        for g in 0..ng {
            let ev_vocab = match self.group_modes[g] {
                RvqGroupMode::Literal => self.vocab_size as usize,
                RvqGroupMode::TemporalRepeatRle => self.vocab_size as usize + NUM_RLE_SYMS as usize,
            };
            let fm = &self.group_models[g];
            let expected_freqs = ev_vocab + 1;
            if fm.freqs.len() != expected_freqs || fm.cdfs.len() != expected_freqs + 1 {
                return Err(TokpackError::InvalidModel(format!(
                    "group {g} FreqModel table length mismatch: freqs={} (expected {expected_freqs}), cdfs={} (expected {})",
                    fm.freqs.len(),
                    fm.cdfs.len(),
                    expected_freqs + 1
                )));
            }
        }
        Ok(())
    }

    /// Encodes one block of `F = tokens.len() / frame_stride` row-major frames.
    pub fn encode_block(&self, tokens: &[u32]) -> Result<Vec<u8>, TokpackError> {
        self.validate()?;
        let fs = self.frame_stride as usize;
        if fs == 0 || tokens.len() % fs != 0 {
            return Err(TokpackError::CorruptBlock(0));
        }
        let f = tokens.len() / fs;
        let ng = self.num_groups as usize;
        let vb = self.vocab_bits;
        let mut out = Vec::new();

        for g in 0..ng {
            let mode = self.group_modes[g];
            let fm = &self.group_models[g];
            let escape_sym = fm.escape_sym();
            let mut events: Vec<u32> = Vec::with_capacity((f * fs) / ng + f);
            let mut bw = BitWriter::new();

            for s in (g..fs).step_by(ng) {
                match mode {
                    RvqGroupMode::Literal => {
                        for t in 0..f {
                            let tok = tokens[t * fs + s];
                            if tok >= self.vocab_size {
                                return Err(TokpackError::InvalidModel(format!(
                                    "token {tok} out of bounds for vocab_size {}",
                                    self.vocab_size
                                )));
                            }
                            if fm.freqs[tok as usize] > 0 {
                                events.push(tok);
                            } else {
                                events.push(escape_sym);
                                if vb > 0 {
                                    bw.write_bits(tok, vb);
                                }
                            }
                        }
                    }
                    RvqGroupMode::TemporalRepeatRle => {
                        if f == 0 {
                            continue;
                        }
                        let first = tokens[s];
                        if first >= self.vocab_size {
                            return Err(TokpackError::InvalidModel(format!(
                                "token {first} out of bounds for vocab_size {}",
                                self.vocab_size
                            )));
                        }
                        if fm.freqs[first as usize] > 0 {
                            events.push(first);
                        } else {
                            events.push(escape_sym);
                            if vb > 0 {
                                bw.write_bits(first, vb);
                            }
                        }
                        let mut prev = first;
                        let mut t = 1usize;
                        while t < f {
                            let tok = tokens[t * fs + s];
                            if tok >= self.vocab_size {
                                return Err(TokpackError::InvalidModel(format!(
                                    "token {tok} out of bounds for vocab_size {}",
                                    self.vocab_size
                                )));
                            }
                            if tok == prev {
                                let mut run: u32 = 1;
                                while t + (run as usize) < f
                                    && tokens[(t + run as usize) * fs + s] == prev
                                {
                                    run += 1;
                                }
                                let mut rem = run;
                                while rem > 0 {
                                    let chunk = rem.min(MAX_RLE_RUN);
                                    let (code, eb, extra) = encode_rle_run(chunk);
                                    events.push(self.vocab_size + code);
                                    if eb > 0 {
                                        bw.write_bits(extra, eb);
                                    }
                                    rem -= chunk;
                                }
                                t += run as usize;
                            } else {
                                if fm.freqs[tok as usize] > 0 {
                                    events.push(tok);
                                } else {
                                    events.push(escape_sym);
                                    if vb > 0 {
                                        bw.write_bits(tok, vb);
                                    }
                                }
                                prev = tok;
                                t += 1;
                            }
                        }
                    }
                }
            }

            let num_events = u32::try_from(events.len()).map_err(|_| {
                TokpackError::InvalidModel("event count exceeds u32::MAX".to_string())
            })?;
            let rans_bytes = encode_events_rans(&events, fm)?;
            let extra_bytes = bw.finish();
            let rans_len = u32::try_from(rans_bytes.len()).map_err(|_| {
                TokpackError::InvalidModel("rans payload exceeds u32::MAX".to_string())
            })?;
            let extra_len = u32::try_from(extra_bytes.len()).map_err(|_| {
                TokpackError::InvalidModel("extra_bits payload exceeds u32::MAX".to_string())
            })?;

            out.extend_from_slice(&num_events.to_le_bytes());
            out.extend_from_slice(&rans_len.to_le_bytes());
            out.extend_from_slice(&extra_len.to_le_bytes());
            out.extend_from_slice(&rans_bytes);
            out.extend_from_slice(&extra_bytes);
        }

        Ok(out)
    }

    /// Decodes one block of `num_tokens` row-major tokens into `out` as `u32`.
    pub fn decode_block_u32(
        &self,
        data: &[u8],
        num_tokens: usize,
        out: &mut [u32],
    ) -> Result<(), TokpackError> {
        self.validate()?;
        let fs = self.frame_stride as usize;
        if out.len() != num_tokens
            || num_tokens > crate::format::MAX_BLOCK_TOKENS as usize
            || fs == 0
            || num_tokens % fs != 0
        {
            return Err(TokpackError::CorruptBlock(0));
        }
        let f = num_tokens / fs;
        let ng = self.num_groups as usize;
        let vb = self.vocab_bits;
        let mut pos = 0usize;
        let mut events = Vec::new();

        for g in 0..ng {
            if pos + 12 > data.len() {
                return Err(TokpackError::CorruptBlock(0));
            }
            let num_events = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let rans_len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let extra_len =
                u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap()) as usize;
            pos += 12;

            let rans_end = pos
                .checked_add(rans_len)
                .ok_or(TokpackError::CorruptBlock(0))?;
            let extra_end = rans_end
                .checked_add(extra_len)
                .ok_or(TokpackError::CorruptBlock(0))?;
            if extra_end > data.len() {
                return Err(TokpackError::CorruptBlock(0));
            }
            let rans_slice = &data[pos..rans_end];
            let extra_slice = &data[rans_end..extra_end];
            pos = extra_end;

            let table = self.group_tables[g]
                .as_ref()
                .ok_or(TokpackError::CorruptBlock(0))?;
            let mode = self.group_modes[g];
            let escape_sym = match mode {
                RvqGroupMode::Literal => self.vocab_size,
                RvqGroupMode::TemporalRepeatRle => self.vocab_size + NUM_RLE_SYMS,
            };

            let num_streams = (fs - 1 - g) / ng + 1;
            let max_events = f
                .checked_mul(num_streams)
                .ok_or(TokpackError::CorruptBlock(0))?;
            if num_events > max_events {
                return Err(TokpackError::CorruptBlock(0));
            }

            decode_events_rans(rans_slice, num_events, table, &mut events)?;
            let mut br = BitReader::new(extra_slice);
            let mut ev_idx = 0usize;

            for s in (g..fs).step_by(ng) {
                match mode {
                    RvqGroupMode::Literal => {
                        for t in 0..f {
                            if ev_idx >= events.len() {
                                return Err(TokpackError::CorruptBlock(0));
                            }
                            let ev = events[ev_idx];
                            ev_idx += 1;
                            let tok = if ev == escape_sym {
                                if vb > 0 {
                                    br.read_bits(vb)?
                                } else {
                                    0
                                }
                            } else {
                                ev
                            };
                            if tok >= self.vocab_size {
                                return Err(TokpackError::CorruptBlock(0));
                            }
                            out[t * fs + s] = tok;
                        }
                    }
                    RvqGroupMode::TemporalRepeatRle => {
                        let mut t = 0usize;
                        let mut prev: Option<u32> = None;
                        while t < f {
                            if ev_idx >= events.len() {
                                return Err(TokpackError::CorruptBlock(0));
                            }
                            let ev = events[ev_idx];
                            ev_idx += 1;
                            if ev < self.vocab_size {
                                out[t * fs + s] = ev;
                                prev = Some(ev);
                                t += 1;
                            } else if ev == escape_sym {
                                let tok = if vb > 0 { br.read_bits(vb)? } else { 0 };
                                if tok >= self.vocab_size {
                                    return Err(TokpackError::CorruptBlock(0));
                                }
                                out[t * fs + s] = tok;
                                prev = Some(tok);
                                t += 1;
                            } else {
                                let p = prev.ok_or(TokpackError::CorruptBlock(0))?;
                                let code = ev - self.vocab_size;
                                let run_len = decode_rle_run(code, &mut br)? as usize;
                                if run_len == 0 || t + run_len > f {
                                    return Err(TokpackError::CorruptBlock(0));
                                }
                                for k in 0..run_len {
                                    out[(t + k) * fs + s] = p;
                                }
                                t += run_len;
                            }
                        }
                    }
                }
            }

            if ev_idx != events.len() {
                return Err(TokpackError::CorruptBlock(0));
            }
            br.finish()?;
        }

        if pos != data.len() {
            return Err(TokpackError::CorruptBlock(0));
        }

        Ok(())
    }

    /// Decodes one block of `num_tokens` row-major tokens into `out` as `u16`.
    pub fn decode_block_u16(
        &self,
        data: &[u8],
        num_tokens: usize,
        out: &mut [u16],
    ) -> Result<(), TokpackError> {
        if out.len() != num_tokens {
            return Err(TokpackError::CorruptBlock(0));
        }
        self.validate()?;
        if num_tokens > crate::format::MAX_BLOCK_TOKENS as usize {
            return Err(TokpackError::CorruptBlock(0));
        }
        if self.vocab_size > 65_536 {
            return Err(TokpackError::InvalidModel(format!(
                "vocab_size {} exceeds U16 maximum 65536",
                self.vocab_size
            )));
        }
        let mut tmp = vec![0u32; num_tokens];
        self.decode_block_u32(data, num_tokens, &mut tmp)?;
        for (dst, src) in out.iter_mut().zip(tmp) {
            *dst = src as u16;
        }
        Ok(())
    }
}

/// Encodes `events` with 4-way interleaved 32-bit rANS (no escape header; escapes live in `extra_bits`).
fn encode_events_rans(events: &[u32], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
    let prob_bits = model.prob_bits;
    let scale = 1u32 << prob_bits;
    let renorm_base = u64::from(RANS_L >> prob_bits) << 16;

    let mut states = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(events.len());

    for (i, &sym_u32) in events.iter().enumerate().rev() {
        let sym = sym_u32 as usize;
        let freq = *model.freqs.get(sym).ok_or_else(|| {
            TokpackError::InvalidModel(format!("event {sym} out of bounds for FreqModel"))
        })?;
        let cdf = model.cdfs[sym];
        if freq == 0 || freq > scale || cdf > scale - freq {
            return Err(TokpackError::InvalidModel(format!(
                "event {sym} has zero/invalid freq={freq}, cdf={cdf}"
            )));
        }

        let lane = i & 3;
        let mut x = states[lane];
        let x_max = renorm_base * u64::from(freq);
        while u64::from(x) >= x_max {
            words_rev.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        states[lane] = ((x / freq) << prob_bits) + cdf + (x % freq);
    }

    let mut out = Vec::with_capacity(16 + words_rev.len() * 2);
    for &s in &states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// Decodes `num_events` symbols from a headerless 4-way interleaved 32-bit rANS payload.
fn decode_events_rans(
    data: &[u8],
    num_events: usize,
    table: &DecodeTable,
    out: &mut Vec<u32>,
) -> Result<(), TokpackError> {
    if data.len() < 16 {
        return Err(TokpackError::CorruptBlock(0));
    }
    let words_bytes = &data[16..];
    if words_bytes.len() & 1 != 0 {
        return Err(TokpackError::CorruptBlock(0));
    }

    let mut states = [
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        u32::from_le_bytes(data[4..8].try_into().unwrap()),
        u32::from_le_bytes(data[8..12].try_into().unwrap()),
        u32::from_le_bytes(data[12..16].try_into().unwrap()),
    ];
    if states[0] < RANS_L || states[1] < RANS_L || states[2] < RANS_L || states[3] < RANS_L {
        return Err(TokpackError::CorruptBlock(0));
    }

    let prob_bits = table.prob_bits();
    let mask = (1usize << prob_bits) - 1;
    let slots = table.slots();
    let mut word_pos = 0usize;

    out.clear();
    out.try_reserve_exact(num_events)
        .map_err(|_| TokpackError::CorruptBlock(0))?;

    for i in 0..num_events {
        let lane = i & 3;
        let mut s = states[lane];
        let d = slots[(s as usize) & mask];
        s = u32::from(d.freq) * (s >> prob_bits) + u32::from(d.off);
        if s < RANS_L {
            if word_pos + 2 > words_bytes.len() {
                return Err(TokpackError::CorruptBlock(0));
            }
            let w = u16::from_le_bytes([words_bytes[word_pos], words_bytes[word_pos + 1]]);
            word_pos += 2;
            s = (s << 16) | u32::from(w);
        }
        states[lane] = s;
        out.push(d.sym);
    }

    if word_pos != words_bytes.len() || states != [RANS_L; 4] {
        return Err(TokpackError::CorruptBlock(0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rle_bucket_roundtrip() {
        for run in 1..=MAX_RLE_RUN {
            let (code, eb, extra) = encode_rle_run(run);
            let mut bw = BitWriter::new();
            if eb > 0 {
                bw.write_bits(extra, eb);
            }
            let bytes = bw.finish();
            let mut br = BitReader::new(&bytes);
            let decoded = decode_rle_run(code, &mut br).unwrap();
            br.finish().unwrap();
            assert_eq!(decoded, run, "run={run} code={code} eb={eb}");
        }
    }

    #[test]
    fn test_vocab_bits() {
        assert_eq!(vocab_bits(0), 0);
        assert_eq!(vocab_bits(1), 0);
        assert_eq!(vocab_bits(2), 1);
        assert_eq!(vocab_bits(2048), 11);
        assert_eq!(vocab_bits(2049), 12);
        assert_eq!(vocab_bits(16384), 14);
        assert_eq!(vocab_bits(65536), 16);
    }

    #[test]
    fn test_rvq_model_roundtrip_audio_and_video() {
        // 2D audio RVQ [128, 8]
        let shape = [128u64, 8];
        let mut tokens = Vec::with_capacity(128 * 8);
        for t in 0..128u32 {
            for q in 0..8u32 {
                if q < 2 {
                    // Persistent semantic codebooks
                    tokens.push(((t / 8) * 3 + q) % 64);
                } else {
                    // Noisy acoustic residuals
                    tokens.push((t.wrapping_mul(37).wrapping_add(q * 131)) % 2048);
                }
            }
        }
        let model = RvqModel::train(&tokens, &shape, 2048, V3_PROB_BITS, 64 * 8).unwrap();
        assert_eq!(model.num_groups, 8);
        assert_eq!(model.group_modes[0], RvqGroupMode::TemporalRepeatRle);
        assert_eq!(model.group_modes[1], RvqGroupMode::TemporalRepeatRle);
        assert_eq!(model.group_modes[7], RvqGroupMode::Literal);

        let mut model_bytes = Vec::new();
        model.write_to(&mut model_bytes).unwrap();
        let parsed = RvqModel::read_from(
            &mut std::io::Cursor::new(&model_bytes),
            2048,
            V3_PROB_BITS,
            128 * 8,
            64 * 8,
        )
        .unwrap();

        let blk0 = model.encode_block(&tokens[..64 * 8]).unwrap();
        let mut dec0 = vec![0u32; 64 * 8];
        parsed.decode_block_u32(&blk0, 64 * 8, &mut dec0).unwrap();
        assert_eq!(dec0, &tokens[..64 * 8]);

        // 3D video VQ [16, 4, 4] with high vocab
        let vshape = [16u64, 4, 4];
        let mut vtokens = Vec::with_capacity(16 * 16);
        for t in 0..16u32 {
            for p in 0..16u32 {
                if p < 12 {
                    vtokens.push(p * 100);
                } else {
                    vtokens.push((t * 1009 + p * 31) % 16384);
                }
            }
        }
        let vmodel = RvqModel::train(&vtokens, &vshape, 16384, V3_PROB_BITS, 8 * 16).unwrap();
        assert_eq!(vmodel.num_groups, 1);
        assert_eq!(vmodel.group_modes[0], RvqGroupMode::TemporalRepeatRle);
        let vblk = vmodel.encode_block(&vtokens[..8 * 16]).unwrap();
        let mut vdec = vec![0u32; 8 * 16];
        vmodel.decode_block_u32(&vblk, 8 * 16, &mut vdec).unwrap();
        assert_eq!(vdec, &vtokens[..8 * 16]);
    }

    #[test]
    fn test_corrupt_num_events_rejected_without_oom() {
        let shape = [16u64, 4];
        let tokens: Vec<u32> = (0..(16 * 4)).map(|i| (i % 16) as u32).collect();
        let model = RvqModel::train(&tokens, &shape, 64, V3_PROB_BITS, 8 * 4).unwrap();
        let mut blk = model.encode_block(&tokens[..8 * 4]).unwrap();
        // Overwrite group 0's num_events with u32::MAX.
        blk[0..4].copy_from_slice(&u32::MAX.to_le_bytes());

        let mut out = vec![0u32; 8 * 4];
        let err = model.decode_block_u32(&blk, 8 * 4, &mut out).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(_)), "got {err:?}");
    }

    #[test]
    fn test_decode_block_u16_rejects_mismatched_out_len() {
        let shape = [16u64, 4];
        let tokens: Vec<u32> = (0..(16 * 4)).map(|i| (i % 16) as u32).collect();
        let num_tokens = 8 * 4;
        let model = RvqModel::train(&tokens, &shape, 64, V3_PROB_BITS, num_tokens as u32).unwrap();
        let blk = model.encode_block(&tokens[..num_tokens]).unwrap();

        let mut short = vec![0u16; num_tokens - 1];
        assert!(matches!(
            model.decode_block_u16(&blk, num_tokens, &mut short),
            Err(TokpackError::CorruptBlock(_))
        ));

        let mut long = vec![0u16; num_tokens + 1];
        assert!(matches!(
            model.decode_block_u16(&blk, num_tokens, &mut long),
            Err(TokpackError::CorruptBlock(_))
        ));
    }

    #[test]
    fn test_hostile_aggregate_model_symbols_rejected() {
        let mut raw = Vec::new();
        raw.push(2u8); // ndims = 2
        raw.extend_from_slice(&1u64.to_le_bytes()); // T = 1
        raw.extend_from_slice(&32u64.to_le_bytes()); // Q = 32
        raw.extend_from_slice(&32u16.to_le_bytes()); // num_groups = 32
        raw.extend_from_slice(&[0u8; 32]); // group_modes

        let err = RvqModel::read_from(
            &mut std::io::Cursor::new(&raw),
            1 << 20,
            V3_PROB_BITS,
            32,
            32,
        )
        .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let train_err =
            RvqModel::train(&[0u32; 32], &[1, 32], 1 << 20, V3_PROB_BITS, 32).unwrap_err();
        assert!(
            matches!(train_err, TokpackError::InvalidModel(_)),
            "got {train_err:?}"
        );
    }

    #[test]
    fn test_malformed_rvq_model_fails_validate_without_panic() {
        let shape = [16u64, 4];
        let tokens: Vec<u32> = (0..(16 * 4)).map(|i| (i % 16) as u32).collect();
        let mut model = RvqModel::train(&tokens, &shape, 64, V3_PROB_BITS, 8 * 4).unwrap();
        let blk = model.encode_block(&tokens[..8 * 4]).unwrap();

        let mut cleared_cdfs = model.clone();
        cleared_cdfs.group_models[0].cdfs.clear();
        let enc_err = cleared_cdfs.encode_block(&tokens[..8 * 4]).unwrap_err();
        assert!(
            matches!(enc_err, TokpackError::InvalidModel(_)),
            "got {enc_err:?}"
        );

        model.group_modes.pop();
        model.group_tables.pop();

        let mut out = vec![0u32; 8 * 4];
        let err = model.decode_block_u32(&blk, 8 * 4, &mut out).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
    }
}
