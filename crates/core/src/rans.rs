use crate::{FreqModel, TokpackError, MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS};

/// Lower bound of the 32-bit rANS normalized state interval `[RANS_L, u32::MAX]`.
const RANS_L: u32 = 1 << 16;

mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

trait RansToken: Copy + private::Sealed {
    const BYTE_SIZE: usize;
    const MAX_VOCAB: u32;
    fn to_u32(self) -> u32;
    fn from_sym(val: u32) -> Self;
    fn push_le(val: u32, out: &mut Vec<u8>);
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokpackError>;
}

impl RansToken for u16 {
    const BYTE_SIZE: usize = 2;
    const MAX_VOCAB: u32 = 65_536;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }

    #[inline(always)]
    fn from_sym(val: u32) -> Self {
        debug_assert!(val < Self::MAX_VOCAB);
        val as u16
    }

    #[inline(always)]
    fn push_le(val: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&(val as u16).to_le_bytes());
    }

    #[inline(always)]
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokpackError> {
        let p = *pos;
        if p + 2 > bytes.len() {
            return Err(corrupt_block());
        }
        let val = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
        *pos = p + 2;
        Ok(val)
    }
}

impl RansToken for u32 {
    const BYTE_SIZE: usize = 4;
    const MAX_VOCAB: u32 = MAX_VOCAB_SIZE;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }

    #[inline(always)]
    fn from_sym(val: u32) -> Self {
        val
    }

    #[inline(always)]
    fn push_le(val: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokpackError> {
        let p = *pos;
        if p + 4 > bytes.len() {
            return Err(corrupt_block());
        }
        let val = u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
        *pos = p + 4;
        Ok(val)
    }
}

/// Pre-validated single-lookup rANS decode slot (`8` bytes, L2-resident at `prob_bits <= 14`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlot {
    pub sym: u32,
    pub freq: u16,
    pub off: u16,
}

/// Immutable single-lookup rANS decode table constructed and validated once per shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeTable {
    slots: Box<[DecodeSlot]>,
    prob_bits: u8,
    vocab_size: u32,
    has_escape: bool,
}

impl DecodeTable {
    /// Builds and validates a `DecodeTable` from a non-empty [`FreqModel`].
    pub fn from_model(model: &FreqModel) -> Result<Self, TokpackError> {
        validate_model_shape(model, MAX_VOCAB_SIZE, true)?;

        let scale = 1u32 << model.prob_bits;
        let scale_usize = scale as usize;
        let vocab_size = model.vocab_size;

        let mut slots = Vec::with_capacity(scale_usize);
        for (slot_idx, &sym) in model.cum2sym.iter().enumerate() {
            if sym > vocab_size {
                return Err(invalid_model_slot());
            }
            let sym_idx = sym as usize;
            let freq = model.freqs[sym_idx];
            let cdf = model.cdfs[sym_idx];
            let slot_u32 = slot_idx as u32;
            let off = slot_u32.wrapping_sub(cdf);
            if freq == 0 || freq > scale || cdf > slot_u32 || off >= freq {
                return Err(invalid_model_slot());
            }
            slots.push(DecodeSlot {
                sym,
                freq: freq as u16,
                off: off as u16,
            });
        }

        let has_escape = model.freqs[vocab_size as usize] > 0;
        Ok(Self {
            slots: slots.into_boxed_slice(),
            prob_bits: model.prob_bits,
            vocab_size,
            has_escape,
        })
    }

    /// Returns the quantization bit precision (`log2(slots.len())`).
    #[inline]
    pub fn prob_bits(&self) -> u8 {
        self.prob_bits
    }

    /// Returns the pre-validated single-lookup decode slots.
    #[inline]
    pub fn slots(&self) -> &[DecodeSlot] {
        &self.slots
    }
}

/// Encodes a block of `u16` tokens using 4-way interleaved 32-bit rANS.
pub fn encode_block_u16(tokens: &[u16], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
    encode_block(tokens, model)
}

/// Decodes `num_tokens` `u16` tokens from a 4-way interleaved 32-bit rANS block into `out`.
pub fn decode_block_u16(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [u16],
) -> Result<(), TokpackError> {
    decode_block(data, num_tokens, model, out)
}

/// Decodes `num_tokens` `u16` tokens using a pre-validated [`DecodeTable`].
pub fn decode_block_u16_fast(
    data: &[u8],
    num_tokens: usize,
    table: &DecodeTable,
    out: &mut [u16],
) -> Result<(), TokpackError> {
    decode_block_fast(data, num_tokens, table, out)
}

/// Encodes a block of `u32` tokens using 4-way interleaved 32-bit rANS.
pub fn encode_block_u32(tokens: &[u32], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
    encode_block(tokens, model)
}

/// Decodes `num_tokens` `u32` tokens from a 4-way interleaved 32-bit rANS block into `out`.
pub fn decode_block_u32(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [u32],
) -> Result<(), TokpackError> {
    decode_block(data, num_tokens, model, out)
}

/// Decodes `num_tokens` `u32` tokens using a pre-validated [`DecodeTable`].
pub fn decode_block_u32_fast(
    data: &[u8],
    num_tokens: usize,
    table: &DecodeTable,
    out: &mut [u32],
) -> Result<(), TokpackError> {
    decode_block_fast(data, num_tokens, table, out)
}

#[cold]
#[inline(never)]
fn corrupt_block() -> TokpackError {
    TokpackError::CorruptBlock(0)
}

#[cold]
#[inline(never)]
fn invalid_model(msg: impl Into<String>) -> TokpackError {
    TokpackError::InvalidModel(msg.into())
}

#[cold]
#[inline(never)]
fn invalid_model_slot() -> TokpackError {
    TokpackError::InvalidModel("invalid cum2sym/freqs/cdfs entry in frequency model".to_string())
}

fn validate_model_shape(
    model: &FreqModel,
    max_vocab: u32,
    require_nonempty: bool,
) -> Result<(), TokpackError> {
    if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&model.prob_bits) {
        return Err(invalid_model(format!(
            "prob_bits {} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}",
            model.prob_bits
        )));
    }
    if model.vocab_size > max_vocab {
        return Err(invalid_model(format!(
            "vocab_size {} exceeds maximum {max_vocab}",
            model.vocab_size
        )));
    }
    let freqs_len = model.vocab_size as usize + 1;
    if model.freqs.len() != freqs_len {
        return Err(invalid_model(format!(
            "freqs length {} does not match vocab_size + 1 ({freqs_len})",
            model.freqs.len()
        )));
    }
    if model.cdfs.len() != freqs_len + 1 {
        return Err(invalid_model(format!(
            "cdfs length {} does not match vocab_size + 2 ({})",
            model.cdfs.len(),
            freqs_len + 1
        )));
    }
    let scale = 1u32 << model.prob_bits;
    if model.cum2sym.len() != scale as usize {
        return Err(invalid_model(format!(
            "cum2sym length {} does not match scale {scale}",
            model.cum2sym.len()
        )));
    }
    if model.cdfs[0] != 0 {
        return Err(invalid_model(format!(
            "cdfs[0] must be 0, got {}",
            model.cdfs[0]
        )));
    }
    if require_nonempty && model.cdfs[freqs_len] != scale {
        return Err(invalid_model(format!(
            "frequency total {} does not match scale {scale}",
            model.cdfs[freqs_len]
        )));
    }
    Ok(())
}

fn validate_model<T: RansToken>(
    model: &FreqModel,
    require_nonempty: bool,
) -> Result<(), TokpackError> {
    validate_model_shape(model, T::MAX_VOCAB, require_nonempty)
}

fn encode_block<T: RansToken>(tokens: &[T], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
    validate_model::<T>(model, !tokens.is_empty())?;
    if tokens.is_empty() {
        return Ok(Vec::new());
    }

    let prob_bits = model.prob_bits;
    let scale = 1u32 << prob_bits;
    let vocab_size = model.vocab_size;
    let escape_sym = model.escape_sym() as usize;
    let escape_freq = model.freqs[escape_sym];
    let renorm_base = u64::from(RANS_L >> prob_bits) << 16;

    let mut states = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(tokens.len());
    let mut escapes_rev: Vec<u32> = Vec::new();

    for (i, &raw_tok) in tokens.iter().enumerate().rev() {
        let tok = raw_tok.to_u32();
        if tok >= vocab_size {
            return Err(invalid_model(format!(
                "token {tok} out of bounds for vocab_size {vocab_size}"
            )));
        }
        let tok_idx = tok as usize;
        let sym = if model.freqs[tok_idx] > 0 {
            tok_idx
        } else {
            if escape_freq == 0 {
                return Err(invalid_model(format!(
                    "token {tok} has zero frequency and model has no escape symbol"
                )));
            }
            escapes_rev.push(tok);
            escape_sym
        };

        let freq = model.freqs[sym];
        let cdf = model.cdfs[sym];
        if freq > scale || cdf > scale - freq {
            return Err(invalid_model(format!(
                "symbol {sym} has invalid freq={freq}, cdf={cdf} for scale={scale}"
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

    let num_escapes = u32::try_from(escapes_rev.len())
        .map_err(|_| invalid_model("escape count exceeds u32::MAX"))?;
    let total_bytes = 4 + escapes_rev.len() * T::BYTE_SIZE + 16 + words_rev.len() * 2;
    let mut out = Vec::with_capacity(total_bytes);

    out.extend_from_slice(&num_escapes.to_le_bytes());
    for &tok in escapes_rev.iter().rev() {
        T::push_le(tok, &mut out);
    }
    for &s in &states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }

    Ok(out)
}

struct ParsedBlock<'a> {
    states: [u32; 4],
    escapes_bytes: &'a [u8],
    words_bytes: &'a [u8],
}

#[inline(always)]
fn parse_block_header<T: RansToken>(
    data: &[u8],
    num_tokens: usize,
    has_escape: bool,
) -> Result<ParsedBlock<'_>, TokpackError> {
    if data.len() < 4 {
        return Err(corrupt_block());
    }
    let num_escapes = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if num_escapes > num_tokens {
        return Err(corrupt_block());
    }
    if !has_escape && num_escapes != 0 {
        return Err(corrupt_block());
    }
    let escape_bytes = num_escapes
        .checked_mul(T::BYTE_SIZE)
        .ok_or_else(corrupt_block)?;
    let states_start = 4usize.checked_add(escape_bytes).ok_or_else(corrupt_block)?;
    let header_end = states_start.checked_add(16).ok_or_else(corrupt_block)?;
    if data.len() < header_end {
        return Err(corrupt_block());
    }

    let escapes_bytes = &data[4..states_start];
    let states_bytes = &data[states_start..header_end];
    let words_bytes = &data[header_end..];
    if words_bytes.len() & 1 != 0 {
        return Err(corrupt_block());
    }

    let states = [
        u32::from_le_bytes([
            states_bytes[0],
            states_bytes[1],
            states_bytes[2],
            states_bytes[3],
        ]),
        u32::from_le_bytes([
            states_bytes[4],
            states_bytes[5],
            states_bytes[6],
            states_bytes[7],
        ]),
        u32::from_le_bytes([
            states_bytes[8],
            states_bytes[9],
            states_bytes[10],
            states_bytes[11],
        ]),
        u32::from_le_bytes([
            states_bytes[12],
            states_bytes[13],
            states_bytes[14],
            states_bytes[15],
        ]),
    ];
    if states[0] < RANS_L || states[1] < RANS_L || states[2] < RANS_L || states[3] < RANS_L {
        return Err(corrupt_block());
    }

    Ok(ParsedBlock {
        states,
        escapes_bytes,
        words_bytes,
    })
}

fn decode_block<T: RansToken>(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [T],
) -> Result<(), TokpackError> {
    if out.len() != num_tokens {
        return Err(corrupt_block());
    }
    validate_model::<T>(model, num_tokens > 0)?;
    if num_tokens == 0 {
        return if data.is_empty() {
            Ok(())
        } else {
            Err(corrupt_block())
        };
    }

    let has_escape = model.freqs[model.escape_sym() as usize] > 0;
    let parsed = parse_block_header::<T>(data, num_tokens, has_escape)?;

    if has_escape {
        decode_lanes::<T, true>(
            model,
            parsed.states,
            parsed.escapes_bytes,
            parsed.words_bytes,
            out,
        )
    } else {
        decode_lanes::<T, false>(
            model,
            parsed.states,
            parsed.escapes_bytes,
            parsed.words_bytes,
            out,
        )
    }
}

fn decode_block_fast<T: RansToken>(
    data: &[u8],
    num_tokens: usize,
    table: &DecodeTable,
    out: &mut [T],
) -> Result<(), TokpackError> {
    if out.len() != num_tokens {
        return Err(corrupt_block());
    }
    if table.vocab_size > T::MAX_VOCAB {
        return Err(invalid_model(format!(
            "vocab_size {} exceeds maximum {}",
            table.vocab_size,
            T::MAX_VOCAB
        )));
    }
    if num_tokens == 0 {
        return if data.is_empty() {
            Ok(())
        } else {
            Err(corrupt_block())
        };
    }

    let parsed = parse_block_header::<T>(data, num_tokens, table.has_escape)?;

    if table.has_escape {
        decode_lanes_fast::<T, true>(
            table,
            parsed.states,
            parsed.escapes_bytes,
            parsed.words_bytes,
            out,
        )
    } else {
        decode_lanes_fast::<T, false>(
            table,
            parsed.states,
            parsed.escapes_bytes,
            parsed.words_bytes,
            out,
        )
    }
}

#[inline(always)]
fn read_word(words_bytes: &[u8], word_pos: &mut usize) -> Result<u16, TokpackError> {
    let pos = *word_pos;
    if pos + 2 > words_bytes.len() {
        return Err(corrupt_block());
    }
    let w = u16::from_le_bytes([words_bytes[pos], words_bytes[pos + 1]]);
    *word_pos = pos + 2;
    Ok(w)
}

#[inline(always)]
fn resolve_token<T: RansToken, const HAS_ESCAPE: bool>(
    sym: usize,
    escape_sym: usize,
    vocab_size: u32,
    escapes_bytes: &[u8],
    esc_pos: &mut usize,
) -> Result<T, TokpackError> {
    if HAS_ESCAPE && sym == escape_sym {
        let tok = T::read_le(escapes_bytes, esc_pos)?;
        if tok.to_u32() >= vocab_size {
            return Err(corrupt_block());
        }
        Ok(tok)
    } else {
        Ok(T::from_sym(sym as u32))
    }
}

#[inline(always)]
fn decode_lanes<T: RansToken, const HAS_ESCAPE: bool>(
    model: &FreqModel,
    states: [u32; 4],
    escapes_bytes: &[u8],
    words_bytes: &[u8],
    out: &mut [T],
) -> Result<(), TokpackError> {
    let prob_bits = model.prob_bits;
    let scale = 1u32 << prob_bits;
    let scale_mask = scale - 1;
    let vocab_size = model.vocab_size;
    let escape_sym = vocab_size as usize;
    let cum2sym = &model.cum2sym;
    let freqs = &model.freqs;
    let cdfs = &model.cdfs;
    let num_syms = freqs.len();

    let [mut s0, mut s1, mut s2, mut s3] = states;
    let mut word_pos = 0usize;
    let mut esc_pos = 0usize;

    let mut chunks = out.chunks_exact_mut(4);
    for chunk in &mut chunks {
        let [o0, o1, o2, o3] = chunk else {
            unreachable!()
        };
        let slot0 = (s0 & scale_mask) as usize;
        let slot1 = (s1 & scale_mask) as usize;
        let slot2 = (s2 & scale_mask) as usize;
        let slot3 = (s3 & scale_mask) as usize;

        let sym0 = cum2sym[slot0] as usize;
        let sym1 = cum2sym[slot1] as usize;
        let sym2 = cum2sym[slot2] as usize;
        let sym3 = cum2sym[slot3] as usize;

        if (sym0 >= num_syms) | (sym1 >= num_syms) | (sym2 >= num_syms) | (sym3 >= num_syms) {
            return Err(invalid_model_slot());
        }

        let f0 = freqs[sym0];
        let f1 = freqs[sym1];
        let f2 = freqs[sym2];
        let f3 = freqs[sym3];
        let c0 = cdfs[sym0];
        let c1 = cdfs[sym1];
        let c2 = cdfs[sym2];
        let c3 = cdfs[sym3];

        let off0 = (slot0 as u32).wrapping_sub(c0);
        let off1 = (slot1 as u32).wrapping_sub(c1);
        let off2 = (slot2 as u32).wrapping_sub(c2);
        let off3 = (slot3 as u32).wrapping_sub(c3);

        let bad = (c0 > slot0 as u32)
            | (off0 >= f0)
            | (f0 > scale)
            | (c1 > slot1 as u32)
            | (off1 >= f1)
            | (f1 > scale)
            | (c2 > slot2 as u32)
            | (off2 >= f2)
            | (f2 > scale)
            | (c3 > slot3 as u32)
            | (off3 >= f3)
            | (f3 > scale);
        if bad {
            return Err(invalid_model_slot());
        }

        s0 = f0 * (s0 >> prob_bits) + off0;
        s1 = f1 * (s1 >> prob_bits) + off1;
        s2 = f2 * (s2 >> prob_bits) + off2;
        s3 = f3 * (s3 >> prob_bits) + off3;

        if s0 < RANS_L {
            s0 = (s0 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }
        if s1 < RANS_L {
            s1 = (s1 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }
        if s2 < RANS_L {
            s2 = (s2 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }
        if s3 < RANS_L {
            s3 = (s3 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }

        *o0 = resolve_token::<T, HAS_ESCAPE>(
            sym0,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o1 = resolve_token::<T, HAS_ESCAPE>(
            sym1,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o2 = resolve_token::<T, HAS_ESCAPE>(
            sym2,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o3 = resolve_token::<T, HAS_ESCAPE>(
            sym3,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
    }

    let mut tail_states = [s0, s1, s2, s3];
    for (state, dst) in tail_states.iter_mut().zip(chunks.into_remainder()) {
        let slot = (*state & scale_mask) as usize;
        let sym = cum2sym[slot] as usize;
        if sym >= num_syms {
            return Err(invalid_model_slot());
        }
        let freq = freqs[sym];
        let cdf = cdfs[sym];
        let off = (slot as u32).wrapping_sub(cdf);
        if (cdf > slot as u32) | (off >= freq) | (freq > scale) {
            return Err(invalid_model_slot());
        }
        *state = freq * (*state >> prob_bits) + off;
        if *state < RANS_L {
            *state = (*state << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }
        *dst = resolve_token::<T, HAS_ESCAPE>(
            sym,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
    }

    if word_pos != words_bytes.len() || esc_pos != escapes_bytes.len() || tail_states != [RANS_L; 4]
    {
        return Err(corrupt_block());
    }

    Ok(())
}

#[inline(always)]
fn decode_lanes_fast<T: RansToken, const HAS_ESCAPE: bool>(
    table: &DecodeTable,
    states: [u32; 4],
    escapes_bytes: &[u8],
    words_bytes: &[u8],
    out: &mut [T],
) -> Result<(), TokpackError> {
    let prob_bits = table.prob_bits;
    let mask = (1usize << prob_bits) - 1;
    let slots = &table.slots;
    assert!(slots.len() == mask + 1);

    let vocab_size = table.vocab_size;
    let escape_sym = vocab_size as usize;

    let [mut s0, mut s1, mut s2, mut s3] = states;
    let mut word_pos = 0usize;
    let mut esc_pos = 0usize;

    let mut chunks = out.chunks_exact_mut(4);
    for chunk in &mut chunks {
        let [o0, o1, o2, o3] = chunk else {
            unreachable!()
        };
        let d0 = slots[(s0 as usize) & mask];
        let d1 = slots[(s1 as usize) & mask];
        let d2 = slots[(s2 as usize) & mask];
        let d3 = slots[(s3 as usize) & mask];

        s0 = u32::from(d0.freq) * (s0 >> prob_bits) + u32::from(d0.off);
        s1 = u32::from(d1.freq) * (s1 >> prob_bits) + u32::from(d1.off);
        s2 = u32::from(d2.freq) * (s2 >> prob_bits) + u32::from(d2.off);
        s3 = u32::from(d3.freq) * (s3 >> prob_bits) + u32::from(d3.off);

        if word_pos + 8 <= words_bytes.len() {
            let mut words =
                u64::from_le_bytes(words_bytes[word_pos..word_pos + 8].try_into().unwrap());
            let n0 = s0 < RANS_L;
            let n1 = s1 < RANS_L;
            let n2 = s2 < RANS_L;
            let n3 = s3 < RANS_L;
            if n0 {
                s0 = (s0 << 16) | u32::from(words as u16);
                words >>= 16;
            }
            if n1 {
                s1 = (s1 << 16) | u32::from(words as u16);
                words >>= 16;
            }
            if n2 {
                s2 = (s2 << 16) | u32::from(words as u16);
                words >>= 16;
            }
            if n3 {
                s3 = (s3 << 16) | u32::from(words as u16);
            }
            word_pos += (usize::from(n0) + usize::from(n1) + usize::from(n2) + usize::from(n3)) * 2;
        } else {
            if s0 < RANS_L {
                s0 = (s0 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
            }
            if s1 < RANS_L {
                s1 = (s1 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
            }
            if s2 < RANS_L {
                s2 = (s2 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
            }
            if s3 < RANS_L {
                s3 = (s3 << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
            }
        }

        *o0 = resolve_token::<T, HAS_ESCAPE>(
            d0.sym as usize,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o1 = resolve_token::<T, HAS_ESCAPE>(
            d1.sym as usize,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o2 = resolve_token::<T, HAS_ESCAPE>(
            d2.sym as usize,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        *o3 = resolve_token::<T, HAS_ESCAPE>(
            d3.sym as usize,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
    }

    let mut tail_states = [s0, s1, s2, s3];
    for (state, dst) in tail_states.iter_mut().zip(chunks.into_remainder()) {
        let d = slots[(*state as usize) & mask];
        *state = u32::from(d.freq) * (*state >> prob_bits) + u32::from(d.off);
        if *state < RANS_L {
            *state = (*state << 16) | u32::from(read_word(words_bytes, &mut word_pos)?);
        }
        *dst = resolve_token::<T, HAS_ESCAPE>(
            d.sym as usize,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
    }

    if word_pos != words_bytes.len() || esc_pos != escapes_bytes.len() || tail_states != [RANS_L; 4]
    {
        return Err(corrupt_block());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zipfian_u16_tokens(len: usize, vocab_size: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(len);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        // Build inverse-rank CDF weights ~ 1 / (i + 1)
        let mut cdf = Vec::with_capacity(vocab_size);
        let mut total = 0.0f64;
        for i in 0..vocab_size {
            total += 1.0 / (i as f64 + 1.0);
            cdf.push(total);
        }
        for _ in 0..len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u =
                ((state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64) / ((1u64 << 53) as f64);
            let target = u * total;
            let sym = cdf.partition_point(|&w| w < target).min(vocab_size - 1);
            out.push(sym as u16);
        }
        out
    }

    #[test]
    fn test_roundtrip_zipfian_u16_4096() {
        let vocab_size = 4096u32;
        let tokens = zipfian_u16_tokens(4096, vocab_size as usize);
        let model = FreqModel::from_tokens_u16(&tokens, vocab_size, 12)
            .expect("from_tokens_u16 should succeed");

        let encoded = encode_block_u16(&tokens, &model).expect("encode_block_u16 should succeed");
        let raw_bytes = tokens.len() * 2;
        assert!(
            encoded.len() < (raw_bytes * 65) / 100,
            "compressed size {} should be < 65% of raw {} bytes",
            encoded.len(),
            raw_bytes
        );

        let mut decoded = vec![0u16; tokens.len()];
        decode_block_u16(&encoded, tokens.len(), &model, &mut decoded)
            .expect("decode_block_u16 should succeed");
        assert_eq!(decoded, tokens);
    }

    #[test]
    fn test_roundtrip_degenerate_single_token() {
        let tokens = vec![7u16; 4096];
        let model =
            FreqModel::from_tokens_u16(&tokens, 64, 12).expect("from_tokens_u16 should succeed");

        let encoded = encode_block_u16(&tokens, &model).expect("encode_block_u16 should succeed");
        assert!(
            encoded.len() < 64,
            "degenerate single-token compressed size {} should be < 64 bytes",
            encoded.len()
        );

        let mut decoded = vec![0u16; tokens.len()];
        decode_block_u16(&encoded, tokens.len(), &model, &mut decoded)
            .expect("decode_block_u16 should succeed");
        assert_eq!(decoded, tokens);
    }

    #[test]
    fn test_roundtrip_small_and_non_multiple_of_4() {
        let vocab_size = 256u32;
        for len in [0usize, 1, 2, 3, 5, 17, 4095] {
            let tokens: Vec<u16> = (0..len).map(|i| ((i * 37 + 3) % 256) as u16).collect();
            let model = FreqModel::from_tokens_u16(&tokens, vocab_size, 12)
                .expect("from_tokens_u16 should succeed");

            let encoded =
                encode_block_u16(&tokens, &model).expect("encode_block_u16 should succeed");
            if len == 0 {
                assert!(encoded.is_empty());
            }

            let mut decoded = vec![0xFFFFu16; len];
            decode_block_u16(&encoded, len, &model, &mut decoded)
                .expect("decode_block_u16 should succeed");
            assert_eq!(decoded, tokens, "mismatch for length {len}");

            let tokens_u32: Vec<u32> = tokens.iter().copied().map(u32::from).collect();
            let encoded_u32 =
                encode_block_u32(&tokens_u32, &model).expect("encode_block_u32 should succeed");
            let mut decoded_u32 = vec![u32::MAX; len];
            decode_block_u32(&encoded_u32, len, &model, &mut decoded_u32)
                .expect("decode_block_u32 should succeed");
            assert_eq!(decoded_u32, tokens_u32, "u32 mismatch for length {len}");
        }
    }

    #[test]
    fn test_roundtrip_u32_with_escape_symbols() {
        let vocab_size = 128_256u32;
        // Build counts with many rare tail symbols > 65535 so prob_bits=8 (scale=256) uses escape_sym.
        let mut counts = vec![0u64; vocab_size as usize];
        counts[1] = 50_000;
        counts[42] = 30_000;
        counts[70_000] = 20_000;
        for i in 0..400usize {
            counts[80_000 + i] = 1;
        }

        let model = FreqModel::from_counts(&counts, 8).expect("from_counts should succeed");
        assert!(
            model.freqs[model.escape_sym() as usize] > 0,
            "expected escape_sym to have nonzero frequency"
        );

        let mut tokens = Vec::with_capacity(1024);
        for i in 0..1024usize {
            let tok = match i % 7 {
                0 | 1 => 1,
                2 => 42,
                3 => 70_000,
                4 => 80_000 + (i % 400) as u32, // escaped rare symbol > 65535
                5 => 128_255,                   // escaped symbol never seen in counts
                _ => 70_000,
            };
            tokens.push(tok);
        }

        let encoded = encode_block_u32(&tokens, &model).expect("encode_block_u32 should succeed");
        let num_escapes = u32::from_le_bytes(encoded[0..4].try_into().unwrap());
        assert!(num_escapes > 0, "expected escaped tokens in wire block");

        let mut decoded = vec![0u32; tokens.len()];
        decode_block_u32(&encoded, tokens.len(), &model, &mut decoded)
            .expect("decode_block_u32 should succeed");
        assert_eq!(decoded, tokens);
    }

    #[test]
    fn test_decode_rejects_truncated_payload() {
        let tokens = zipfian_u16_tokens(512, 256);
        let model = FreqModel::from_tokens_u16(&tokens, 256, 12).unwrap();
        let encoded = encode_block_u16(&tokens, &model).unwrap();
        assert!(encoded.len() > 20);

        for trunc_len in 0..encoded.len() {
            let mut out = vec![0u16; tokens.len()];
            let err = decode_block_u16(&encoded[..trunc_len], tokens.len(), &model, &mut out)
                .unwrap_err();
            assert!(
                matches!(err, TokpackError::CorruptBlock(_)),
                "trunc_len={trunc_len} should return CorruptBlock, got {err:?}"
            );
        }
    }

    #[test]
    fn test_decode_rejects_bit_flips_and_corrupt_headers() {
        let tokens = zipfian_u16_tokens(256, 128);
        let model = FreqModel::from_tokens_u16(&tokens, 128, 12).unwrap();
        let encoded = encode_block_u16(&tokens, &model).unwrap();

        // Flip every bit in states and rans_words (from byte 4 onwards since num_escapes == 0).
        // When adjacent symbols share the same quantized frequency `f` (e.g. `f = 16` in a 256-token
        // block), flipping a bit that shifts `slot` by a multiple of `f` maps into an adjacent
        // equal-frequency symbol with the exact same next state `s_next`, changing one decoded token
        // while preserving final `[RANS_L; 4]` (caught at container level by SHA-256).
        // Every single-bit flip must either return `CorruptBlock` or alter the decoded output
        // without panicking, and the large majority must be rejected directly.
        let mut rejected = 0usize;
        let mut total_flips = 0usize;
        for byte_idx in 4..encoded.len() {
            for bit in 0..8 {
                total_flips += 1;
                let mut corrupted = encoded.clone();
                corrupted[byte_idx] ^= 1 << bit;
                let mut out = vec![0u16; tokens.len()];
                match decode_block_u16(&corrupted, tokens.len(), &model, &mut out) {
                    Err(TokpackError::CorruptBlock(_)) => rejected += 1,
                    Err(other) => panic!(
                        "bit-flip at byte {byte_idx} bit {bit} returned unexpected error: {other:?}"
                    ),
                    Ok(()) => {
                        assert_ne!(
                            out, tokens,
                            "bit-flip at byte {byte_idx} bit {bit} must not decode original tokens"
                        );
                    }
                }
            }
        }
        assert!(
            rejected * 100 >= total_flips * 80,
            "expected >= 80% single-bit flips rejected, got {rejected}/{total_flips}"
        );

        // With distinct frequencies and high-bit flips (above prob_bits), single-bit flips in
        // initial states must fail with CorruptBlock.
        let skewed_tokens: Vec<u16> = (0..512)
            .map(|i| match i % 15 {
                0..=7 => 0,
                8..=11 => 1,
                12..=13 => 2,
                _ => 3,
            })
            .collect();
        let skewed_model = FreqModel::from_tokens_u16(&skewed_tokens, 4, 12).unwrap();
        let skewed_enc = encode_block_u16(&skewed_tokens, &skewed_model).unwrap();
        for lane in 0..4 {
            let state_off = 4 + lane * 4;
            for bit in 16..32 {
                let mut corrupted = skewed_enc.clone();
                let mut s =
                    u32::from_le_bytes(corrupted[state_off..state_off + 4].try_into().unwrap());
                s ^= 1 << bit;
                corrupted[state_off..state_off + 4].copy_from_slice(&s.to_le_bytes());
                let mut out = vec![0u16; skewed_tokens.len()];
                let err =
                    decode_block_u16(&corrupted, skewed_tokens.len(), &skewed_model, &mut out)
                        .unwrap_err();
                assert!(
                    matches!(err, TokpackError::CorruptBlock(_)),
                    "high-bit flip lane {lane} bit {bit} should return CorruptBlock, got {err:?}"
                );
            }
        }

        // Flip num_escapes header byte
        let mut bad_esc_count = encoded.clone();
        bad_esc_count[0] = 1;
        let mut out = vec![0u16; tokens.len()];
        assert!(matches!(
            decode_block_u16(&bad_esc_count, tokens.len(), &model, &mut out).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));

        // Non-empty payload when num_tokens == 0
        assert!(matches!(
            decode_block_u16(&[0u8; 4], 0, &model, &mut []).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));

        // Mismatched out.len()
        let mut short_out = vec![0u16; tokens.len() - 1];
        assert!(matches!(
            decode_block_u16(&encoded, tokens.len(), &model, &mut short_out).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));

        // Trailing extra byte (odd rans_words length) and trailing extra u16 word
        let mut odd_tail = encoded.clone();
        odd_tail.push(0);
        assert!(matches!(
            decode_block_u16(&odd_tail, tokens.len(), &model, &mut out).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));

        let mut extra_word = encoded.clone();
        extra_word.extend_from_slice(&0u16.to_le_bytes());
        assert!(matches!(
            decode_block_u16(&extra_word, tokens.len(), &model, &mut out).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));

        // Initial state < RANS_L (0x0000_FFFF)
        let mut low_state = encoded.clone();
        low_state[4..8].copy_from_slice(&0x0000_FFFFu32.to_le_bytes());
        assert!(matches!(
            decode_block_u16(&low_state, tokens.len(), &model, &mut out).unwrap_err(),
            TokpackError::CorruptBlock(_)
        ));
    }

    #[test]
    fn test_fast_path_vs_escape_path_and_validation() {
        // Fast path: no escape symbol in model (freqs[escape_sym] == 0)
        let fast_tokens: Vec<u16> = (0..500).map(|i| (i % 10) as u16).collect();
        let fast_model = FreqModel::from_tokens_u16(&fast_tokens, 20, 10).unwrap();
        assert_eq!(fast_model.freqs[fast_model.escape_sym() as usize], 0);

        // Encoding an unseen symbol (15) without escape_sym must return InvalidModel
        let err = encode_block_u16(&[15], &fast_model).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // Encoding an out-of-vocab symbol (20) must return InvalidModel
        let err = encode_block_u16(&[20], &fast_model).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // Escape path for u16: vocab 1000, prob_bits 8 (scale=256, scale/4=64)
        let mut counts = vec![0u64; 1000];
        counts[0] = 10_000;
        counts[1..150].fill(1);
        let esc_model = FreqModel::from_counts(&counts, 8).unwrap();
        assert!(esc_model.freqs[esc_model.escape_sym() as usize] > 0);

        let mixed: Vec<u16> = (0..300)
            .map(|i| {
                if i % 5 == 0 {
                    0
                } else {
                    (1 + (i % 999)) as u16
                }
            })
            .collect();
        let encoded = encode_block_u16(&mixed, &esc_model).unwrap();
        let mut decoded = vec![0u16; mixed.len()];
        decode_block_u16(&encoded, mixed.len(), &esc_model, &mut decoded).unwrap();
        assert_eq!(decoded, mixed);

        // Corrupt an escaped u16 token in the wire buffer to >= vocab_size (1000)
        let num_escapes = u32::from_le_bytes(encoded[0..4].try_into().unwrap()) as usize;
        assert!(num_escapes > 0);
        let mut bad_esc = encoded.clone();
        bad_esc[4..6].copy_from_slice(&1000u16.to_le_bytes());
        let err = decode_block_u16(&bad_esc, mixed.len(), &esc_model, &mut decoded).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(_)), "got {err:?}");

        // Boundary check: max u16 vocab_size (65_536 -> escape_sym = 65_536) and MAX_PROB_BITS (14)
        let mut counts_64k = vec![0u64; 65_536];
        counts_64k[0] = 100_000;
        counts_64k[10..5_010].fill(1);
        let max_model = FreqModel::from_counts(&counts_64k, MAX_PROB_BITS).unwrap();
        assert_eq!(max_model.escape_sym(), 65_536);
        assert!(max_model.freqs[65_536] > 0);
        let max_tokens: Vec<u16> = (0..1024)
            .map(|i| if i % 4 == 0 { 0 } else { (10 + i * 17) as u16 })
            .collect();
        let max_enc = encode_block_u16(&max_tokens, &max_model).unwrap();
        let mut max_dec = vec![0u16; max_tokens.len()];
        decode_block_u16(&max_enc, max_tokens.len(), &max_model, &mut max_dec).unwrap();
        assert_eq!(max_dec, max_tokens);
    }

    #[test]
    fn test_malformed_freq_model_rejected_without_panic() {
        let base_tokens = [0u16, 1, 0, 1, 0];
        let base_model = FreqModel::from_tokens_u16(&base_tokens, 2, 8).unwrap();
        let valid_enc = encode_block_u16(&base_tokens, &base_model).unwrap();
        let mut out_u16 = vec![0u16; base_tokens.len()];

        // 1. Bad prob_bits (< 8 or > 14)
        for bad_bits in [7u8, 15] {
            let mut m = base_model.clone();
            m.prob_bits = bad_bits;
            assert!(matches!(
                encode_block_u16(&base_tokens, &m).unwrap_err(),
                TokpackError::InvalidModel(_)
            ));
            assert!(matches!(
                decode_block_u16(&valid_enc, base_tokens.len(), &m, &mut out_u16).unwrap_err(),
                TokpackError::InvalidModel(_)
            ));
        }

        // 2. Bad freqs / cdfs / cum2sym lengths and cdfs[0] != 0 / cdfs.last() != scale
        let mut bad_freqs = base_model.clone();
        bad_freqs.freqs.pop();
        assert!(matches!(
            encode_block_u16(&base_tokens, &bad_freqs).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &bad_freqs, &mut out_u16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cdfs = base_model.clone();
        bad_cdfs.cdfs.pop();
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &bad_cdfs, &mut out_u16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cum2sym = base_model.clone();
        bad_cum2sym.cum2sym.pop();
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &bad_cum2sym, &mut out_u16)
                .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cdf0 = base_model.clone();
        bad_cdf0.cdfs[0] = 1;
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &bad_cdf0, &mut out_u16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_total = base_model.clone();
        *bad_total.cdfs.last_mut().unwrap() = 255;
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &bad_total, &mut out_u16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 3. OOB cum2sym entry (tested in 4-lane chunk and 1-token remainder)
        let one_tok = [0u16];
        let one_enc = encode_block_u16(&one_tok, &base_model).unwrap();
        let mut one_out = [0u16; 1];

        let mut oob_cum2sym = base_model.clone();
        oob_cum2sym.cum2sym.fill(base_model.vocab_size + 1);
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &oob_cum2sym, &mut out_u16)
                .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&one_enc, 1, &oob_cum2sym, &mut one_out).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 4. Zero-freq cum2sym entry (slot points to symbol with freqs[sym] == 0)
        let mut zero_freq_model = base_model.clone();
        zero_freq_model.freqs[0] = 0;
        zero_freq_model.freqs[1] = 256;
        // cum2sym[0..154] still points to 0, while freqs[0] == 0
        assert!(matches!(
            decode_block_u16(
                &valid_enc,
                base_tokens.len(),
                &zero_freq_model,
                &mut out_u16
            )
            .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&one_enc, 1, &zero_freq_model, &mut one_out).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 5. freqs[sym] > scale (both encode and decode, chunk and remainder)
        let mut over_scale = base_model.clone();
        over_scale.freqs[0] = 257;
        assert!(matches!(
            encode_block_u16(&base_tokens, &over_scale).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &over_scale, &mut out_u16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&one_enc, 1, &over_scale, &mut one_out).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 6. cdfs[sym] > slot (on decode; and cdf > scale - freq on encode)
        // Keep cdfs[0] == 0 so validate_model passes and encode_block / decode_lanes checks fire.
        let one_tok_1 = [1u16];
        let one_enc_1 = encode_block_u16(&one_tok_1, &base_model).unwrap();

        let mut bad_cdf_high = base_model.clone();
        bad_cdf_high.cdfs[1] = 250; // > scale - freqs[1] (154) and > slot1
        let err = encode_block_u16(&base_tokens, &bad_cdf_high).unwrap_err();
        assert!(
            matches!(err, TokpackError::InvalidModel(ref msg) if msg.contains("invalid freq=")),
            "expected encode cdf check error, got {err:?}"
        );
        let err = decode_block_u16(&valid_enc, base_tokens.len(), &bad_cdf_high, &mut out_u16)
            .unwrap_err();
        assert!(
            matches!(err, TokpackError::InvalidModel(ref msg) if msg.contains("cum2sym/freqs/cdfs")),
            "expected decode_lanes slot check error, got {err:?}"
        );
        let err = decode_block_u16(&one_enc_1, 1, &bad_cdf_high, &mut one_out).unwrap_err();
        assert!(
            matches!(err, TokpackError::InvalidModel(ref msg) if msg.contains("cum2sym/freqs/cdfs")),
            "expected remainder decode_lanes slot check error, got {err:?}"
        );

        // Specifically exercise `c > slot` alone when wrapping `slot.wrapping_sub(c) < freq`
        let mut bad_cdf_wrap = base_model.clone();
        bad_cdf_wrap.freqs[1] = 256;
        bad_cdf_wrap.cdfs[1] = u32::MAX;
        let err = decode_block_u16(&valid_enc, base_tokens.len(), &bad_cdf_wrap, &mut out_u16)
            .unwrap_err();
        assert!(
            matches!(err, TokpackError::InvalidModel(ref msg) if msg.contains("cum2sym/freqs/cdfs")),
            "expected c > slot check error on chunk path, got {err:?}"
        );
        let err = decode_block_u16(&one_enc_1, 1, &bad_cdf_wrap, &mut one_out).unwrap_err();
        assert!(
            matches!(err, TokpackError::InvalidModel(ref msg) if msg.contains("cum2sym/freqs/cdfs")),
            "expected c > slot check error on remainder path, got {err:?}"
        );

        // 7. slot >= cdfs[sym] + freqs[sym] (cum2sym points to sym=0 beyond freqs[0])
        let mut out_of_interval = base_model.clone();
        out_of_interval.cum2sym.fill(0);
        // Set freqs[0] = 1, cdfs[0] = 0 so almost all slots (except 0) have slot >= cdfs[0] + freqs[0]
        out_of_interval.freqs[0] = 1;
        // For deterministic hit on slot > 0 in both chunk and remainder, set cdfs[0] = 0, freqs[0] = 1;
        // state=65536 has slot=0, whereas encoded states have non-zero slots. Also test slot=0 with
        // cdfs[1]=1, freqs[1]=255 and cum2sym[0]=1 -> cdfs[1] > 0, and slot=255 -> cum2sym[255]=0 >= 1.
        assert!(matches!(
            decode_block_u16(
                &valid_enc,
                base_tokens.len(),
                &out_of_interval,
                &mut out_u16
            )
            .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&one_enc, 1, &out_of_interval, &mut one_out).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 8. vocab_size > 65_536 passed to u16 encode/decode
        let large_model = FreqModel::from_tokens_u32(&[0, 1, 2], 65_537, 8).unwrap();
        assert!(matches!(
            encode_block_u16(&[0, 1, 2], &large_model).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&[], 0, &large_model, &mut []).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(matches!(
            decode_block_u16(&valid_enc, base_tokens.len(), &large_model, &mut out_u16)
                .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
    }

    #[test]
    fn test_u32_escape_edge_cases() {
        // 1. 100%-escape degenerate model (freqs[escape_sym] == scale)
        let vocab_size = 100_000u32;
        let flat_counts = vec![1u64; 300];
        let all_esc_u32 = FreqModel::from_counts(&flat_counts, 8).unwrap();
        assert_eq!(all_esc_u32.freqs[all_esc_u32.escape_sym() as usize], 256);

        let raw_300: Vec<u32> = (0..300).map(|i| (i * 7) % 300).collect();
        let enc_300 = encode_block_u32(&raw_300, &all_esc_u32).unwrap();
        assert_eq!(u32::from_le_bytes(enc_300[0..4].try_into().unwrap()), 300);
        let mut dec_300 = vec![0u32; 300];
        decode_block_u32(&enc_300, 300, &all_esc_u32, &mut dec_300).unwrap();
        assert_eq!(dec_300, raw_300);

        // Also verify 100%-escape model for u16
        let enc_300_u16: Vec<u16> = raw_300.iter().map(|&v| v as u16).collect();
        let enc_u16 = encode_block_u16(&enc_300_u16, &all_esc_u32).unwrap();
        let mut dec_u16 = vec![0u16; 300];
        decode_block_u16(&enc_u16, 300, &all_esc_u32, &mut dec_u16).unwrap();
        assert_eq!(dec_u16, enc_300_u16);

        // 2. Non-multiple-of-4 lengths (1, 2, 3, 5) with escaped u32 tokens (> 65535) in the tail
        let mut counts = vec![0u64; vocab_size as usize];
        counts[1] = 50_000;
        counts[2..302].fill(1);
        let esc_model = FreqModel::from_counts(&counts, 8).unwrap();
        assert!(esc_model.freqs[esc_model.escape_sym() as usize] > 0);

        for len in [1usize, 2, 3, 5] {
            let mut toks = vec![1u32; len];
            // Put escaped > 65535 tokens in every tail slot
            *toks.last_mut().unwrap() = 99_999;
            if len >= 2 {
                toks[len - 2] = 70_000 + len as u32;
            }
            let enc = encode_block_u32(&toks, &esc_model).unwrap();
            let mut dec = vec![0u32; len];
            decode_block_u32(&enc, len, &esc_model, &mut dec).unwrap();
            assert_eq!(dec, toks, "tail escape mismatch for len {len}");

            // Truncated escape stream at every byte offset before header_end + body
            for trunc_len in 0..enc.len() {
                let mut trunc_out = vec![0u32; len];
                let err = decode_block_u32(&enc[..trunc_len], len, &esc_model, &mut trunc_out)
                    .unwrap_err();
                assert!(
                    matches!(err, TokpackError::CorruptBlock(_)),
                    "len={len} trunc_len={trunc_len} expected CorruptBlock, got {err:?}"
                );
            }
        }

        // 3. decode_block_u32 with num_escapes = u32::MAX (must not overflow or panic)
        let mut max_esc_payload = vec![0u8; 32];
        max_esc_payload[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut out_1 = [0u32; 1];
        let err = decode_block_u32(&max_esc_payload, 1, &esc_model, &mut out_1).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(_)), "got {err:?}");

        // Also test when num_tokens == u32::MAX as usize would pass `num_escapes > num_tokens`
        // if buffer is smaller than header_end (escape_bytes overflows or exceeds data.len())
        let mut out_4 = [0u32; 4];
        let mut overflow_payload = vec![0u8; 24];
        overflow_payload[0..4].copy_from_slice(&4u32.to_le_bytes());
        let err = decode_block_u32(&overflow_payload, 4, &esc_model, &mut out_4).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(_)), "got {err:?}");

        // 4. Short escape count: header num_escapes is valid for header_end, so T::read_le runs
        // out of escape bytes mid-decode (tested in both 4-way chunk loop and remainder loop).
        let mut short_chunk = Vec::with_capacity(enc_300.len() - 4);
        short_chunk.extend_from_slice(&299u32.to_le_bytes());
        short_chunk.extend_from_slice(&enc_300[8..]);
        let mut dec_short_chunk = vec![0u32; 300];
        let err =
            decode_block_u32(&short_chunk, 300, &all_esc_u32, &mut dec_short_chunk).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(0)), "got {err:?}");

        let tail_esc_toks = [1u32, 1, 1, 70_005, 99_999];
        let tail_enc = encode_block_u32(&tail_esc_toks, &esc_model).unwrap();
        assert_eq!(u32::from_le_bytes(tail_enc[0..4].try_into().unwrap()), 2);
        let mut short_tail = Vec::with_capacity(tail_enc.len() - 4);
        short_tail.extend_from_slice(&1u32.to_le_bytes());
        short_tail.extend_from_slice(&tail_enc[8..]);
        let mut dec_short_tail = [0u32; 5];
        let err = decode_block_u32(&short_tail, 5, &esc_model, &mut dec_short_tail).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(0)), "got {err:?}");
    }

    #[test]
    fn test_decode_table_rejects_malformed_models() {
        let base_tokens = [0u16, 1, 0, 1, 0];
        let base_model = FreqModel::from_tokens_u16(&base_tokens, 2, 8).unwrap();
        assert!(DecodeTable::from_model(&base_model).is_ok());

        // 1. Bad prob_bits (< 8 or > 14)
        for bad_bits in [7u8, 15] {
            let mut m = base_model.clone();
            m.prob_bits = bad_bits;
            assert!(matches!(
                DecodeTable::from_model(&m).unwrap_err(),
                TokpackError::InvalidModel(_)
            ));
        }

        // 2. Empty model (cdfs.last() == 0 != scale)
        let empty_model = FreqModel::from_counts(&[], 8).unwrap();
        assert!(matches!(
            DecodeTable::from_model(&empty_model).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 3. Bad freqs / cdfs / cum2sym lengths, cdfs[0] != 0, cdfs.last() != scale
        let mut bad_freqs = base_model.clone();
        bad_freqs.freqs.pop();
        assert!(matches!(
            DecodeTable::from_model(&bad_freqs).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cdfs = base_model.clone();
        bad_cdfs.cdfs.pop();
        assert!(matches!(
            DecodeTable::from_model(&bad_cdfs).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cum2sym = base_model.clone();
        bad_cum2sym.cum2sym.pop();
        assert!(matches!(
            DecodeTable::from_model(&bad_cum2sym).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cdf0 = base_model.clone();
        bad_cdf0.cdfs[0] = 1;
        assert!(matches!(
            DecodeTable::from_model(&bad_cdf0).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_total = base_model.clone();
        *bad_total.cdfs.last_mut().unwrap() = 255;
        assert!(matches!(
            DecodeTable::from_model(&bad_total).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 4. OOB cum2sym (> vocab_size)
        let mut oob_cum2sym = base_model.clone();
        oob_cum2sym.cum2sym[0] = base_model.vocab_size + 1;
        assert!(matches!(
            DecodeTable::from_model(&oob_cum2sym).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 5. freq == 0 for cum2sym entry
        let mut zero_freq = base_model.clone();
        zero_freq.freqs[0] = 0;
        zero_freq.freqs[1] = 256;
        assert!(matches!(
            DecodeTable::from_model(&zero_freq).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 6. freq > scale
        let mut over_scale = base_model.clone();
        over_scale.freqs[0] = 257;
        assert!(matches!(
            DecodeTable::from_model(&over_scale).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 7. cdfs[sym] > slot (including wrapping case)
        let mut bad_cdf_high = base_model.clone();
        bad_cdf_high.cdfs[1] = 250;
        assert!(matches!(
            DecodeTable::from_model(&bad_cdf_high).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        let mut bad_cdf_wrap = base_model.clone();
        bad_cdf_wrap.freqs[1] = 256;
        bad_cdf_wrap.cdfs[1] = u32::MAX;
        assert!(matches!(
            DecodeTable::from_model(&bad_cdf_wrap).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 8. off >= freq (slot >= cdfs[sym] + freq)
        let mut out_of_interval = base_model.clone();
        out_of_interval.cum2sym.fill(0);
        out_of_interval.freqs[0] = 1;
        assert!(matches!(
            DecodeTable::from_model(&out_of_interval).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));

        // 9. vocab_size > 65_536 rejected by decode_block_u16_fast
        let large_model = FreqModel::from_tokens_u32(&[0, 1, 2], 65_537, 8).unwrap();
        let large_table = DecodeTable::from_model(&large_model).unwrap();
        assert!(matches!(
            decode_block_u16_fast(&[], 0, &large_table, &mut []).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
    }

    #[test]
    fn test_decode_table_fast_matches_reference() {
        // 1. Zipfian u16 (no escape, prob_bits = 12)
        let z_tokens = zipfian_u16_tokens(4096, 4096);
        let z_model = FreqModel::from_tokens_u16(&z_tokens, 4096, 12).unwrap();
        let z_table = DecodeTable::from_model(&z_model).unwrap();
        let z_enc = encode_block_u16(&z_tokens, &z_model).unwrap();
        let mut ref_u16 = vec![0u16; z_tokens.len()];
        let mut fast_u16 = vec![0u16; z_tokens.len()];
        decode_block_u16(&z_enc, z_tokens.len(), &z_model, &mut ref_u16).unwrap();
        decode_block_u16_fast(&z_enc, z_tokens.len(), &z_table, &mut fast_u16).unwrap();
        assert_eq!(fast_u16, ref_u16);
        assert_eq!(fast_u16, z_tokens);

        // 2. Zipfian u16 with escapes at prob_bits = 14 (vocab 50257)
        let mut counts = vec![0u64; 50_257];
        for (i, c) in counts.iter_mut().enumerate() {
            *c = (1_000_000u64 / (i as u64 + 1)).max(1);
        }
        let esc14_model = FreqModel::from_counts(&counts, MAX_PROB_BITS).unwrap();
        assert!(esc14_model.freqs[esc14_model.escape_sym() as usize] > 0);
        let esc14_table = DecodeTable::from_model(&esc14_model).unwrap();
        let esc_toks: Vec<u16> = (0..4096).map(|i| ((i * 97 + 13) % 50_257) as u16).collect();
        let esc_enc = encode_block_u16(&esc_toks, &esc14_model).unwrap();
        let mut esc_ref = vec![0u16; esc_toks.len()];
        let mut esc_fast = vec![0u16; esc_toks.len()];
        decode_block_u16(&esc_enc, esc_toks.len(), &esc14_model, &mut esc_ref).unwrap();
        decode_block_u16_fast(&esc_enc, esc_toks.len(), &esc14_table, &mut esc_fast).unwrap();
        assert_eq!(esc_fast, esc_ref);
        assert_eq!(esc_fast, esc_toks);

        // 3. Degenerate single-token at prob_bits = 14 (freq == 16384)
        let deg_toks = vec![42u16; 4096];
        let deg_model = FreqModel::from_tokens_u16(&deg_toks, 128, MAX_PROB_BITS).unwrap();
        let deg_table = DecodeTable::from_model(&deg_model).unwrap();
        let deg_enc = encode_block_u16(&deg_toks, &deg_model).unwrap();
        let mut deg_ref = vec![0u16; 4096];
        let mut deg_fast = vec![0u16; 4096];
        decode_block_u16(&deg_enc, 4096, &deg_model, &mut deg_ref).unwrap();
        decode_block_u16_fast(&deg_enc, 4096, &deg_table, &mut deg_fast).unwrap();
        assert_eq!(deg_fast, deg_ref);
        assert_eq!(deg_fast, deg_toks);

        // 4. Small & non-multiple-of-4 lengths (0, 1, 2, 3, 5, 17, 4095)
        let small_model =
            FreqModel::from_tokens_u16(&(0..256).map(|i| i as u16).collect::<Vec<_>>(), 256, 12)
                .unwrap();
        let small_table = DecodeTable::from_model(&small_model).unwrap();
        for len in [0usize, 1, 2, 3, 5, 17, 4095] {
            let toks: Vec<u16> = (0..len).map(|i| ((i * 37 + 3) % 256) as u16).collect();
            let enc = encode_block_u16(&toks, &small_model).unwrap();
            let mut r16 = vec![0u16; len];
            let mut f16 = vec![0u16; len];
            decode_block_u16(&enc, len, &small_model, &mut r16).unwrap();
            decode_block_u16_fast(&enc, len, &small_table, &mut f16).unwrap();
            assert_eq!(f16, r16, "u16 mismatch at len={len}");

            let toks32: Vec<u32> = toks.iter().copied().map(u32::from).collect();
            let enc32 = encode_block_u32(&toks32, &small_model).unwrap();
            let mut r32 = vec![0u32; len];
            let mut f32 = vec![0u32; len];
            decode_block_u32(&enc32, len, &small_model, &mut r32).unwrap();
            decode_block_u32_fast(&enc32, len, &small_table, &mut f32).unwrap();
            assert_eq!(f32, r32, "u32 mismatch at len={len}");
        }

        // 5. Escaped u32 blocks
        let vocab_size = 128_256u32;
        let mut counts32 = vec![0u64; vocab_size as usize];
        counts32[1] = 50_000;
        counts32[42] = 30_000;
        counts32[70_000] = 20_000;
        for i in 0..400usize {
            counts32[80_000 + i] = 1;
        }
        let u32_model = FreqModel::from_counts(&counts32, 8).unwrap();
        let u32_table = DecodeTable::from_model(&u32_model).unwrap();
        let u32_toks: Vec<u32> = (0..1025)
            .map(|i| match i % 7 {
                0 | 1 => 1,
                2 => 42,
                3 => 70_000,
                4 => 80_000 + (i % 400) as u32,
                5 => 128_255,
                _ => 70_000,
            })
            .collect();
        let u32_enc = encode_block_u32(&u32_toks, &u32_model).unwrap();
        let mut u32_ref = vec![0u32; u32_toks.len()];
        let mut u32_fast = vec![0u32; u32_toks.len()];
        decode_block_u32(&u32_enc, u32_toks.len(), &u32_model, &mut u32_ref).unwrap();
        decode_block_u32_fast(&u32_enc, u32_toks.len(), &u32_table, &mut u32_fast).unwrap();
        assert_eq!(u32_fast, u32_ref);
        assert_eq!(u32_fast, u32_toks);

        // 6. Truncated payload rejected identically
        for trunc_len in [0usize, 1, 15, z_enc.len() - 1] {
            let mut out = vec![0u16; z_tokens.len()];
            assert!(matches!(
                decode_block_u16_fast(&z_enc[..trunc_len], z_tokens.len(), &z_table, &mut out)
                    .unwrap_err(),
                TokpackError::CorruptBlock(_)
            ));
        }
    }
}
