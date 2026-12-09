use crate::{FreqModel, TokzipError, MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS};

/// Lower bound of the 32-bit rANS normalized state interval `[RANS_L, u32::MAX]`.
const RANS_L: u32 = 1 << 16;

mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

trait RansToken: Copy + private::Sealed {
    const BYTE_SIZE: usize;
    fn to_u32(self) -> u32;
    fn from_u32(val: u32) -> Result<Self, TokzipError>;
    fn push_le(val: u32, out: &mut Vec<u8>);
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokzipError>;
}

impl RansToken for u16 {
    const BYTE_SIZE: usize = 2;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }

    #[inline(always)]
    fn from_u32(val: u32) -> Result<Self, TokzipError> {
        u16::try_from(val).map_err(|_| {
            TokzipError::InvalidModel(format!("decoded symbol {val} exceeds u16::MAX"))
        })
    }

    #[inline(always)]
    fn push_le(val: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&(val as u16).to_le_bytes());
    }

    #[inline(always)]
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokzipError> {
        let p = *pos;
        if p + 2 > bytes.len() {
            return Err(TokzipError::CorruptBlock(0));
        }
        let val = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
        *pos = p + 2;
        Ok(val)
    }
}

impl RansToken for u32 {
    const BYTE_SIZE: usize = 4;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }

    #[inline(always)]
    fn from_u32(val: u32) -> Result<Self, TokzipError> {
        Ok(val)
    }

    #[inline(always)]
    fn push_le(val: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    fn read_le(bytes: &[u8], pos: &mut usize) -> Result<Self, TokzipError> {
        let p = *pos;
        if p + 4 > bytes.len() {
            return Err(TokzipError::CorruptBlock(0));
        }
        let val = u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
        *pos = p + 4;
        Ok(val)
    }
}

/// Encodes a block of `u16` tokens using 4-way interleaved 32-bit rANS.
pub fn encode_block_u16(tokens: &[u16], model: &FreqModel) -> Result<Vec<u8>, TokzipError> {
    encode_block(tokens, model)
}

/// Decodes `num_tokens` `u16` tokens from a 4-way interleaved 32-bit rANS block into `out`.
pub fn decode_block_u16(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [u16],
) -> Result<(), TokzipError> {
    decode_block(data, num_tokens, model, out)
}

/// Encodes a block of `u32` tokens using 4-way interleaved 32-bit rANS.
pub fn encode_block_u32(tokens: &[u32], model: &FreqModel) -> Result<Vec<u8>, TokzipError> {
    encode_block(tokens, model)
}

/// Decodes `num_tokens` `u32` tokens from a 4-way interleaved 32-bit rANS block into `out`.
pub fn decode_block_u32(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [u32],
) -> Result<(), TokzipError> {
    decode_block(data, num_tokens, model, out)
}

fn validate_model(model: &FreqModel, require_nonempty: bool) -> Result<(), TokzipError> {
    if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&model.prob_bits) {
        return Err(TokzipError::InvalidModel(format!(
            "prob_bits {} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}",
            model.prob_bits
        )));
    }
    if model.vocab_size > MAX_VOCAB_SIZE {
        return Err(TokzipError::InvalidModel(format!(
            "vocab_size {} exceeds maximum {MAX_VOCAB_SIZE}",
            model.vocab_size
        )));
    }
    let freqs_len = model.vocab_size as usize + 1;
    if model.freqs.len() != freqs_len {
        return Err(TokzipError::InvalidModel(format!(
            "freqs length {} does not match vocab_size + 1 ({freqs_len})",
            model.freqs.len()
        )));
    }
    if model.cdfs.len() != freqs_len + 1 {
        return Err(TokzipError::InvalidModel(format!(
            "cdfs length {} does not match vocab_size + 2 ({})",
            model.cdfs.len(),
            freqs_len + 1
        )));
    }
    let scale = 1u32 << model.prob_bits;
    if model.cum2sym.len() != scale as usize {
        return Err(TokzipError::InvalidModel(format!(
            "cum2sym length {} does not match scale {scale}",
            model.cum2sym.len()
        )));
    }
    if model.cdfs[0] != 0 {
        return Err(TokzipError::InvalidModel(format!(
            "cdfs[0] must be 0, got {}",
            model.cdfs[0]
        )));
    }
    if require_nonempty && model.cdfs[freqs_len] != scale {
        return Err(TokzipError::InvalidModel(format!(
            "frequency total {} does not match scale {scale}",
            model.cdfs[freqs_len]
        )));
    }
    Ok(())
}

fn encode_block<T: RansToken>(tokens: &[T], model: &FreqModel) -> Result<Vec<u8>, TokzipError> {
    validate_model(model, !tokens.is_empty())?;
    if tokens.is_empty() {
        return Ok(Vec::new());
    }

    let prob_bits = model.prob_bits;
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
            return Err(TokzipError::InvalidModel(format!(
                "token {tok} out of bounds for vocab_size {vocab_size}"
            )));
        }
        let tok_idx = tok as usize;
        let sym = if model.freqs[tok_idx] > 0 {
            tok_idx
        } else {
            if escape_freq == 0 {
                return Err(TokzipError::InvalidModel(format!(
                    "token {tok} has zero frequency and model has no escape symbol"
                )));
            }
            escapes_rev.push(tok);
            escape_sym
        };

        let freq = model.freqs[sym];
        let cdf = model.cdfs[sym];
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
        .map_err(|_| TokzipError::InvalidModel("escape count exceeds u32::MAX".to_string()))?;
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

fn decode_block<T: RansToken>(
    data: &[u8],
    num_tokens: usize,
    model: &FreqModel,
    out: &mut [T],
) -> Result<(), TokzipError> {
    if out.len() != num_tokens {
        return Err(TokzipError::CorruptBlock(0));
    }
    validate_model(model, num_tokens > 0)?;
    if num_tokens == 0 {
        return if data.is_empty() {
            Ok(())
        } else {
            Err(TokzipError::CorruptBlock(0))
        };
    }

    if data.len() < 4 {
        return Err(TokzipError::CorruptBlock(0));
    }
    let num_escapes = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if num_escapes > num_tokens {
        return Err(TokzipError::CorruptBlock(0));
    }
    let escape_bytes = num_escapes
        .checked_mul(T::BYTE_SIZE)
        .ok_or(TokzipError::CorruptBlock(0))?;
    let states_start = 4usize
        .checked_add(escape_bytes)
        .ok_or(TokzipError::CorruptBlock(0))?;
    let header_end = states_start
        .checked_add(16)
        .ok_or(TokzipError::CorruptBlock(0))?;
    if data.len() < header_end {
        return Err(TokzipError::CorruptBlock(0));
    }

    let escapes_bytes = &data[4..states_start];
    let states_bytes = &data[states_start..header_end];
    let words_bytes = &data[header_end..];
    if words_bytes.len() & 1 != 0 {
        return Err(TokzipError::CorruptBlock(0));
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
        return Err(TokzipError::CorruptBlock(0));
    }

    let has_escape = model.freqs[model.escape_sym() as usize] > 0;
    if !has_escape && num_escapes != 0 {
        return Err(TokzipError::CorruptBlock(0));
    }

    if has_escape {
        decode_lanes::<T, true>(model, states, escapes_bytes, words_bytes, out)
    } else {
        decode_lanes::<T, false>(model, states, escapes_bytes, words_bytes, out)
    }
}

#[inline(always)]
fn read_word(words_bytes: &[u8], word_pos: &mut usize) -> Result<u16, TokzipError> {
    let pos = *word_pos;
    if pos + 2 > words_bytes.len() {
        return Err(TokzipError::CorruptBlock(0));
    }
    let w = u16::from_le_bytes([words_bytes[pos], words_bytes[pos + 1]]);
    *word_pos = pos + 2;
    Ok(w)
}

#[inline(always)]
fn invalid_sym(sym: usize) -> TokzipError {
    TokzipError::InvalidModel(format!("cum2sym entry {sym} out of bounds"))
}

#[inline(always)]
fn resolve_token<T: RansToken, const HAS_ESCAPE: bool>(
    sym: usize,
    escape_sym: usize,
    vocab_size: u32,
    escapes_bytes: &[u8],
    esc_pos: &mut usize,
) -> Result<T, TokzipError> {
    if HAS_ESCAPE && sym == escape_sym {
        let tok = T::read_le(escapes_bytes, esc_pos)?;
        if tok.to_u32() >= vocab_size {
            return Err(TokzipError::CorruptBlock(0));
        }
        Ok(tok)
    } else {
        T::from_u32(sym as u32)
    }
}

#[inline(always)]
fn decode_lanes<T: RansToken, const HAS_ESCAPE: bool>(
    model: &FreqModel,
    states: [u32; 4],
    escapes_bytes: &[u8],
    words_bytes: &[u8],
    out: &mut [T],
) -> Result<(), TokzipError> {
    let prob_bits = model.prob_bits;
    let scale_mask = (1u32 << prob_bits) - 1;
    let vocab_size = model.vocab_size;
    let escape_sym = vocab_size as usize;
    let cum2sym = &model.cum2sym;
    let freqs = &model.freqs;
    let cdfs = &model.cdfs;

    let [mut s0, mut s1, mut s2, mut s3] = states;
    let mut word_pos = 0usize;
    let mut esc_pos = 0usize;

    let (chunks, remainder) = out.as_chunks_mut::<4>();
    for chunk in chunks {
        let slot0 = (s0 & scale_mask) as usize;
        let slot1 = (s1 & scale_mask) as usize;
        let slot2 = (s2 & scale_mask) as usize;
        let slot3 = (s3 & scale_mask) as usize;

        let sym0 = cum2sym[slot0] as usize;
        let sym1 = cum2sym[slot1] as usize;
        let sym2 = cum2sym[slot2] as usize;
        let sym3 = cum2sym[slot3] as usize;

        let f0 = *freqs.get(sym0).ok_or_else(|| invalid_sym(sym0))?;
        let f1 = *freqs.get(sym1).ok_or_else(|| invalid_sym(sym1))?;
        let f2 = *freqs.get(sym2).ok_or_else(|| invalid_sym(sym2))?;
        let f3 = *freqs.get(sym3).ok_or_else(|| invalid_sym(sym3))?;
        if f0 == 0 || f1 == 0 || f2 == 0 || f3 == 0 {
            return Err(TokzipError::InvalidModel(
                "cum2sym references zero-frequency symbol".to_string(),
            ));
        }

        s0 = f0 * (s0 >> prob_bits) + (slot0 as u32).wrapping_sub(cdfs[sym0]);
        s1 = f1 * (s1 >> prob_bits) + (slot1 as u32).wrapping_sub(cdfs[sym1]);
        s2 = f2 * (s2 >> prob_bits) + (slot2 as u32).wrapping_sub(cdfs[sym2]);
        s3 = f3 * (s3 >> prob_bits) + (slot3 as u32).wrapping_sub(cdfs[sym3]);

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

        chunk[0] = resolve_token::<T, HAS_ESCAPE>(
            sym0,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        chunk[1] = resolve_token::<T, HAS_ESCAPE>(
            sym1,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        chunk[2] = resolve_token::<T, HAS_ESCAPE>(
            sym2,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
        chunk[3] = resolve_token::<T, HAS_ESCAPE>(
            sym3,
            escape_sym,
            vocab_size,
            escapes_bytes,
            &mut esc_pos,
        )?;
    }

    let mut tail_states = [s0, s1, s2, s3];
    for (state, dst) in tail_states.iter_mut().zip(remainder) {
        let slot = (*state & scale_mask) as usize;
        let sym = cum2sym[slot] as usize;
        let freq = *freqs.get(sym).ok_or_else(|| invalid_sym(sym))?;
        if freq == 0 {
            return Err(TokzipError::InvalidModel(
                "cum2sym references zero-frequency symbol".to_string(),
            ));
        }
        *state = freq * (*state >> prob_bits) + (slot as u32).wrapping_sub(cdfs[sym]);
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
        return Err(TokzipError::CorruptBlock(0));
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
                matches!(err, TokzipError::CorruptBlock(_)),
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
                    Err(TokzipError::CorruptBlock(_)) => rejected += 1,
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
                    matches!(err, TokzipError::CorruptBlock(_)),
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
            TokzipError::CorruptBlock(_)
        ));

        // Non-empty payload when num_tokens == 0
        assert!(matches!(
            decode_block_u16(&[0u8; 4], 0, &model, &mut []).unwrap_err(),
            TokzipError::CorruptBlock(_)
        ));

        // Mismatched out.len()
        let mut short_out = vec![0u16; tokens.len() - 1];
        assert!(matches!(
            decode_block_u16(&encoded, tokens.len(), &model, &mut short_out).unwrap_err(),
            TokzipError::CorruptBlock(_)
        ));

        // Trailing extra byte (odd rans_words length) and trailing extra u16 word
        let mut odd_tail = encoded.clone();
        odd_tail.push(0);
        assert!(matches!(
            decode_block_u16(&odd_tail, tokens.len(), &model, &mut out).unwrap_err(),
            TokzipError::CorruptBlock(_)
        ));

        let mut extra_word = encoded.clone();
        extra_word.extend_from_slice(&0u16.to_le_bytes());
        assert!(matches!(
            decode_block_u16(&extra_word, tokens.len(), &model, &mut out).unwrap_err(),
            TokzipError::CorruptBlock(_)
        ));

        // Initial state < RANS_L (0x0000_FFFF)
        let mut low_state = encoded.clone();
        low_state[4..8].copy_from_slice(&0x0000_FFFFu32.to_le_bytes());
        assert!(matches!(
            decode_block_u16(&low_state, tokens.len(), &model, &mut out).unwrap_err(),
            TokzipError::CorruptBlock(_)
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
        assert!(matches!(err, TokzipError::InvalidModel(_)), "got {err:?}");

        // Encoding an out-of-vocab symbol (20) must return InvalidModel
        let err = encode_block_u16(&[20], &fast_model).unwrap_err();
        assert!(matches!(err, TokzipError::InvalidModel(_)), "got {err:?}");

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
        assert!(matches!(err, TokzipError::CorruptBlock(_)), "got {err:?}");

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
}
