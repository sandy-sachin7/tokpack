use std::cell::RefCell;

use crate::bigram_model::{
    BigramLzModel, BigramTable, BitReader, BitWriter, FastV2U16Tables, BASE_BKT, BASE_LIT, BASE_LZ,
    EVENT_VOCAB_SIZE, K_DIRECT, MAX_LZ_LEN, MIN_LZ_LEN,
};
use crate::rans::{decode_block_u16_fast, encode_block_u16, DecodeTable};
use crate::{Dtype, FreqModel, TokpackError, MAX_VOCAB_SIZE};

const HT3_BITS: usize = 13;
const HT3_SIZE: usize = 1 << HT3_BITS;
const HT3_MASK: usize = HT3_SIZE - 1;

const HT2_BITS: usize = 13;
const HT2_SIZE: usize = 1 << HT2_BITS;
const HT2_MASK: usize = HT2_SIZE - 1;

const MAX_LZ_DIST: usize = (1usize << 25) - 1;
const MAX_RETAINED_DECODE_SCRATCH: usize = 65_536;

/// Intermediate Stage 1 representation of an analyzed block prior to rANS entropy coding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedBlock {
    pub events: Vec<u16>,
    pub dist_codes: Vec<u16>,
    pub extra_bits: Vec<u8>,
}

mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

trait V2Token: Copy + PartialEq + private::Sealed {
    const DTYPE: Dtype;
    const MAX_VOCAB: u32;
    fn to_u32(self) -> u32;
    fn from_sym(val: u32) -> Self;
}

impl V2Token for u16 {
    const DTYPE: Dtype = Dtype::U16;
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
}

impl V2Token for u32 {
    const DTYPE: Dtype = Dtype::U32;
    const MAX_VOCAB: u32 = MAX_VOCAB_SIZE;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }

    #[inline(always)]
    fn from_sym(val: u32) -> Self {
        val
    }
}

struct AnalyzeScratch {
    ht3: Vec<[u32; 4]>,
    ht2: Vec<u32>,
}

impl AnalyzeScratch {
    fn new() -> Self {
        Self {
            ht3: vec![[u32::MAX; 4]; HT3_SIZE],
            ht2: vec![u32::MAX; HT2_SIZE],
        }
    }

    fn reset(&mut self) {
        self.ht3.fill([u32::MAX; 4]);
        self.ht2.fill(u32::MAX);
    }
}

thread_local! {
    static ANALYZE_SCRATCH: RefCell<AnalyzeScratch> = RefCell::new(AnalyzeScratch::new());
    static DECODE_SCRATCH: RefCell<(Vec<u16>, Vec<u16>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

#[cold]
#[inline(never)]
fn corrupt_block() -> TokpackError {
    TokpackError::CorruptBlock(0)
}

#[inline(always)]
fn hash3(a: u32, b: u32, c: u32) -> usize {
    let h = a
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(b.wrapping_mul(0x85EB_CA77))
        .wrapping_add(c.wrapping_mul(0xC2B2_AE3D));
    ((h ^ (h >> 16)) as usize) & HT3_MASK
}

#[inline(always)]
fn hash2(a: u32, b: u32) -> usize {
    let h = a
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(b.wrapping_mul(0x85EB_CA77));
    ((h ^ (h >> 16)) as usize) & HT2_MASK
}

#[inline(always)]
fn insert_pos<T: V2Token>(tokens: &[T], pos: usize, ht3: &mut [[u32; 4]], ht2: &mut [u32]) {
    let n = tokens.len();
    let p = pos as u32;
    if pos + 3 <= n {
        let h3 = hash3(
            tokens[pos].to_u32(),
            tokens[pos + 1].to_u32(),
            tokens[pos + 2].to_u32(),
        );
        let bucket = &mut ht3[h3];
        *bucket = [p, bucket[0], bucket[1], bucket[2]];
    }
    if pos + 2 <= n {
        let h2 = hash2(tokens[pos].to_u32(), tokens[pos + 1].to_u32());
        ht2[h2] = p;
    }
}

#[inline(always)]
fn emit_lz(
    events: &mut Vec<u16>,
    dist_codes: &mut Vec<u16>,
    bw: &mut BitWriter,
    ml: usize,
    dist: usize,
) {
    debug_assert!((MIN_LZ_LEN..=MAX_LZ_LEN).contains(&ml));
    debug_assert!((1..=MAX_LZ_DIST).contains(&dist));
    let code = dist.ilog2() as u16;
    let extra = (dist ^ (1usize << code)) as u32;
    events.push(BASE_LZ + (ml - MIN_LZ_LEN) as u16);
    dist_codes.push(code);
    bw.write_bits(extra, code as u8);
}

#[inline(always)]
fn emit_literal(
    tok: u32,
    tok_to_rank: &[u32],
    events: &mut Vec<u16>,
    bw: &mut BitWriter,
) -> Result<(), TokpackError> {
    let &rk = tok_to_rank.get(tok as usize).ok_or_else(|| {
        TokpackError::InvalidModel(format!(
            "token {tok} out of bounds for tok_to_rank (len {})",
            tok_to_rank.len()
        ))
    })?;
    if rk < K_DIRECT as u32 {
        events.push(BASE_LIT + rk as u16);
        return Ok(());
    }
    if rk >= MAX_VOCAB_SIZE {
        return Err(TokpackError::InvalidModel(format!(
            "token {tok} rank {rk} exceeds MAX_VOCAB_SIZE ({MAX_VOCAB_SIZE})"
        )));
    }
    let bl = 31 - rk.leading_zeros();
    let eb = bl - 2;
    let sub = (rk >> eb) & 3;
    let extra = rk & ((1u32 << eb) - 1);
    let idx = (bl - 10) * 4 + sub;
    events.push(BASE_BKT + idx as u16);
    bw.write_bits(extra, eb as u8);
    Ok(())
}

/// Analyzes a `u16` token block into Stage 1 events, distance bucket codes, and packed extra bits.
pub fn analyze_block_u16(
    tokens: &[u16],
    tok_to_rank: &[u32],
    bigram: &BigramTable,
) -> Result<AnalyzedBlock, TokpackError> {
    analyze_block_impl(tokens, tok_to_rank, bigram)
}

/// Analyzes a `u32` token block into Stage 1 events, distance bucket codes, and packed extra bits.
pub fn analyze_block_u32(
    tokens: &[u32],
    tok_to_rank: &[u32],
    bigram: &BigramTable,
) -> Result<AnalyzedBlock, TokpackError> {
    analyze_block_impl(tokens, tok_to_rank, bigram)
}

fn analyze_block_impl<T: V2Token>(
    tokens: &[T],
    tok_to_rank: &[u32],
    bigram: &BigramTable,
) -> Result<AnalyzedBlock, TokpackError> {
    if tokens.is_empty() {
        return Ok(AnalyzedBlock {
            events: Vec::new(),
            dist_codes: Vec::new(),
            extra_bits: Vec::new(),
        });
    }
    if tokens.len() >= u32::MAX as usize {
        return Err(TokpackError::InvalidModel(format!(
            "block length {} exceeds maximum u32::MAX - 1",
            tokens.len()
        )));
    }

    ANALYZE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.reset();
        let AnalyzeScratch { ht3, ht2 } = &mut *scratch;

        let n = tokens.len();
        let mut events = Vec::with_capacity(n);
        let mut dist_codes = Vec::with_capacity(n / 4);
        let mut bw = BitWriter::new();

        let mut pos = 0usize;
        while pos < n {
            // 1. Check 3+ token match in 4-way ht3
            let mut best_ml = 0usize;
            let mut best_dist = 0usize;
            if pos + 3 <= n {
                let t0 = tokens[pos].to_u32();
                let t1 = tokens[pos + 1].to_u32();
                let t2 = tokens[pos + 2].to_u32();
                let h3 = hash3(t0, t1, t2);
                let max_ml = MAX_LZ_LEN.min(n - pos);
                let bucket = ht3[h3];
                for &cand_u32 in &bucket {
                    if cand_u32 == u32::MAX {
                        break;
                    }
                    let cand = cand_u32 as usize;
                    let dist = pos - cand;
                    if dist > MAX_LZ_DIST {
                        continue;
                    }
                    if tokens[cand] == tokens[pos]
                        && tokens[cand + 1] == tokens[pos + 1]
                        && tokens[cand + 2] == tokens[pos + 2]
                    {
                        let mut ml = 3usize;
                        while ml < max_ml && tokens[cand + ml] == tokens[pos + ml] {
                            ml += 1;
                        }
                        if ml > best_ml || (ml == best_ml && dist < best_dist) {
                            best_ml = ml;
                            best_dist = dist;
                            if best_ml == max_ml {
                                break;
                            }
                        }
                    }
                }
            }

            if best_ml >= 3 {
                emit_lz(&mut events, &mut dist_codes, &mut bw, best_ml, best_dist);
                for i in pos..pos + best_ml {
                    insert_pos(tokens, i, ht3, ht2);
                }
                pos += best_ml;
                continue;
            }

            // 2. Check short-distance 2-token match in direct-mapped ht2
            let mut cached_r0: Option<Option<u16>> = None;
            if pos > 0 && pos + 2 <= n {
                let t0 = tokens[pos].to_u32();
                let t1 = tokens[pos + 1].to_u32();
                let h2 = hash2(t0, t1);
                let cand_u32 = ht2[h2];
                if cand_u32 != u32::MAX {
                    let cand = cand_u32 as usize;
                    let dist = pos - cand;
                    if dist < 1024
                        && tokens[cand] == tokens[pos]
                        && tokens[cand + 1] == tokens[pos + 1]
                    {
                        let r0 = bigram.lookup_rank(tokens[pos - 1].to_u32(), t0);
                        cached_r0 = Some(r0);
                        let take_lz2 = match r0 {
                            Some(r) if r <= 4 => {
                                let r1 = bigram.lookup_rank(t0, t1);
                                r1.unwrap_or(u16::MAX) > 4
                            }
                            _ => true,
                        };
                        if take_lz2 {
                            emit_lz(&mut events, &mut dist_codes, &mut bw, 2, dist);
                            insert_pos(tokens, pos, ht3, ht2);
                            insert_pos(tokens, pos + 1, ht3, ht2);
                            pos += 2;
                            continue;
                        }
                    }
                }
            }

            // 3. Emit bigram rank (0..64) or frequency-ranked literal (80..1160)
            let r0 = if pos > 0 {
                match cached_r0 {
                    Some(r) => r,
                    None => bigram.lookup_rank(tokens[pos - 1].to_u32(), tokens[pos].to_u32()),
                }
            } else {
                None
            };

            if let Some(r) = r0 {
                events.push(r);
            } else {
                emit_literal(tokens[pos].to_u32(), tok_to_rank, &mut events, &mut bw)?;
            }

            insert_pos(tokens, pos, ht3, ht2);
            pos += 1;
        }

        Ok(AnalyzedBlock {
            events,
            dist_codes,
            extra_bits: bw.finish(),
        })
    })
}

/// Entropy-codes an [`AnalyzedBlock`] into the Layer 1.5 wire format.
pub fn encode_analyzed_block(
    analyzed: &AnalyzedBlock,
    ev_model: &FreqModel,
    dist_model: &FreqModel,
) -> Result<Vec<u8>, TokpackError> {
    if analyzed.events.is_empty() {
        if !analyzed.dist_codes.is_empty() || !analyzed.extra_bits.is_empty() {
            return Err(TokpackError::InvalidModel(
                "empty events with non-empty dist_codes or extra_bits".to_string(),
            ));
        }
        return Ok(Vec::new());
    }

    let mut lz_count = 0usize;
    for &ev in &analyzed.events {
        if ev >= EVENT_VOCAB_SIZE as u16 {
            return Err(TokpackError::InvalidModel(format!(
                "event {ev} exceeds EVENT_VOCAB_SIZE ({EVENT_VOCAB_SIZE})"
            )));
        }
        if (BASE_LZ..BASE_LIT).contains(&ev) {
            lz_count += 1;
        }
    }
    if lz_count != analyzed.dist_codes.len() {
        return Err(TokpackError::InvalidModel(format!(
            "LZ event count {lz_count} does not match dist_codes length {}",
            analyzed.dist_codes.len()
        )));
    }
    if let Some(&bad_code) = analyzed.dist_codes.iter().find(|&&c| c > 24) {
        return Err(TokpackError::InvalidModel(format!(
            "dist_code {bad_code} exceeds maximum 24"
        )));
    }

    let ev_rans = encode_block_u16(&analyzed.events, ev_model)?;
    let dist_rans = encode_block_u16(&analyzed.dist_codes, dist_model)?;

    let num_events = u32::try_from(analyzed.events.len())
        .map_err(|_| TokpackError::InvalidModel("num_events exceeds u32::MAX".to_string()))?;
    let num_lz = u32::try_from(analyzed.dist_codes.len())
        .map_err(|_| TokpackError::InvalidModel("num_lz exceeds u32::MAX".to_string()))?;
    let ev_rans_len = u32::try_from(ev_rans.len())
        .map_err(|_| TokpackError::InvalidModel("ev_rans_len exceeds u32::MAX".to_string()))?;
    let dist_rans_len = u32::try_from(dist_rans.len())
        .map_err(|_| TokpackError::InvalidModel("dist_rans_len exceeds u32::MAX".to_string()))?;

    let total_len = 16 + ev_rans.len() + dist_rans.len() + analyzed.extra_bits.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&num_events.to_le_bytes());
    out.extend_from_slice(&num_lz.to_le_bytes());
    out.extend_from_slice(&ev_rans_len.to_le_bytes());
    out.extend_from_slice(&dist_rans_len.to_le_bytes());
    out.extend_from_slice(&ev_rans);
    out.extend_from_slice(&dist_rans);
    out.extend_from_slice(&analyzed.extra_bits);
    Ok(out)
}

/// Decodes a Layer 1.5 compressed `u16` block into `out`.
pub fn decode_block_v2_u16(
    data: &[u8],
    num_tokens: usize,
    model: &BigramLzModel,
    out: &mut [u16],
) -> Result<(), TokpackError> {
    decode_block_v2_impl(data, num_tokens, model, out)
}

/// Decodes a Layer 1.5 compressed `u16` block using pre-validated immutable `FastV2U16Tables`.
pub fn decode_block_v2_u16_fast(
    data: &[u8],
    num_tokens: usize,
    ev_table: &DecodeTable,
    dist_table: Option<&DecodeTable>,
    tables: &FastV2U16Tables,
    out: &mut [u16],
) -> Result<(), TokpackError> {
    if out.len() != num_tokens {
        return Err(corrupt_block());
    }
    if num_tokens == 0 {
        return if data.is_empty() {
            Ok(())
        } else {
            Err(corrupt_block())
        };
    }

    let parsed = parse_v2_block_header(data, num_tokens)?;
    let dist_table = if parsed.num_lz > 0 {
        Some(dist_table.ok_or_else(corrupt_block)?)
    } else {
        None
    };

    decode_v2_rans_and_stage2(&parsed, ev_table, dist_table, |events, dist_codes| {
        decode_stage2_u16_fast(
            events,
            dist_codes,
            parsed.extra_bytes,
            num_tokens,
            tables,
            out,
        )
    })
}

/// Decodes a Layer 1.5 compressed `u32` block into `out`.
pub fn decode_block_v2_u32(
    data: &[u8],
    num_tokens: usize,
    model: &BigramLzModel,
    out: &mut [u32],
) -> Result<(), TokpackError> {
    decode_block_v2_impl(data, num_tokens, model, out)
}

fn resize_scratch_exact(buf: &mut Vec<u16>, len: usize) {
    if buf.capacity() < len {
        buf.clear();
        buf.reserve_exact(len);
    }
    buf.resize(len, 0);
}

struct ParsedV2Block<'a> {
    num_events: usize,
    num_lz: usize,
    ev_bytes: &'a [u8],
    dist_bytes: &'a [u8],
    extra_bytes: &'a [u8],
}

#[inline(always)]
fn parse_v2_block_header(
    data: &[u8],
    num_tokens: usize,
) -> Result<ParsedV2Block<'_>, TokpackError> {
    if data.len() < 16 {
        return Err(corrupt_block());
    }
    let num_events = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let num_lz = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let ev_rans_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let dist_rans_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;

    if num_events == 0 || num_events > num_tokens || num_lz > num_events {
        return Err(corrupt_block());
    }
    let min_tokens = num_events.saturating_add(num_lz.saturating_mul(MIN_LZ_LEN - 1));
    let max_tokens = num_events.saturating_add(num_lz.saturating_mul(MAX_LZ_LEN - 1));
    if num_tokens < min_tokens || num_tokens > max_tokens {
        return Err(corrupt_block());
    }
    if ev_rans_len < 20 {
        return Err(corrupt_block());
    }
    if (num_lz == 0 && dist_rans_len != 0) || (num_lz > 0 && dist_rans_len < 20) {
        return Err(corrupt_block());
    }
    let ev_end = 16usize.checked_add(ev_rans_len).ok_or_else(corrupt_block)?;
    let dist_end = ev_end
        .checked_add(dist_rans_len)
        .ok_or_else(corrupt_block)?;
    if dist_end > data.len() {
        return Err(corrupt_block());
    }

    Ok(ParsedV2Block {
        num_events,
        num_lz,
        ev_bytes: &data[16..ev_end],
        dist_bytes: &data[ev_end..dist_end],
        extra_bytes: &data[dist_end..],
    })
}

#[inline(always)]
fn decode_v2_rans_and_stage2<F>(
    parsed: &ParsedV2Block<'_>,
    ev_table: &DecodeTable,
    dist_table: Option<&DecodeTable>,
    stage2: F,
) -> Result<(), TokpackError>
where
    F: FnOnce(&[u16], &[u16]) -> Result<(), TokpackError>,
{
    let run = |events: &mut [u16], dist_codes: &mut [u16]| -> Result<(), TokpackError> {
        decode_block_u16_fast(parsed.ev_bytes, parsed.num_events, ev_table, events)?;
        if let Some(dt) = dist_table {
            decode_block_u16_fast(parsed.dist_bytes, parsed.num_lz, dt, dist_codes)?;
        }
        stage2(events, dist_codes)
    };

    if parsed.num_events > MAX_RETAINED_DECODE_SCRATCH {
        let mut events = Vec::new();
        events
            .try_reserve_exact(parsed.num_events)
            .map_err(|_| corrupt_block())?;
        events.resize(parsed.num_events, 0);
        let mut dist_codes = Vec::new();
        dist_codes
            .try_reserve_exact(parsed.num_lz)
            .map_err(|_| corrupt_block())?;
        dist_codes.resize(parsed.num_lz, 0);
        return run(&mut events, &mut dist_codes);
    }

    DECODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (events, dist_codes) = &mut *scratch;
        resize_scratch_exact(events, parsed.num_events);
        resize_scratch_exact(dist_codes, parsed.num_lz);
        run(events, dist_codes)
    })
}

#[inline(always)]
fn write_checked_tok<T: V2Token>(
    tok: u32,
    vocab_size: u32,
    out: &mut [T],
    pos: &mut usize,
) -> Result<(), TokpackError> {
    if tok >= vocab_size || *pos >= out.len() {
        return Err(corrupt_block());
    }
    out[*pos] = T::from_sym(tok);
    *pos += 1;
    Ok(())
}

fn decode_block_v2_impl<T: V2Token>(
    data: &[u8],
    num_tokens: usize,
    model: &BigramLzModel,
    out: &mut [T],
) -> Result<(), TokpackError> {
    if out.len() != num_tokens {
        return Err(corrupt_block());
    }
    if model.dtype != T::DTYPE {
        return Err(TokpackError::InvalidModel(format!(
            "model dtype {:?} does not match expected {:?}",
            model.dtype,
            T::DTYPE
        )));
    }
    if model.vocab_size > T::MAX_VOCAB {
        return Err(TokpackError::InvalidModel(format!(
            "vocab_size {} exceeds maximum {}",
            model.vocab_size,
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

    let parsed = parse_v2_block_header(data, num_tokens)?;
    let ev_table = model.ev_table.as_ref().ok_or_else(corrupt_block)?;
    let dist_table = if parsed.num_lz > 0 {
        Some(model.dist_table.as_ref().ok_or_else(corrupt_block)?)
    } else {
        None
    };

    decode_v2_rans_and_stage2(&parsed, ev_table, dist_table, |events, dist_codes| {
        decode_stage2(
            events,
            dist_codes,
            parsed.extra_bytes,
            num_tokens,
            model,
            out,
        )
    })
}

fn decode_stage2_u16_fast(
    events: &[u16],
    dist_codes: &[u16],
    extra_bytes: &[u8],
    num_tokens: usize,
    tables: &FastV2U16Tables,
    out: &mut [u16],
) -> Result<(), TokpackError> {
    assert_eq!(out.len(), num_tokens);

    let rank_to_tok = tables.rank_to_tok_u16();
    let entries = tables.entries_u16();
    let packed_rows = tables.packed_rows();

    let mut br = BitReader::new(extra_bytes);
    let mut pos = 0usize;
    let mut lz_idx = 0usize;
    let mut prev = 0usize;

    for &ev in events {
        if ev >= BASE_LIT {
            if ev < BASE_BKT {
                if pos >= num_tokens {
                    return Err(corrupt_block());
                }
                let rk = (ev - BASE_LIT) as usize;
                let &tok = rank_to_tok.get(rk).ok_or_else(corrupt_block)?;
                out[pos] = tok;
                pos += 1;
                prev = tok as usize;
            } else if ev < EVENT_VOCAB_SIZE as u16 {
                if pos >= num_tokens {
                    return Err(corrupt_block());
                }
                let idx = u32::from(ev - BASE_BKT);
                let bl = 10 + (idx >> 2);
                let sub = idx & 3;
                let eb = bl - 2;
                let extra = br.read_bits(eb as u8)?;
                let rk = (((4 | sub) << eb) | extra) as usize;
                let &tok = rank_to_tok.get(rk).ok_or_else(corrupt_block)?;
                out[pos] = tok;
                pos += 1;
                prev = tok as usize;
            } else {
                return Err(corrupt_block());
            }
        } else if ev < BASE_LZ {
            if pos == 0 || pos >= num_tokens {
                return Err(corrupt_block());
            }
            let packed = packed_rows[prev];
            let len = (packed & 0x7F) as usize;
            let r = ev as usize;
            if r >= len {
                return Err(corrupt_block());
            }
            let start = (packed >> 7) as usize;
            let tok = entries[start + r];
            out[pos] = tok;
            pos += 1;
            prev = tok as usize;
        } else {
            let ml = (ev - BASE_LZ) as usize + MIN_LZ_LEN;
            let &code = dist_codes.get(lz_idx).ok_or_else(corrupt_block)?;
            lz_idx += 1;
            if code > 24 {
                return Err(corrupt_block());
            }
            let extra = br.read_bits(code as u8)?;
            let dist = (1usize << code) | (extra as usize);
            if dist == 0 || dist > pos || ml > num_tokens - pos {
                return Err(corrupt_block());
            }
            let src = pos - dist;
            if dist >= ml {
                out.copy_within(src..src + ml, pos);
            } else {
                // Overlapping run-length match: each token reads the token written `dist` steps earlier.
                for k in 0..ml {
                    out[pos + k] = out[src + k];
                }
            }
            pos += ml;
            prev = out[pos - 1] as usize;
        }
    }

    if pos != num_tokens || lz_idx != dist_codes.len() {
        return Err(corrupt_block());
    }
    br.finish()?;
    Ok(())
}

fn decode_stage2<T: V2Token>(
    events: &[u16],
    dist_codes: &[u16],
    extra_bytes: &[u8],
    num_tokens: usize,
    model: &BigramLzModel,
    out: &mut [T],
) -> Result<(), TokpackError> {
    assert_eq!(out.len(), num_tokens);

    let vocab_size = model.vocab_size;
    let rank_to_tok = &model.rank_to_tok;
    let entries = &model.bigram.entries;
    let row_start = &model.bigram.row_start;
    let row_len = &model.bigram.row_len;

    let mut br = BitReader::new(extra_bytes);
    let mut pos = 0usize;
    let mut lz_idx = 0usize;

    for &ev in events {
        if ev < BASE_LZ {
            if pos == 0 || pos >= num_tokens {
                return Err(corrupt_block());
            }
            let prev = out[pos - 1].to_u32() as usize;
            let len = *row_len.get(prev).ok_or_else(corrupt_block)? as usize;
            let r = ev as usize;
            if r >= len {
                return Err(corrupt_block());
            }
            let start = *row_start.get(prev).ok_or_else(corrupt_block)? as usize;
            let &tok = start
                .checked_add(r)
                .and_then(|idx| entries.get(idx))
                .ok_or_else(corrupt_block)?;
            write_checked_tok(tok, vocab_size, out, &mut pos)?;
        } else if ev < BASE_LIT {
            let ml = (ev - BASE_LZ) as usize + MIN_LZ_LEN;
            let &code = dist_codes.get(lz_idx).ok_or_else(corrupt_block)?;
            lz_idx += 1;
            if code > 24 {
                return Err(corrupt_block());
            }
            let extra = br.read_bits(code as u8)?;
            let dist = (1usize << code) | (extra as usize);
            if dist == 0 || dist > pos || ml > num_tokens - pos {
                return Err(corrupt_block());
            }
            let src = pos - dist;
            if dist >= ml {
                out.copy_within(src..src + ml, pos);
            } else {
                // Overlapping run-length match: each token reads the token written `dist` steps earlier.
                for k in 0..ml {
                    out[pos + k] = out[src + k];
                }
            }
            pos += ml;
        } else if ev < BASE_BKT {
            let rk = (ev - BASE_LIT) as usize;
            let &tok = rank_to_tok.get(rk).ok_or_else(corrupt_block)?;
            write_checked_tok(tok, vocab_size, out, &mut pos)?;
        } else if ev < EVENT_VOCAB_SIZE as u16 {
            let idx = u32::from(ev - BASE_BKT);
            let bl = 10 + (idx >> 2);
            let sub = idx & 3;
            let eb = bl - 2;
            let extra = br.read_bits(eb as u8)?;
            let rk = (((4 | sub) << eb) | extra) as usize;
            let &tok = rank_to_tok.get(rk).ok_or_else(corrupt_block)?;
            write_checked_tok(tok, vocab_size, out, &mut pos)?;
        } else {
            return Err(corrupt_block());
        }
    }

    if pos != num_tokens || lz_idx != dist_codes.len() {
        return Err(corrupt_block());
    }
    br.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigram_model::{
        BitWriter, BASE_BKT, BASE_LIT, BASE_LZ, DIST_VOCAB_SIZE, EVENT_VOCAB_SIZE, MAX_LZ_LEN,
        MIN_LZ_LEN, V2_DIST_PROB_BITS, V2_EV_PROB_BITS,
    };
    use crate::rans::encode_block_u16;
    use crate::Dtype;

    fn build_rank_tables(vocab_size: u32, counts: &[u64]) -> (Vec<u32>, Vec<u32>) {
        let mut order: Vec<u32> = (0..vocab_size).collect();
        order
            .sort_unstable_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
        let mut tok_to_rank = vec![u32::MAX; vocab_size as usize];
        for (rk, &tok) in order.iter().enumerate() {
            tok_to_rank[tok as usize] = rk as u32;
        }
        (order, tok_to_rank)
    }

    fn build_manual_bigram(vocab_size: u32, rows: &[(u32, &[u32])]) -> BigramTable {
        let mut entries = Vec::new();
        let mut row_start = vec![0u32; vocab_size as usize];
        let mut row_len = vec![0u8; vocab_size as usize];
        for &(prev, succs) in rows {
            row_start[prev as usize] = entries.len() as u32;
            row_len[prev as usize] = succs.len() as u8;
            entries.extend_from_slice(succs);
        }
        BigramTable {
            entries,
            row_start,
            row_len,
        }
    }

    fn build_model_from_analyzed(
        dtype: Dtype,
        vocab_size: u32,
        rank_to_tok: Vec<u32>,
        bigram: BigramTable,
        analyzed: &AnalyzedBlock,
    ) -> BigramLzModel {
        let ev_model =
            FreqModel::from_tokens_u16(&analyzed.events, EVENT_VOCAB_SIZE, V2_EV_PROB_BITS)
                .expect("ev_model should build");
        let dist_model =
            FreqModel::from_tokens_u16(&analyzed.dist_codes, DIST_VOCAB_SIZE, V2_DIST_PROB_BITS)
                .expect("dist_model should build");
        BigramLzModel::new(dtype, vocab_size, rank_to_tok, bigram, ev_model, dist_model)
            .expect("BigramLzModel should build")
    }

    #[test]
    fn test_v2_roundtrip_realistic_text_like_u16() {
        let vocab_size = 5_000u32;
        let mut tokens = Vec::with_capacity(4096);
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let phrase_a: [u16; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        let phrase_b: [u16; 6] = [5, 6, 7, 8, 9, 10];
        let bigram_chain: [u16; 4] = [1, 2, 3, 4];

        while tokens.len() < 4096 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sel = (rng >> 32) % 100;
            if sel < 30 {
                let take = phrase_a.len().min(4096 - tokens.len());
                tokens.extend_from_slice(&phrase_a[..take]);
            } else if sel < 50 {
                let take = phrase_b.len().min(4096 - tokens.len());
                tokens.extend_from_slice(&phrase_b[..take]);
            } else if sel < 75 {
                let take = bigram_chain.len().min(4096 - tokens.len());
                tokens.extend_from_slice(&bigram_chain[..take]);
            } else {
                // Zipfian-like distribution including ranks >= 1024 (bucketed literals)
                let u = ((rng >> 48) as u32) % 1000;
                let tok = if u < 600 {
                    (u % 100) as u16
                } else if u < 900 {
                    100 + (u % 900) as u16
                } else {
                    1024 + ((rng >> 16) as u32 % (vocab_size - 1024)) as u16
                };
                tokens.push(tok);
            }
        }
        assert_eq!(tokens.len(), 4096);

        let mut counts = vec![1u64; vocab_size as usize];
        for &t in &tokens {
            counts[t as usize] += 100;
        }
        let (rank_to_tok, tok_to_rank) = build_rank_tables(vocab_size, &counts);
        let bigram = build_manual_bigram(
            vocab_size,
            &[(1, &[2, 10]), (2, &[3]), (3, &[4]), (10, &[20])],
        );

        let analyzed = analyze_block_u16(&tokens, &tok_to_rank, &bigram).unwrap();
        let model =
            build_model_from_analyzed(Dtype::U16, vocab_size, rank_to_tok, bigram, &analyzed);
        let encoded = encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();

        let mut decoded = vec![0u16; tokens.len()];
        decode_block_v2_u16(&encoded, tokens.len(), &model, &mut decoded).unwrap();
        assert_eq!(decoded, tokens);

        // Must compress strictly smaller than Order-0 rANS on this text-like block.
        let o0_model = FreqModel::from_tokens_u16(&tokens, vocab_size, 14).unwrap();
        let o0_encoded = encode_block_u16(&tokens, &o0_model).unwrap();
        assert!(
            encoded.len() < o0_encoded.len(),
            "expected v2 ({}) < order-0 ({})",
            encoded.len(),
            o0_encoded.len()
        );
    }

    #[test]
    fn test_v2_overlapping_lz_run_length() {
        let vocab_size = 128u32;
        let mut counts = vec![1u64; vocab_size as usize];
        counts[7] = 5000;
        counts[9] = 5000;
        counts[42] = 5000;
        let (rank_to_tok, tok_to_rank) = build_rank_tables(vocab_size, &counts);
        let empty_bigram = build_manual_bigram(vocab_size, &[]);

        // Case 1: alternating [7, 9, 7, 9, ...] -> dist = 2, ml = 17
        let alt: Vec<u16> = (0..4096).map(|i| if i % 2 == 0 { 7 } else { 9 }).collect();
        let analyzed_alt = analyze_block_u16(&alt, &tok_to_rank, &empty_bigram).unwrap();
        assert!(analyzed_alt.dist_codes.contains(&1));
        assert!(analyzed_alt
            .events
            .contains(&(BASE_LZ + (MAX_LZ_LEN - MIN_LZ_LEN) as u16)));
        let model_alt = build_model_from_analyzed(
            Dtype::U16,
            vocab_size,
            rank_to_tok.clone(),
            empty_bigram.clone(),
            &analyzed_alt,
        );
        let enc_alt =
            encode_analyzed_block(&analyzed_alt, &model_alt.ev_model, &model_alt.dist_model)
                .unwrap();
        let mut dec_alt = vec![0u16; alt.len()];
        decode_block_v2_u16(&enc_alt, alt.len(), &model_alt, &mut dec_alt).unwrap();
        assert_eq!(dec_alt, alt);

        // Case 2: constant [42; 4096] -> dist = 1, ml = 17
        let constant = vec![42u16; 4096];
        let analyzed_const = analyze_block_u16(&constant, &tok_to_rank, &empty_bigram).unwrap();
        assert!(analyzed_const.dist_codes.contains(&0));
        assert!(analyzed_const
            .events
            .contains(&(BASE_LZ + (MAX_LZ_LEN - MIN_LZ_LEN) as u16)));
        let model_const = build_model_from_analyzed(
            Dtype::U16,
            vocab_size,
            rank_to_tok,
            empty_bigram,
            &analyzed_const,
        );
        let enc_const = encode_analyzed_block(
            &analyzed_const,
            &model_const.ev_model,
            &model_const.dist_model,
        )
        .unwrap();
        let mut dec_const = vec![0u16; constant.len()];
        decode_block_v2_u16(&enc_const, constant.len(), &model_const, &mut dec_const).unwrap();
        assert_eq!(dec_const, constant);
    }

    #[test]
    fn test_v2_edge_lengths_and_empty() {
        let vocab_size = 2_048u32;
        let counts: Vec<u64> = (0..vocab_size).map(|i| u64::from(vocab_size - i)).collect();
        let (rank_to_tok, tok_to_rank) = build_rank_tables(vocab_size, &counts);
        let bigram = build_manual_bigram(vocab_size, &[(10, &[20, 30])]);

        for &len in &[0usize, 1, 2, 3, 5, 17, 4095, 4096] {
            let tokens_u16: Vec<u16> = (0..len)
                .map(|i| match i % 7 {
                    0 => 10,
                    1 => 20,
                    2 => 10,
                    3 => 20,
                    _ => (1050 + (i % 500)) as u16,
                })
                .collect();
            let analyzed = analyze_block_u16(&tokens_u16, &tok_to_rank, &bigram).unwrap();
            let model = build_model_from_analyzed(
                Dtype::U16,
                vocab_size,
                rank_to_tok.clone(),
                bigram.clone(),
                &analyzed,
            );
            let encoded =
                encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();
            if len == 0 {
                assert!(encoded.is_empty());
            }
            let mut decoded = vec![0u16; len];
            decode_block_v2_u16(&encoded, len, &model, &mut decoded).unwrap();
            assert_eq!(decoded, tokens_u16, "u16 mismatch at len={len}");

            let tokens_u32: Vec<u32> = tokens_u16.iter().copied().map(u32::from).collect();
            let analyzed32 = analyze_block_u32(&tokens_u32, &tok_to_rank, &bigram).unwrap();
            let model32 = build_model_from_analyzed(
                Dtype::U32,
                vocab_size,
                rank_to_tok.clone(),
                bigram.clone(),
                &analyzed32,
            );
            let encoded32 =
                encode_analyzed_block(&analyzed32, &model32.ev_model, &model32.dist_model).unwrap();
            let mut decoded32 = vec![0u32; len];
            decode_block_v2_u32(&encoded32, len, &model32, &mut decoded32).unwrap();
            assert_eq!(decoded32, tokens_u32, "u32 mismatch at len={len}");
        }
    }

    #[test]
    fn test_v2_u32_large_vocab_roundtrip() {
        let vocab_size = 128_256u32;
        let rank_to_tok: Vec<u32> = (0..vocab_size).collect();
        let tok_to_rank: Vec<u32> = (0..vocab_size).collect();
        let bigram = build_manual_bigram(vocab_size, &[(70_000, &[70_001, 128_000])]);

        let mut tokens = Vec::with_capacity(4096);
        let phrase = [80_000u32, 80_001, 128_255, 90_000, 90_001];
        for i in 0..4096 {
            let tok = match i % 20 {
                0..=4 => phrase[i % 5],
                5 => 70_000,
                6 => 70_001,
                7 => (i as u32) % 500,
                _ => 65_536 + ((i as u32 * 97) % (vocab_size - 65_536)),
            };
            tokens.push(tok);
        }

        let analyzed = analyze_block_u32(&tokens, &tok_to_rank, &bigram).unwrap();
        assert!(analyzed.events.iter().any(|&e| e < BASE_LZ));
        assert!(analyzed
            .events
            .iter()
            .any(|&e| (BASE_LZ..BASE_LIT).contains(&e)));
        assert!(analyzed
            .events
            .iter()
            .any(|&e| (BASE_LIT..BASE_BKT).contains(&e)));
        assert!(analyzed.events.iter().any(|&e| e >= BASE_BKT));

        let model =
            build_model_from_analyzed(Dtype::U32, vocab_size, rank_to_tok, bigram, &analyzed);
        let encoded = encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();

        let mut decoded = vec![0u32; tokens.len()];
        decode_block_v2_u32(&encoded, tokens.len(), &model, &mut decoded).unwrap();
        assert_eq!(decoded, tokens);

        let mut wrong_out = vec![0u16; tokens.len()];
        assert!(matches!(
            decode_block_v2_u16(&encoded, tokens.len(), &model, &mut wrong_out),
            Err(TokpackError::InvalidModel(_))
        ));
    }

    #[test]
    fn test_v2_zero_lz_block_roundtrip() {
        let vocab_size = 2_048u32;
        let rank_to_tok: Vec<u32> = (0..vocab_size).collect();
        let tok_to_rank: Vec<u32> = (0..vocab_size).collect();
        let bigram = build_manual_bigram(vocab_size, &[]);
        let tokens: Vec<u16> = (0..512u16).collect();

        let analyzed = analyze_block_u16(&tokens, &tok_to_rank, &bigram).unwrap();
        assert!(analyzed.dist_codes.is_empty());
        assert_eq!(analyzed.events.len(), tokens.len());

        let model =
            build_model_from_analyzed(Dtype::U16, vocab_size, rank_to_tok, bigram, &analyzed);
        assert!(model.dist_table.is_none());

        let encoded = encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();
        let dist_rans_len = u32::from_le_bytes(encoded[12..16].try_into().unwrap());
        assert_eq!(dist_rans_len, 0);

        let mut decoded = vec![0u16; tokens.len()];
        decode_block_v2_u16(&encoded, tokens.len(), &model, &mut decoded).unwrap();
        assert_eq!(decoded, tokens);

        let mut bad_lz = encoded;
        bad_lz[4..8].copy_from_slice(&1u32.to_le_bytes());
        let err = decode_block_v2_u16(&bad_lz, tokens.len(), &model, &mut decoded).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptBlock(_)), "got {err:?}");
    }

    #[test]
    fn test_v2_hash_collision_safety() {
        let a0 = 1u32;
        let b0 = 2u32;
        let c0 = 3u32;
        let target_h3 = hash3(a0, b0, c0);
        let mut c1 = 4u32;
        while hash3(a0, b0, c1) != target_h3 {
            c1 += 1;
        }
        assert_ne!(c0, c1);

        let x0 = 10u32;
        let y0 = 11u32;
        let target_h2 = hash2(x0, y0);
        let mut y1 = 12u32;
        while hash2(x0, y1) != target_h2 {
            y1 += 1;
        }
        assert_ne!(y0, y1);

        let vocab_size = 100_000u32;
        let rank_to_tok: Vec<u32> = (0..vocab_size).collect();
        let tok_to_rank: Vec<u32> = (0..vocab_size).collect();
        let bigram = build_manual_bigram(vocab_size, &[]);

        let mut tokens = vec![a0, b0, c0, 999, a0, b0, c1, 998, x0, y0, 997, x0, y1];
        for i in 100..9_500u32 {
            tokens.push(i);
            tokens.push(i + 1);
            tokens.push(i + 2);
        }

        let analyzed = analyze_block_u32(&tokens, &tok_to_rank, &bigram).unwrap();
        let model =
            build_model_from_analyzed(Dtype::U32, vocab_size, rank_to_tok, bigram, &analyzed);
        let encoded = encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();
        let mut decoded = vec![0u32; tokens.len()];
        decode_block_v2_u32(&encoded, tokens.len(), &model, &mut decoded).unwrap();
        assert_eq!(decoded, tokens);
    }

    #[test]
    fn test_v2_rejects_malformed_block_payloads() {
        let vocab_size = 2_048u32;
        let rank_to_tok: Vec<u32> = (0..1_200u32).collect();
        let bigram = build_manual_bigram(vocab_size, &[(5, &[6])]);

        let make_payload = |events: &[u16], dist_codes: &[u16], extra_bits: &[u8]| {
            let mut ev_counts = vec![1u64; EVENT_VOCAB_SIZE as usize];
            for &e in events {
                if (e as u32) < EVENT_VOCAB_SIZE {
                    ev_counts[e as usize] += 100;
                }
            }
            let ev_model = FreqModel::from_counts(&ev_counts, V2_EV_PROB_BITS).unwrap();
            let dist_model = if dist_codes.is_empty() {
                FreqModel::from_counts(&[1u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS)
                    .unwrap()
            } else {
                let mut d_counts = vec![1u64; DIST_VOCAB_SIZE as usize];
                for &d in dist_codes {
                    if (d as u32) < DIST_VOCAB_SIZE {
                        d_counts[d as usize] += 100;
                    }
                }
                FreqModel::from_counts(&d_counts, V2_DIST_PROB_BITS).unwrap()
            };
            let model = BigramLzModel::new(
                Dtype::U16,
                vocab_size,
                rank_to_tok.clone(),
                bigram.clone(),
                ev_model,
                dist_model,
            )
            .unwrap();
            let ev_rans = encode_block_u16(events, &model.ev_model).unwrap();
            let dist_rans = encode_block_u16(dist_codes, &model.dist_model).unwrap();

            let mut out = Vec::new();
            out.extend_from_slice(&(events.len() as u32).to_le_bytes());
            out.extend_from_slice(&(dist_codes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(ev_rans.len() as u32).to_le_bytes());
            out.extend_from_slice(&(dist_rans.len() as u32).to_le_bytes());
            out.extend_from_slice(&ev_rans);
            out.extend_from_slice(&dist_rans);
            out.extend_from_slice(extra_bits);
            (model, out)
        };

        let assert_corrupt =
            |data: &[u8], num_tokens: usize, model: &BigramLzModel, label: &str| {
                let mut out = vec![0u16; num_tokens];
                let err = decode_block_v2_u16(data, num_tokens, model, &mut out).unwrap_err();
                assert!(
                    matches!(err, TokpackError::CorruptBlock(_)),
                    "{label}: expected CorruptBlock, got {err:?}"
                );
            };

        let (base_model, base_bytes) = make_payload(&[BASE_LIT + 5, 0, BASE_LIT + 5], &[], &[]);

        // 1. Wrong out.len()
        let mut wrong_out = vec![0u16; 2];
        assert!(matches!(
            decode_block_v2_u16(&base_bytes, 3, &base_model, &mut wrong_out),
            Err(TokpackError::CorruptBlock(_))
        ));

        // 2. Non-empty bytes for num_tokens == 0
        assert_corrupt(&[0u8], 0, &base_model, "non-empty for 0 tokens");

        // 3. Truncated headers & streams
        for trunc in [0usize, 1, 8, 15, 16, base_bytes.len() - 1] {
            assert_corrupt(
                &base_bytes[..trunc],
                3,
                &base_model,
                &format!("trunc {trunc}"),
            );
        }

        // 4. num_events > num_tokens (prevent OOM) and num_events == 0
        let (_, too_many_ev) = make_payload(
            &[BASE_LIT + 1, BASE_LIT + 2, BASE_LIT + 3, BASE_LIT + 4],
            &[],
            &[],
        );
        assert_corrupt(&too_many_ev, 3, &base_model, "num_events > num_tokens");

        let mut u32max_ev = base_bytes.clone();
        u32max_ev[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_corrupt(&u32max_ev, 3, &base_model, "u32::MAX num_events");

        let mut zero_ev = base_bytes.clone();
        zero_ev[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert_corrupt(&zero_ev, 3, &base_model, "zero num_events");

        // 5. num_lz > num_events
        let mut bad_lz_cnt = base_bytes.clone();
        bad_lz_cnt[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_corrupt(&bad_lz_cnt, 3, &base_model, "num_lz > num_events");

        // 6. num_lz == 0 with dist_rans_len != 0
        let mut bad_dist_len = base_bytes.clone();
        bad_dist_len[12..16].copy_from_slice(&1u32.to_le_bytes());
        bad_dist_len.push(0);
        assert_corrupt(
            &bad_dist_len,
            3,
            &base_model,
            "dist_rans_len != 0 for num_lz == 0",
        );

        // 7. Stream length overflow past data.len()
        let mut bad_ev_len = base_bytes.clone();
        bad_ev_len[8..12].copy_from_slice(&(base_bytes.len() as u32).to_le_bytes());
        assert_corrupt(&bad_ev_len, 3, &base_model, "ev_rans_len past end");

        // 8. Bigram hit at pos == 0
        let (m, b) = make_payload(&[0, BASE_LIT + 1], &[], &[]);
        assert_corrupt(&b, 2, &m, "bigram at pos 0");

        // 9. Bigram rank >= row_len[prev]
        let (m, b) = make_payload(&[BASE_LIT + 5, 1], &[], &[]);
        assert_corrupt(&b, 2, &m, "bigram rank >= row_len");
        let (m, b) = make_payload(&[BASE_LIT + 1, 0], &[], &[]);
        assert_corrupt(&b, 2, &m, "bigram rank on empty row");

        // 10. LZ dist > pos
        let mut bw_d2 = BitWriter::new();
        bw_d2.write_bits(0, 1);
        let (m, b) = make_payload(&[BASE_LIT + 1, BASE_LZ], &[1], &bw_d2.finish());
        assert_corrupt(&b, 3, &m, "lz dist > pos");

        // 11. LZ at pos == 0
        let (m, b) = make_payload(&[BASE_LZ], &[0], &[]);
        assert_corrupt(&b, 2, &m, "lz at pos 0");

        // 12. LZ pos + ml > num_tokens
        let (m, b) = make_payload(&[BASE_LIT + 1, BASE_LZ], &[0], &[]);
        assert_corrupt(&b, 2, &m, "lz pos + ml > num_tokens");

        // 13. LZ dist_code > 24 via escape symbol in dist_model
        let mut d_freqs = vec![0u32; DIST_VOCAB_SIZE as usize + 1];
        d_freqs[DIST_VOCAB_SIZE as usize] = 1 << V2_DIST_PROB_BITS;
        let mut d_cdfs = vec![0u32; DIST_VOCAB_SIZE as usize + 2];
        *d_cdfs.last_mut().unwrap() = 1 << V2_DIST_PROB_BITS;
        let d_cum2sym = vec![DIST_VOCAB_SIZE; 1 << V2_DIST_PROB_BITS];
        let esc_dist_model = FreqModel {
            prob_bits: V2_DIST_PROB_BITS,
            vocab_size: DIST_VOCAB_SIZE,
            freqs: d_freqs,
            cdfs: d_cdfs,
            cum2sym: d_cum2sym,
        };
        let esc_dist_m = BigramLzModel::new(
            Dtype::U16,
            vocab_size,
            rank_to_tok.clone(),
            bigram.clone(),
            base_model.ev_model.clone(),
            esc_dist_model,
        )
        .unwrap();
        let ev_rans_one_lz =
            encode_block_u16(&[BASE_LIT + 1, BASE_LZ], &esc_dist_m.ev_model).unwrap();
        let mut bad_dist_rans = Vec::new();
        bad_dist_rans.extend_from_slice(&1u32.to_le_bytes()); // num_escapes = 1
        bad_dist_rans.extend_from_slice(&(DIST_VOCAB_SIZE as u16).to_le_bytes());
        for _ in 0..4 {
            bad_dist_rans.extend_from_slice(&(1u32 << 16).to_le_bytes());
        }
        let mut bad_dc_block = Vec::new();
        bad_dc_block.extend_from_slice(&2u32.to_le_bytes());
        bad_dc_block.extend_from_slice(&1u32.to_le_bytes());
        bad_dc_block.extend_from_slice(&(ev_rans_one_lz.len() as u32).to_le_bytes());
        bad_dc_block.extend_from_slice(&(bad_dist_rans.len() as u32).to_le_bytes());
        bad_dc_block.extend_from_slice(&ev_rans_one_lz);
        bad_dc_block.extend_from_slice(&bad_dist_rans);
        assert_corrupt(&bad_dc_block, 3, &esc_dist_m, "dist_code > 24");

        // 14. OOB direct and bucketed literal ranks
        let mut bw_oob = BitWriter::new();
        bw_oob.write_bits(0, 8);
        let (m, b) = make_payload(&[BASE_BKT + 1], &[], &bw_oob.finish());
        assert_corrupt(&b, 1, &m, "bucketed literal rk >= rank_to_tok.len()");

        let small_rank_model = BigramLzModel::new(
            Dtype::U16,
            vocab_size,
            (0..10u32).collect(),
            bigram.clone(),
            base_model.ev_model.clone(),
            base_model.dist_model.clone(),
        )
        .unwrap();
        let (_, b_small) = make_payload(&[BASE_LIT + 10], &[], &[]);
        assert_corrupt(
            &b_small,
            1,
            &small_rank_model,
            "direct literal rk >= rank_to_tok.len()",
        );

        // 15. Trailing extra bits & non-zero padding bits & truncated extra bits
        let mut bw_1 = BitWriter::new();
        bw_1.write_bits(0, 1);
        let mut eb_1_bad = bw_1.finish();
        eb_1_bad[0] |= 0x80;
        let (m, b) = make_payload(&[BASE_LIT + 1, BASE_LIT + 2, BASE_LZ], &[1], &eb_1_bad);
        assert_corrupt(&b, 4, &m, "non-zero padding bits in extra_bits");

        let (m, b) = make_payload(&[BASE_LIT + 1], &[], &[0u8]);
        assert_corrupt(&b, 1, &m, "trailing extra_bits byte");

        let (m, b) = make_payload(&[BASE_BKT], &[], &[]);
        assert_corrupt(&b, 1, &m, "truncated extra_bits");

        // 16. pos != num_tokens and lz_idx != num_lz
        let (m, b) = make_payload(&[BASE_LIT + 1, BASE_LIT + 2], &[], &[]);
        assert_corrupt(&b, 3, &m, "pos < num_tokens");

        let (m, b) = make_payload(&[BASE_LIT + 1, BASE_LIT + 2], &[0], &[]);
        assert_corrupt(&b, 2, &m, "unused dist_code (lz_idx != num_lz)");

        // 17. Event >= EVENT_VOCAB_SIZE (1160) via escape symbol in ev_model
        let mut freqs = vec![0u32; EVENT_VOCAB_SIZE as usize + 1];
        freqs[EVENT_VOCAB_SIZE as usize] = 1 << V2_EV_PROB_BITS;
        let mut cdfs = vec![0u32; EVENT_VOCAB_SIZE as usize + 2];
        *cdfs.last_mut().unwrap() = 1 << V2_EV_PROB_BITS;
        let cum2sym = vec![EVENT_VOCAB_SIZE; 1 << V2_EV_PROB_BITS];
        let esc_ev_model = FreqModel {
            prob_bits: V2_EV_PROB_BITS,
            vocab_size: EVENT_VOCAB_SIZE,
            freqs,
            cdfs,
            cum2sym,
        };
        let esc_model = BigramLzModel::new(
            Dtype::U16,
            vocab_size,
            rank_to_tok,
            bigram,
            esc_ev_model,
            base_model.dist_model.clone(),
        )
        .unwrap();
        let mut bad_ev_rans = Vec::new();
        bad_ev_rans.extend_from_slice(&1u32.to_le_bytes());
        bad_ev_rans.extend_from_slice(&(EVENT_VOCAB_SIZE as u16).to_le_bytes());
        for _ in 0..4 {
            bad_ev_rans.extend_from_slice(&(1u32 << 16).to_le_bytes());
        }
        let mut bad_ev_block = Vec::new();
        bad_ev_block.extend_from_slice(&1u32.to_le_bytes());
        bad_ev_block.extend_from_slice(&0u32.to_le_bytes());
        bad_ev_block.extend_from_slice(&(bad_ev_rans.len() as u32).to_le_bytes());
        bad_ev_block.extend_from_slice(&0u32.to_le_bytes());
        bad_ev_block.extend_from_slice(&bad_ev_rans);
        assert_corrupt(&bad_ev_block, 1, &esc_model, "event >= EVENT_VOCAB_SIZE");
    }

    #[test]
    fn test_v2_rejects_inconsistent_analyzed_block() {
        let ev_model =
            FreqModel::from_counts(&[1u64; EVENT_VOCAB_SIZE as usize], V2_EV_PROB_BITS).unwrap();
        let dist_model =
            FreqModel::from_counts(&[1u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS).unwrap();

        let bad_empty = AnalyzedBlock {
            events: Vec::new(),
            dist_codes: vec![0],
            extra_bits: Vec::new(),
        };
        assert!(encode_analyzed_block(&bad_empty, &ev_model, &dist_model).is_err());

        let bad_lz_mismatch = AnalyzedBlock {
            events: vec![BASE_LIT, BASE_LZ],
            dist_codes: Vec::new(),
            extra_bits: Vec::new(),
        };
        assert!(encode_analyzed_block(&bad_lz_mismatch, &ev_model, &dist_model).is_err());
    }

    #[test]
    fn test_v2_decode_scratch_cap_retained_memory() {
        let vocab_size = 512u32;
        let rank_to_tok: Vec<u32> = (0..vocab_size).collect();
        let tok_to_rank: Vec<u32> = (0..vocab_size).collect();
        let bigram = build_manual_bigram(vocab_size, &[]);

        // Run a 40k then 45k block (<= MAX_RETAINED_DECODE_SCRATCH) to ensure resize_scratch_exact
        // does not double 40k -> 80k, then run a 70k block (> MAX_RETAINED_DECODE_SCRATCH).
        for &len in &[40_000usize, 45_000, 70_000] {
            let tokens: Vec<u16> = (0..len)
                .map(|i| {
                    // Mix unique triples with short repeats so both events and dist_codes grow.
                    if i % 50 < 4 {
                        (i % 4) as u16
                    } else {
                        ((i * 17 + i / 512) % vocab_size as usize) as u16
                    }
                })
                .collect();
            let analyzed = analyze_block_u16(&tokens, &tok_to_rank, &bigram).unwrap();
            let model = build_model_from_analyzed(
                Dtype::U16,
                vocab_size,
                rank_to_tok.clone(),
                bigram.clone(),
                &analyzed,
            );
            let encoded =
                encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();
            let mut decoded = vec![0u16; len];
            decode_block_v2_u16(&encoded, len, &model, &mut decoded).unwrap();
            assert_eq!(decoded, tokens, "mismatch at len={len}");

            DECODE_SCRATCH.with(|cell| {
                let scratch = cell.borrow();
                assert!(
                    scratch.0.capacity() <= MAX_RETAINED_DECODE_SCRATCH,
                    "events TLS capacity {} exceeded cap {MAX_RETAINED_DECODE_SCRATCH}",
                    scratch.0.capacity()
                );
                assert!(
                    scratch.1.capacity() <= MAX_RETAINED_DECODE_SCRATCH,
                    "dist_codes TLS capacity {} exceeded cap {MAX_RETAINED_DECODE_SCRATCH}",
                    scratch.1.capacity()
                );
            });
        }
    }

    #[test]
    fn test_v2_rejects_out_of_vocab_mutated_model_tokens() {
        // 1. Upfront vocab_size > T::MAX_VOCAB check on U16 (both empty and non-empty blocks)
        let ev_model =
            FreqModel::from_tokens_u16(&[BASE_LIT], EVENT_VOCAB_SIZE, V2_EV_PROB_BITS).unwrap();
        let dist_model =
            FreqModel::from_counts(&[0u64; DIST_VOCAB_SIZE as usize], V2_DIST_PROB_BITS).unwrap();
        let mut bad_u16_vocab_model = BigramLzModel::new(
            Dtype::U16,
            100,
            (0..100u32).collect(),
            build_manual_bigram(100, &[]),
            ev_model.clone(),
            dist_model.clone(),
        )
        .unwrap();
        bad_u16_vocab_model.vocab_size = 65_537;
        assert!(matches!(
            decode_block_v2_u16(&[], 0, &bad_u16_vocab_model, &mut []),
            Err(TokpackError::InvalidModel(_))
        ));

        let mut bad_u32_vocab_model = BigramLzModel::new(
            Dtype::U32,
            100,
            (0..100u32).collect(),
            build_manual_bigram(100, &[]),
            ev_model,
            dist_model.clone(),
        )
        .unwrap();
        bad_u32_vocab_model.vocab_size = MAX_VOCAB_SIZE + 1;
        assert!(matches!(
            decode_block_v2_u32(&[], 0, &bad_u32_vocab_model, &mut []),
            Err(TokpackError::InvalidModel(_))
        ));

        // 2. Mutated rank_to_tok and bigram.entries with tok >= model.vocab_size (U16)
        let vocab_u16 = 100u32;
        let bigram_u16 = build_manual_bigram(vocab_u16, &[(5, &[6])]);

        let mut ev_counts = vec![1u64; EVENT_VOCAB_SIZE as usize];
        ev_counts[0] = 100;
        ev_counts[BASE_LIT as usize] = 100;
        ev_counts[BASE_BKT as usize] = 100;
        let ev_m = FreqModel::from_counts(&ev_counts, V2_EV_PROB_BITS).unwrap();

        let valid_u16_model = BigramLzModel {
            dtype: Dtype::U16,
            vocab_size: vocab_u16,
            rank_to_tok: (0..vocab_u16).collect(),
            bigram: bigram_u16,
            ev_model: ev_m.clone(),
            dist_model: dist_model.clone(),
            ev_table: Some(DecodeTable::from_model(&ev_m).unwrap()),
            dist_table: None,
        };

        let encode_ev_block = |events: &[u16], extra: &[u8]| -> Vec<u8> {
            let ev_rans = encode_block_u16(events, &ev_m).unwrap();
            let mut out = Vec::new();
            out.extend_from_slice(&(events.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(ev_rans.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&ev_rans);
            out.extend_from_slice(extra);
            out
        };

        // 2a. U16 direct literal tok >= vocab_size (100 and 70_000)
        for bad_tok in [vocab_u16, 70_000] {
            let mut m = valid_u16_model.clone();
            m.rank_to_tok[0] = bad_tok;
            let block = encode_ev_block(&[BASE_LIT], &[]);
            let mut out = [0u16; 1];
            assert!(
                matches!(
                    decode_block_v2_u16(&block, 1, &m, &mut out),
                    Err(TokpackError::CorruptBlock(_))
                ),
                "U16 direct literal bad_tok={bad_tok} should fail"
            );
        }

        // 2b. U16 bucketed literal tok >= vocab_size (rk = 1024)
        let mut m_bkt = valid_u16_model.clone();
        m_bkt.rank_to_tok = vec![0u32; 1025];
        m_bkt.rank_to_tok[1024] = vocab_u16;
        let mut bw = BitWriter::new();
        bw.write_bits(0, 8);
        let bkt_block = encode_ev_block(&[BASE_BKT], &bw.finish());
        let mut out1 = [0u16; 1];
        assert!(matches!(
            decode_block_v2_u16(&bkt_block, 1, &m_bkt, &mut out1),
            Err(TokpackError::CorruptBlock(_))
        ));

        // 2c. U16 bigram entry tok >= vocab_size
        let mut m_bg = valid_u16_model;
        m_bg.bigram.entries[0] = vocab_u16;
        let bg_block = encode_ev_block(&[BASE_LIT + 5, 0], &[]);
        let mut out2 = [0u16; 2];
        assert!(matches!(
            decode_block_v2_u16(&bg_block, 2, &m_bg, &mut out2),
            Err(TokpackError::CorruptBlock(_))
        ));

        // 3. Mutated rank_to_tok and bigram.entries with tok >= model.vocab_size (U32)
        let vocab_u32 = 128_256u32;
        let valid_u32_model = BigramLzModel {
            dtype: Dtype::U32,
            vocab_size: vocab_u32,
            rank_to_tok: (0..1025u32).collect(),
            bigram: build_manual_bigram(vocab_u32, &[(5, &[6])]),
            ev_model: ev_m.clone(),
            dist_model,
            ev_table: Some(DecodeTable::from_model(&ev_m).unwrap()),
            dist_table: None,
        };

        let mut m32_lit = valid_u32_model.clone();
        m32_lit.rank_to_tok[0] = vocab_u32;
        let lit_block = encode_ev_block(&[BASE_LIT], &[]);
        let mut out32_1 = [0u32; 1];
        assert!(matches!(
            decode_block_v2_u32(&lit_block, 1, &m32_lit, &mut out32_1),
            Err(TokpackError::CorruptBlock(_))
        ));

        let mut m32_bkt = valid_u32_model.clone();
        m32_bkt.rank_to_tok[1024] = vocab_u32 + 5;
        assert!(matches!(
            decode_block_v2_u32(&bkt_block, 1, &m32_bkt, &mut out32_1),
            Err(TokpackError::CorruptBlock(_))
        ));

        let mut m32_bg = valid_u32_model;
        m32_bg.bigram.entries[0] = vocab_u32;
        let mut out32_2 = [0u32; 2];
        assert!(matches!(
            decode_block_v2_u32(&bg_block, 2, &m32_bg, &mut out32_2),
            Err(TokpackError::CorruptBlock(_))
        ));
    }

    #[test]
    fn test_v2_fast_matches_generic_bit_for_bit() {
        // 1. Zipfian text-like block exercising all 4 event types (bigrams, LZ, direct & bucketed literals)
        let vocab_size = 5_000u32;
        let mut counts = vec![1u64; vocab_size as usize];
        let mut cdf = Vec::with_capacity(vocab_size as usize);
        let mut total = 0.0f64;
        for i in 0..vocab_size as usize {
            total += 1.0 / (i as f64 + 1.0);
            cdf.push(total);
        }
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut zipf_tokens = Vec::with_capacity(4096);
        while zipf_tokens.len() < 4096 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if ((rng >> 32) % 100) < 25 {
                let take = 6.min(4096 - zipf_tokens.len());
                zipf_tokens.extend_from_slice(&[1, 2, 3, 4, 5, 6][..take]);
            } else {
                let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
                let sym = cdf
                    .partition_point(|&w| w < u * total)
                    .min(vocab_size as usize - 1);
                zipf_tokens.push(sym as u16);
            }
        }
        for &t in &zipf_tokens {
            counts[t as usize] += 50;
        }
        let (rank_to_tok, tok_to_rank) = build_rank_tables(vocab_size, &counts);
        let bigram = build_manual_bigram(
            vocab_size,
            &[(0, &[1, 2, 3]), (1, &[2, 0]), (2, &[3, 4]), (3, &[4, 5])],
        );
        let assert_fast_eq_generic =
            |tokens: &[u16], model: &BigramLzModel, encoded: &[u8], fallback_ev: &DecodeTable| {
                let fast_tables = model.build_fast_u16_tables().unwrap();
                let ev_table = model.ev_table.as_ref().unwrap_or(fallback_ev);
                let mut generic = vec![0u16; tokens.len()];
                let mut fast = vec![0u16; tokens.len()];
                decode_block_v2_u16(encoded, tokens.len(), model, &mut generic).unwrap();
                decode_block_v2_u16_fast(
                    encoded,
                    tokens.len(),
                    ev_table,
                    model.dist_table.as_ref(),
                    &fast_tables,
                    &mut fast,
                )
                .unwrap();
                assert_eq!(generic, tokens);
                assert_eq!(fast, generic);
            };

        let analyzed_zipf = analyze_block_u16(&zipf_tokens, &tok_to_rank, &bigram).unwrap();
        let model_zipf = build_model_from_analyzed(
            Dtype::U16,
            vocab_size,
            rank_to_tok.clone(),
            bigram.clone(),
            &analyzed_zipf,
        );
        let fallback_ev = model_zipf.ev_table.as_ref().unwrap();
        let enc_zipf =
            encode_analyzed_block(&analyzed_zipf, &model_zipf.ev_model, &model_zipf.dist_model)
                .unwrap();
        assert_fast_eq_generic(&zipf_tokens, &model_zipf, &enc_zipf, fallback_ev);

        // 2. Overlapping LZ (dist=2 and dist=1 run-length)
        let alt: Vec<u16> = (0..4096).map(|i| if i % 2 == 0 { 7 } else { 9 }).collect();
        let analyzed_alt = analyze_block_u16(&alt, &tok_to_rank, &bigram).unwrap();
        let model_alt = build_model_from_analyzed(
            Dtype::U16,
            vocab_size,
            rank_to_tok.clone(),
            bigram.clone(),
            &analyzed_alt,
        );
        let enc_alt =
            encode_analyzed_block(&analyzed_alt, &model_alt.ev_model, &model_alt.dist_model)
                .unwrap();
        assert_fast_eq_generic(&alt, &model_alt, &enc_alt, fallback_ev);

        let constant = vec![42u16; 4096];
        let analyzed_const = analyze_block_u16(&constant, &tok_to_rank, &bigram).unwrap();
        let model_const = build_model_from_analyzed(
            Dtype::U16,
            vocab_size,
            rank_to_tok.clone(),
            bigram.clone(),
            &analyzed_const,
        );
        let enc_const = encode_analyzed_block(
            &analyzed_const,
            &model_const.ev_model,
            &model_const.dist_model,
        )
        .unwrap();
        assert_fast_eq_generic(&constant, &model_const, &enc_const, fallback_ev);

        // 3. Edge-length blocks (0, 1, 2, 3, 5, 17, 4095, 4096)
        for &len in &[0usize, 1, 2, 3, 5, 17, 4095, 4096] {
            let edge: Vec<u16> = (0..len)
                .map(|i| match i % 5 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => (1200 + (i % 800)) as u16,
                })
                .collect();
            let analyzed = analyze_block_u16(&edge, &tok_to_rank, &bigram).unwrap();
            let model = build_model_from_analyzed(
                Dtype::U16,
                vocab_size,
                rank_to_tok.clone(),
                bigram.clone(),
                &analyzed,
            );
            let encoded =
                encode_analyzed_block(&analyzed, &model.ev_model, &model.dist_model).unwrap();
            assert_fast_eq_generic(&edge, &model, &encoded, fallback_ev);
        }

        // 4. Corrupt payload equivalence (truncated, extra trailing byte, wrong out len)
        let fast_tables = model_zipf.build_fast_u16_tables().unwrap();
        let ev_table = model_zipf.ev_table.as_ref().unwrap();
        let mut out = vec![0u16; zipf_tokens.len()];
        assert!(matches!(
            decode_block_v2_u16_fast(
                &enc_zipf[..enc_zipf.len() - 1],
                zipf_tokens.len(),
                ev_table,
                model_zipf.dist_table.as_ref(),
                &fast_tables,
                &mut out,
            ),
            Err(TokpackError::CorruptBlock(_))
        ));
        let mut bad_extra = enc_zipf;
        bad_extra.push(0);
        assert!(matches!(
            decode_block_v2_u16_fast(
                &bad_extra,
                zipf_tokens.len(),
                ev_table,
                model_zipf.dist_table.as_ref(),
                &fast_tables,
                &mut out,
            ),
            Err(TokpackError::CorruptBlock(_))
        ));
    }
}
