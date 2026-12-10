use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{Read, Write};

use crate::{TokpackError, MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS};

/// Quantized order-0 symbol frequency, cumulative distribution, and inverse lookup model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreqModel {
    pub prob_bits: u8,
    pub vocab_size: u32,
    pub freqs: Vec<u32>,
    pub cdfs: Vec<u32>,
    pub cum2sym: Vec<u32>,
}

impl FreqModel {
    /// Returns the total quantized frequency scale (`1 << prob_bits`).
    pub fn scale(&self) -> u32 {
        1u32 << self.prob_bits
    }

    /// Returns the reserved escape symbol ID (`vocab_size`) used for rare symbols when active
    /// symbols exceed `scale / 4`.
    pub fn escape_sym(&self) -> u32 {
        self.vocab_size
    }

    /// Builds a quantized frequency model from per-symbol raw counts.
    pub fn from_counts(counts: &[u64], prob_bits: u8) -> Result<Self, TokpackError> {
        let scale = validate_prob_bits(prob_bits)?;
        let vocab_size = u32::try_from(counts.len()).map_err(|_| {
            TokpackError::InvalidModel(format!("vocab_size {} exceeds u32::MAX", counts.len()))
        })?;
        check_vocab_len(vocab_size)?;

        let mut active: Vec<(u32, u128)> = Vec::new();
        let mut total: u128 = 0;
        for (sym, &count) in counts.iter().enumerate() {
            if count > 0 {
                let c = u128::from(count);
                total += c;
                active.push((sym as u32, c));
            }
        }

        if total == 0 {
            let freqs = try_vec_zeroed(vocab_size as usize + 1, "freqs")?;
            return build_tables(prob_bits, vocab_size, freqs, true);
        }

        // When active symbols exceed `scale / 4`, keep only symbols with natural quantized weight
        // `q >= 1` (capped at `scale - 1`) and fold all remaining symbols into `escape_sym`.
        if active.len() > (scale / 4) as usize {
            let scale_u128 = u128::from(scale);
            let mut kept = Vec::new();
            let mut escape_count: u128 = 0;

            for (sym, count) in active {
                if (count * scale_u128) / total >= 1 {
                    kept.push((sym, count));
                } else {
                    escape_count += count;
                }
            }

            let max_kept = (scale - 1) as usize;
            if kept.len() > max_kept {
                kept.select_nth_unstable_by(max_kept, |a, b| {
                    b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                escape_count += kept[max_kept..].iter().map(|&(_, c)| c).sum::<u128>();
                kept.truncate(max_kept);
            }

            if escape_count > 0 {
                kept.push((vocab_size, escape_count));
            }
            active = kept;
        }

        let quantized = quantize_active(&active, total, scale);
        let mut freqs = try_vec_zeroed(vocab_size as usize + 1, "freqs")?;
        for (sym, freq) in quantized {
            freqs[sym as usize] = freq;
        }

        build_tables(prob_bits, vocab_size, freqs, false)
    }

    /// Builds a quantized frequency model from `u16` tokens.
    pub fn from_tokens_u16(
        tokens: &[u16],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<Self, TokpackError> {
        from_tokens_iter(tokens.iter().copied().map(u32::from), vocab_size, prob_bits)
    }

    /// Builds a quantized frequency model from `u32` tokens.
    pub fn from_tokens_u32(
        tokens: &[u32],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<Self, TokpackError> {
        from_tokens_iter(tokens.iter().copied(), vocab_size, prob_bits)
    }

    /// Serializes active entries as `(num_active: u32, [(sym: u32, freq: u32); num_active])` in little-endian.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), TokpackError> {
        let scale = validate_prob_bits(self.prob_bits)?;
        let expected_freqs_len = check_vocab_len(self.vocab_size)?;
        if self.freqs.len() != expected_freqs_len {
            return Err(TokpackError::InvalidModel(format!(
                "freqs length {} does not match vocab_size + 1 ({expected_freqs_len})",
                self.freqs.len()
            )));
        }

        let mut active: Vec<(u32, u32)> = Vec::new();
        let mut sum: u32 = 0;
        for (sym, &freq) in self.freqs.iter().enumerate() {
            if freq > 0 {
                sum = sum.checked_add(freq).ok_or_else(|| {
                    TokpackError::InvalidModel("frequency sum overflow on write".to_string())
                })?;
                active.push((sym as u32, freq));
            }
        }

        let expected_sum = if active.is_empty() { 0 } else { scale };
        if sum != expected_sum {
            return Err(TokpackError::InvalidModel(format!(
                "frequency sum {sum} does not match expected {expected_sum}"
            )));
        }

        let mut buf = Vec::with_capacity(4 + active.len() * 8);
        buf.extend_from_slice(&(active.len() as u32).to_le_bytes());
        for (sym, freq) in active {
            buf.extend_from_slice(&sym.to_le_bytes());
            buf.extend_from_slice(&freq.to_le_bytes());
        }
        w.write_all(&buf)?;
        Ok(())
    }

    /// Reads and validates a serialized `FreqModel` from `r`.
    pub fn read_from(
        r: &mut impl Read,
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<Self, TokpackError> {
        let scale = validate_prob_bits(prob_bits)?;
        let freqs_len = check_vocab_len(vocab_size)?;

        let mut count_bytes = [0u8; 4];
        r.read_exact(&mut count_bytes)?;
        let num_active = u32::from_le_bytes(count_bytes);

        if num_active > scale {
            return Err(TokpackError::InvalidModel(format!(
                "num_active {num_active} exceeds scale {scale}"
            )));
        }
        if vocab_size == 0 && num_active > 0 {
            return Err(TokpackError::InvalidModel(
                "non-empty frequency table for vocab_size 0".to_string(),
            ));
        }
        if u64::from(num_active) > u64::from(vocab_size) + 1 {
            return Err(TokpackError::InvalidModel(format!(
                "num_active {num_active} exceeds vocab_size + 1 ({})",
                u64::from(vocab_size) + 1
            )));
        }

        let mut raw = vec![0u8; num_active as usize * 8];
        r.read_exact(&mut raw)?;

        let mut entries = Vec::with_capacity(num_active as usize);
        let mut prev_sym: Option<u32> = None;
        let mut sum: u32 = 0;

        for chunk in raw.chunks_exact(8) {
            let sym = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let freq = u32::from_le_bytes(chunk[4..8].try_into().unwrap());

            if sym > vocab_size {
                return Err(TokpackError::InvalidModel(format!(
                    "symbol {sym} exceeds vocab_size {vocab_size}"
                )));
            }
            if let Some(prev) = prev_sym {
                if sym <= prev {
                    return Err(TokpackError::InvalidModel(format!(
                        "symbols must be strictly increasing (got {sym} after {prev})"
                    )));
                }
            }
            if freq == 0 {
                return Err(TokpackError::InvalidModel(format!(
                    "active symbol {sym} has zero frequency"
                )));
            }
            sum = sum.checked_add(freq).ok_or_else(|| {
                TokpackError::InvalidModel("frequency sum overflow on read".to_string())
            })?;

            prev_sym = Some(sym);
            entries.push((sym, freq));
        }

        let expected_sum = if num_active == 0 { 0 } else { scale };
        if sum != expected_sum {
            return Err(TokpackError::InvalidModel(format!(
                "frequency sum {sum} does not match expected {expected_sum}"
            )));
        }

        let mut freqs = try_vec_zeroed(freqs_len, "freqs")?;
        for (sym, freq) in entries {
            freqs[sym as usize] = freq;
        }

        build_tables(prob_bits, vocab_size, freqs, num_active == 0)
    }
}

fn validate_prob_bits(prob_bits: u8) -> Result<u32, TokpackError> {
    if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&prob_bits) {
        return Err(TokpackError::InvalidModel(format!(
            "prob_bits {prob_bits} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}"
        )));
    }
    Ok(1u32 << prob_bits)
}

fn check_vocab_len(vocab_size: u32) -> Result<usize, TokpackError> {
    if vocab_size > MAX_VOCAB_SIZE {
        return Err(TokpackError::InvalidModel(format!(
            "vocab_size {vocab_size} exceeds maximum {MAX_VOCAB_SIZE}"
        )));
    }
    Ok(vocab_size as usize + 1)
}

fn from_tokens_iter(
    tokens: impl IntoIterator<Item = u32>,
    vocab_size: u32,
    prob_bits: u8,
) -> Result<FreqModel, TokpackError> {
    validate_prob_bits(prob_bits)?;
    check_vocab_len(vocab_size)?;

    let mut counts = vec![0u64; vocab_size as usize];
    for tok in tokens {
        let slot = counts.get_mut(tok as usize).ok_or_else(|| {
            TokpackError::InvalidModel(format!(
                "token {tok} out of bounds for vocab_size {vocab_size}"
            ))
        })?;
        *slot += 1;
    }

    FreqModel::from_counts(&counts, prob_bits)
}

fn quantize_active(active: &[(u32, u128)], total: u128, scale: u32) -> Vec<(u32, u32)> {
    debug_assert!(!active.is_empty());
    debug_assert!(active.len() <= scale as usize);

    let scale_u128 = u128::from(scale);
    let mut freqs = Vec::with_capacity(active.len());
    let mut raw_q = Vec::with_capacity(active.len());
    let mut rems = Vec::with_capacity(active.len());
    let mut sum: u64 = 0;

    for &(_, count) in active {
        let scaled = count * scale_u128;
        let q = (scaled / total) as u32;
        let f = q.max(1);
        raw_q.push(q);
        freqs.push(f);
        rems.push(scaled % total);
        sum += u64::from(f);
    }

    let target = u64::from(scale);
    if sum < target {
        let diff = (target - sum) as usize;
        // Only symbols with `q >= 1` are eligible for `+1` residual mass; `q == 0` symbols were
        // already clamped up to `1` and must not hijack extra mass.
        let mut eligible: Vec<usize> = (0..active.len()).filter(|&i| raw_q[i] >= 1).collect();
        debug_assert!(eligible.len() > diff);
        eligible.select_nth_unstable_by(diff, |&a, &b| {
            rems[b]
                .cmp(&rems[a])
                .then_with(|| active[b].1.cmp(&active[a].1))
                .then_with(|| active[a].0.cmp(&active[b].0))
        });
        for idx in eligible.into_iter().take(diff) {
            freqs[idx] += 1;
        }
    } else if sum > target {
        let mut rem = (sum - target) as u32;
        let mut heap: BinaryHeap<(u32, u128, Reverse<u32>, usize)> = active
            .iter()
            .enumerate()
            .filter_map(|(idx, &(sym, count))| {
                let f = freqs[idx];
                (f > 1).then_some((f, count, Reverse(sym), idx))
            })
            .collect();

        while rem > 0 {
            let (f, count, sym_rev, idx) = heap
                .pop()
                .expect("slack invariant guarantees a symbol with freq > 1");
            let new_f = f - 1;
            freqs[idx] = new_f;
            rem -= 1;
            if new_f > 1 {
                heap.push((new_f, count, sym_rev, idx));
            }
        }
    }

    active
        .iter()
        .zip(freqs)
        .map(|(&(sym, _), f)| (sym, f))
        .collect()
}

fn try_vec_zeroed<T: Copy + Default>(len: usize, label: &str) -> Result<Vec<T>, TokpackError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        TokpackError::InvalidModel(format!("{label} allocation of {len} elements failed"))
    })?;
    v.resize(len, T::default());
    Ok(v)
}

fn build_tables(
    prob_bits: u8,
    vocab_size: u32,
    freqs: Vec<u32>,
    is_empty: bool,
) -> Result<FreqModel, TokpackError> {
    let scale = 1u32 << prob_bits;
    let mut cdfs = Vec::new();
    cdfs.try_reserve_exact(vocab_size as usize + 2)
        .map_err(|_| TokpackError::InvalidModel("cdfs allocation failed".to_string()))?;
    cdfs.push(0);
    let mut acc: u32 = 0;
    for &f in &freqs {
        acc += f;
        cdfs.push(acc);
    }

    let mut cum2sym = try_vec_zeroed(scale as usize, "cum2sym")?;
    if !is_empty {
        debug_assert_eq!(acc, scale);
        for (sym, &freq) in freqs.iter().enumerate() {
            if freq > 0 {
                let start = cdfs[sym] as usize;
                let end = cdfs[sym + 1] as usize;
                cum2sym[start..end].fill(sym as u32);
            }
        }
    }

    Ok(FreqModel {
        prob_bits,
        vocab_size,
        freqs,
        cdfs,
        cum2sym,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_quantize_sums_to_scale_with_nonzero_floor() {
        let counts = [10_000_000u64, 1, 0, 500];
        let model = FreqModel::from_counts(&counts, 12).expect("from_counts should succeed");

        assert_eq!(model.prob_bits, 12);
        assert_eq!(model.vocab_size, 4);
        assert_eq!(model.escape_sym(), 4);
        assert_eq!(model.scale(), 4096);
        assert_eq!(model.freqs.len(), 5);
        assert_eq!(model.cdfs.len(), 6);
        assert_eq!(model.cum2sym.len(), 4096);

        assert_eq!(model.freqs.iter().sum::<u32>(), 4096);
        assert!(model.freqs[1] >= 1);
        assert_eq!(model.freqs[2], 0);
        assert!(model.freqs[3] >= 1);
        assert_eq!(model.freqs[model.escape_sym() as usize], 0);

        assert_eq!(model.cdfs[0], 0);
        for sym in 0..=model.vocab_size as usize {
            assert_eq!(model.cdfs[sym + 1] - model.cdfs[sym], model.freqs[sym]);
        }
        assert_eq!(*model.cdfs.last().unwrap(), 4096);

        for (slot, &sym) in model.cum2sym.iter().enumerate() {
            let slot_u32 = slot as u32;
            let sym_usize = sym as usize;
            assert!(
                slot_u32 >= model.cdfs[sym_usize] && slot_u32 < model.cdfs[sym_usize + 1],
                "slot {slot} mapped to {sym} outside CDF range {}..{}",
                model.cdfs[sym_usize],
                model.cdfs[sym_usize + 1]
            );
        }
    }

    #[test]
    fn test_degenerate_single_symbol() {
        let tokens = vec![42u16; 10_000];
        let model =
            FreqModel::from_tokens_u16(&tokens, 100, 12).expect("single symbol should succeed");

        assert_eq!(model.freqs[42], 4096);
        assert_eq!(model.freqs.iter().sum::<u32>(), 4096);
        assert_eq!(model.freqs[model.escape_sym() as usize], 0);
        assert_eq!(model.cum2sym.len(), 4096);
        assert!(model.cum2sym.iter().all(|&s| s == 42));

        let mut buf = Vec::new();
        model.write_to(&mut buf).expect("write_to should succeed");
        let decoded = FreqModel::read_from(&mut Cursor::new(&buf), 100, 12)
            .expect("read_from should succeed");
        assert_eq!(decoded, model);
    }

    #[test]
    fn test_u32_large_vocab_roundtrip() {
        let vocab_size = 128_256u32;
        let tokens = vec![0u32, 42, 128_000, 128_000, 128_255, 42];
        let model = FreqModel::from_tokens_u32(&tokens, vocab_size, 12)
            .expect("from_tokens_u32 should succeed");

        assert_eq!(model.freqs.len(), vocab_size as usize + 1);
        assert_eq!(model.cdfs.len(), vocab_size as usize + 2);
        assert!(model.freqs[128_000] >= 1);
        assert!(model.freqs[128_255] >= 1);
        assert_eq!(model.freqs[model.escape_sym() as usize], 0);

        let mut buf = Vec::new();
        model.write_to(&mut buf).expect("write_to should succeed");
        let decoded = FreqModel::read_from(&mut Cursor::new(&buf), vocab_size, 12)
            .expect("read_from should succeed");
        assert_eq!(decoded, model);
    }

    #[test]
    fn test_sparse_model_serialization_compact() {
        let mut counts = vec![0u64; 65_536];
        for i in 0..200usize {
            counts[i * 300] = (i as u64 + 1) * 10;
        }
        let model = FreqModel::from_counts(&counts, 12).expect("from_counts should succeed");

        let mut buf = Vec::new();
        model.write_to(&mut buf).expect("write_to should succeed");
        assert!(
            buf.len() < 65_536 * 2,
            "sparse serialized size {} should be < {}",
            buf.len(),
            65_536 * 2
        );
        assert_eq!(buf.len(), 4 + 200 * 8);

        let decoded = FreqModel::read_from(&mut Cursor::new(&buf), 65_536, 12)
            .expect("read_from should succeed");
        assert_eq!(decoded, model);
    }

    #[test]
    fn test_u32_vocab_exceeding_scale_uses_escape() {
        for (prob_bits, vocab_size, active_count) in [
            (12u8, 10_000u32, 5_000usize),
            (14u8, 25_000u32, 20_000usize),
        ] {
            let scale = 1u32 << prob_bits;
            let mut counts = vec![0u64; vocab_size as usize];
            for (i, c) in counts.iter_mut().take(active_count).enumerate() {
                *c = (active_count - i) as u64;
            }
            let total: u128 = counts.iter().map(|&c| u128::from(c)).sum();

            let model = FreqModel::from_counts(&counts, prob_bits)
                .expect("should fold rare tail into escape");
            assert_eq!(model.freqs.len(), vocab_size as usize + 1);
            assert_eq!(model.cdfs.len(), vocab_size as usize + 2);
            assert_eq!(model.freqs.iter().sum::<u32>(), scale);

            for (sym, &c) in counts.iter().enumerate().take(active_count) {
                let q = (u128::from(c) * u128::from(scale)) / total;
                if q >= 1 {
                    assert!(model.freqs[sym] >= 1, "qualifying sym {sym} should be kept");
                } else {
                    assert_eq!(model.freqs[sym], 0, "rare sym {sym} should be folded to 0");
                }
            }
            assert!(
                model.freqs[model.escape_sym() as usize] >= 1,
                "escape_sym should have freq >= 1"
            );

            let mut buf = Vec::new();
            model.write_to(&mut buf).expect("write_to should succeed");
            let decoded = FreqModel::read_from(&mut Cursor::new(&buf), vocab_size, prob_bits)
                .expect("read_from should succeed");
            assert_eq!(decoded, model);
        }
    }

    #[test]
    fn test_empty_counts() {
        let empty_zero_vocab = FreqModel::from_counts(&[], 12).expect("empty vocab should succeed");
        assert_eq!(empty_zero_vocab.vocab_size, 0);
        assert_eq!(empty_zero_vocab.escape_sym(), 0);
        assert_eq!(empty_zero_vocab.freqs, vec![0]);
        assert_eq!(empty_zero_vocab.cdfs, vec![0, 0]);
        assert_eq!(empty_zero_vocab.cum2sym.len(), 4096);

        let mut buf = Vec::new();
        empty_zero_vocab.write_to(&mut buf).unwrap();
        assert_eq!(buf, 0u32.to_le_bytes());
        let decoded = FreqModel::read_from(&mut Cursor::new(&buf), 0, 12).unwrap();
        assert_eq!(decoded, empty_zero_vocab);

        let all_zero =
            FreqModel::from_counts(&[0, 0, 0, 0], 8).expect("all-zero counts should succeed");
        assert_eq!(all_zero.vocab_size, 4);
        assert_eq!(all_zero.freqs, vec![0; 5]);
        assert_eq!(all_zero.cdfs, vec![0; 6]);
        assert_eq!(all_zero.cum2sym.len(), 256);

        let mut buf2 = Vec::new();
        all_zero.write_to(&mut buf2).unwrap();
        let decoded2 = FreqModel::read_from(&mut Cursor::new(&buf2), 4, 8).unwrap();
        assert_eq!(decoded2, all_zero);

        let empty_tokens =
            FreqModel::from_tokens_u16(&[], 10, 10).expect("empty tokens should succeed");
        assert_eq!(empty_tokens.freqs, vec![0; 11]);
        assert_eq!(empty_tokens.cdfs, vec![0; 12]);
        assert_eq!(empty_tokens.cum2sym.len(), 1024);
    }

    #[test]
    fn test_corrupt_deserialization_rejected() {
        let vocab_size = 10u32;
        let prob_bits = 8u8; // scale = 256

        // 1. Bad prob_bits (< 8 or > 14)
        for bad_bits in [7u8, 15, 16] {
            let err = FreqModel::from_counts(&[10, 20], bad_bits).unwrap_err();
            assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
            let err = FreqModel::read_from(&mut Cursor::new(&[0u8; 4]), 2, bad_bits).unwrap_err();
            assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
        }

        // 2. sym > vocab_size
        let mut bad_sym = Vec::new();
        bad_sym.extend_from_slice(&1u32.to_le_bytes());
        bad_sym.extend_from_slice(&(vocab_size + 1).to_le_bytes());
        bad_sym.extend_from_slice(&256u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&bad_sym), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 3. Duplicate symbols
        let mut dup_sym = Vec::new();
        dup_sym.extend_from_slice(&2u32.to_le_bytes());
        dup_sym.extend_from_slice(&1u32.to_le_bytes());
        dup_sym.extend_from_slice(&128u32.to_le_bytes());
        dup_sym.extend_from_slice(&1u32.to_le_bytes());
        dup_sym.extend_from_slice(&128u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&dup_sym), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 4. Out-of-order symbols
        let mut ooo_sym = Vec::new();
        ooo_sym.extend_from_slice(&2u32.to_le_bytes());
        ooo_sym.extend_from_slice(&5u32.to_le_bytes());
        ooo_sym.extend_from_slice(&128u32.to_le_bytes());
        ooo_sym.extend_from_slice(&2u32.to_le_bytes());
        ooo_sym.extend_from_slice(&128u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&ooo_sym), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 5. Wrong frequency sum (255 != 256)
        let mut bad_sum = Vec::new();
        bad_sum.extend_from_slice(&1u32.to_le_bytes());
        bad_sum.extend_from_slice(&0u32.to_le_bytes());
        bad_sum.extend_from_slice(&255u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&bad_sum), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 6. Zero frequency entry in active list
        let mut zero_freq = Vec::new();
        zero_freq.extend_from_slice(&2u32.to_le_bytes());
        zero_freq.extend_from_slice(&0u32.to_le_bytes());
        zero_freq.extend_from_slice(&0u32.to_le_bytes());
        zero_freq.extend_from_slice(&1u32.to_le_bytes());
        zero_freq.extend_from_slice(&256u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&zero_freq), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 7. Sum overflow / num_active > scale / vocab_size == 0 with non-zero active
        let mut overflow_freq = Vec::new();
        overflow_freq.extend_from_slice(&2u32.to_le_bytes());
        overflow_freq.extend_from_slice(&0u32.to_le_bytes());
        overflow_freq.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow_freq.extend_from_slice(&1u32.to_le_bytes());
        overflow_freq.extend_from_slice(&257u32.to_le_bytes());
        let err = FreqModel::read_from(&mut Cursor::new(&overflow_freq), vocab_size, prob_bits)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let mut too_many = Vec::new();
        too_many.extend_from_slice(&257u32.to_le_bytes());
        let err = FreqModel::read_from(&mut Cursor::new(&too_many), 500, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let mut non_empty_zero_vocab = Vec::new();
        non_empty_zero_vocab.extend_from_slice(&1u32.to_le_bytes());
        non_empty_zero_vocab.extend_from_slice(&0u32.to_le_bytes());
        non_empty_zero_vocab.extend_from_slice(&256u32.to_le_bytes());
        let err = FreqModel::read_from(&mut Cursor::new(&non_empty_zero_vocab), 0, prob_bits)
            .unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        // 8. Truncated stream returns Io error
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&1u32.to_le_bytes());
        truncated.extend_from_slice(&0u32.to_le_bytes());
        let err =
            FreqModel::read_from(&mut Cursor::new(&truncated), vocab_size, prob_bits).unwrap_err();
        assert!(matches!(err, TokpackError::Io(_)), "got {err:?}");
    }

    #[test]
    fn test_from_tokens_rejects_out_of_vocab() {
        let err = FreqModel::from_tokens_u16(&[0, 5, 10], 10, 12).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

        let err = FreqModel::from_tokens_u32(&[1, 100], 100, 12).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
    }

    #[test]
    fn test_quantize_residual_up_and_down_invariants() {
        // Residual > 0 (needs +1 adjustments): equal counts [1, 1, 1] with scale 256 -> [86, 85, 85]
        let m_up = FreqModel::from_counts(&[1, 1, 1], 8).unwrap();
        assert_eq!(m_up.freqs, vec![86, 85, 85, 0]);
        assert_eq!(m_up.freqs.iter().sum::<u32>(), 256);

        // Residual < 0 (needs -1 adjustments from floor clamping): within scale/4 (64 active at prob_bits=8)
        let mut counts = vec![1u64; 64];
        counts[0] = 1_000_000;
        let m_down = FreqModel::from_counts(&counts, 8).unwrap();
        assert_eq!(m_down.freqs.iter().sum::<u32>(), 256);
        assert_eq!(m_down.freqs[0], 193);
        assert!(m_down.freqs[1..64].iter().all(|&f| f == 1));
        assert_eq!(m_down.freqs[m_down.escape_sym() as usize], 0);
    }

    #[test]
    fn test_quantize_floor_clamped_rare_symbol_does_not_hijack_residual() {
        let model = FreqModel::from_counts(&[1000, 1000, 7], 8).unwrap();
        assert_eq!(model.freqs[2], 1);
        assert_eq!(model.freqs[0] + model.freqs[1], 255);
        assert_eq!(model.freqs, vec![128, 127, 1, 0]);
    }

    #[test]
    fn test_rejects_oversized_vocab_size() {
        for bad_vocab in [MAX_VOCAB_SIZE + 1, u32::MAX] {
            let err = FreqModel::from_tokens_u32(&[0], bad_vocab, 12).unwrap_err();
            assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");

            let err = FreqModel::read_from(&mut Cursor::new(&0u32.to_le_bytes()), bad_vocab, 12)
                .unwrap_err();
            assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
        }
    }

    #[test]
    fn test_zipfian_50k_vocab_preserves_mass_with_escape() {
        let vocab_size = 50_257usize;
        let mut counts = vec![0u64; vocab_size];
        for (i, c) in counts.iter_mut().enumerate() {
            *c = (1_000_000u64 / (i as u64 + 1)).max(1);
        }

        let model = FreqModel::from_counts(&counts, 14).expect("Zipfian 50k model should succeed");
        assert_eq!(model.scale(), 16_384);
        assert_eq!(model.freqs.iter().sum::<u32>(), 16_384);
        assert!(
            model.freqs[0] > 500,
            "dominant Zipfian symbol should retain >500 mass, got {}",
            model.freqs[0]
        );
        assert!(
            model.freqs[model.escape_sym() as usize] >= 1,
            "escape_sym should receive rare tail mass"
        );
        assert_eq!(model.cum2sym.len(), 16_384);

        for (slot, &sym) in model.cum2sym.iter().enumerate() {
            let slot_u32 = slot as u32;
            let sym_usize = sym as usize;
            assert!(
                slot_u32 >= model.cdfs[sym_usize] && slot_u32 < model.cdfs[sym_usize + 1],
                "slot {slot} mapped to {sym} outside CDF range {}..{}",
                model.cdfs[sym_usize],
                model.cdfs[sym_usize + 1]
            );
        }

        let mut buf = Vec::new();
        model.write_to(&mut buf).unwrap();
        let decoded = FreqModel::read_from(&mut Cursor::new(&buf), vocab_size as u32, 14).unwrap();
        assert_eq!(decoded, model);
    }

    #[test]
    fn test_escape_edge_cases_zero_qualifying_and_all_qualifying() {
        // 0 qualifying symbols: 300 symbols each with count 1 at prob_bits = 8 (scale = 256, scale/4 = 64)
        let flat_300 = vec![1u64; 300];
        let model_zero_q = FreqModel::from_counts(&flat_300, 8).unwrap();
        assert_eq!(model_zero_q.freqs[model_zero_q.escape_sym() as usize], 256);
        assert!(model_zero_q.freqs[..300].iter().all(|&f| f == 0));

        // > scale - 1 qualifying symbols: 256 symbols each with count 1 at prob_bits = 8
        let flat_256 = vec![1u64; 256];
        let model_cap = FreqModel::from_counts(&flat_256, 8).unwrap();
        assert_eq!(model_cap.freqs.iter().sum::<u32>(), 256);
        assert_eq!(model_cap.freqs[model_cap.escape_sym() as usize], 1);
        assert_eq!(model_cap.freqs[255], 0);
        assert!(model_cap.freqs[..255].iter().all(|&f| f == 1));
    }
}
