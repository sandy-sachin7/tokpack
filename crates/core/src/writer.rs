use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::bigram_model::{DIST_VOCAB_SIZE, EVENT_VOCAB_SIZE, V2_DIST_PROB_BITS, V2_EV_PROB_BITS};
use crate::{
    analyze_block_u16, analyze_block_u32, encode_analyzed_block, encode_block_u16,
    encode_block_u32, AnalyzedBlock, BigramLzModel, BigramTable, BlockIndex, CodecId, Dtype,
    FreqModel, Header, TokpackError, FORMAT_VERSION, HEADER_SIZE,
};

/// Default frequency quantization precision in bits (`1 << 14 = 16384` entries, 64 KB `cum2sym`).
pub const DEFAULT_PROB_BITS: u8 = 14;

mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

trait WriterToken: Copy + Sync + private::Sealed {
    const DTYPE: Dtype;
    fn to_u32(self) -> u32;
    fn hash_tokens(tokens: &[Self]) -> [u8; 32];
    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokpackError>;
    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokpackError>;
    fn build_bigram(
        tokens: &[Self],
        rank_to_tok: &[u32],
        vocab_size: u32,
    ) -> Result<BigramTable, TokpackError>;
    fn analyze_block(
        tokens: &[Self],
        tok_to_rank: &[u32],
        bigram: &BigramTable,
    ) -> Result<AnalyzedBlock, TokpackError>;
}

impl WriterToken for u16 {
    const DTYPE: Dtype = Dtype::U16;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }

    fn hash_tokens(tokens: &[Self]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        update_sha256_le(&mut hasher, tokens, u16::to_le_bytes);
        hasher.finalize().into()
    }

    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokpackError> {
        FreqModel::from_tokens_u16(tokens, vocab_size, prob_bits)
    }

    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
        encode_block_u16(tokens, model)
    }

    fn build_bigram(
        tokens: &[Self],
        rank_to_tok: &[u32],
        vocab_size: u32,
    ) -> Result<BigramTable, TokpackError> {
        BigramTable::build_u16(tokens, rank_to_tok, vocab_size)
    }

    fn analyze_block(
        tokens: &[Self],
        tok_to_rank: &[u32],
        bigram: &BigramTable,
    ) -> Result<AnalyzedBlock, TokpackError> {
        analyze_block_u16(tokens, tok_to_rank, bigram)
    }
}

impl WriterToken for u32 {
    const DTYPE: Dtype = Dtype::U32;

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }

    fn hash_tokens(tokens: &[Self]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        update_sha256_le(&mut hasher, tokens, u32::to_le_bytes);
        hasher.finalize().into()
    }

    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokpackError> {
        FreqModel::from_tokens_u32(tokens, vocab_size, prob_bits)
    }

    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokpackError> {
        encode_block_u32(tokens, model)
    }

    fn build_bigram(
        tokens: &[Self],
        rank_to_tok: &[u32],
        vocab_size: u32,
    ) -> Result<BigramTable, TokpackError> {
        BigramTable::build_u32(tokens, rank_to_tok, vocab_size)
    }

    fn analyze_block(
        tokens: &[Self],
        tok_to_rank: &[u32],
        bigram: &BigramTable,
    ) -> Result<AnalyzedBlock, TokpackError> {
        analyze_block_u32(tokens, tok_to_rank, bigram)
    }
}

pub(crate) fn update_sha256_le<T: Copy, const N: usize>(
    hasher: &mut Sha256,
    tokens: &[T],
    to_le: fn(T) -> [u8; N],
) {
    let mut buf = [0u8; 8192];
    let per_chunk = buf.len() / N;
    for chunk in tokens.chunks(per_chunk) {
        let mut pos = 0;
        for &tok in chunk {
            buf[pos..pos + N].copy_from_slice(&to_le(tok));
            pos += N;
        }
        hasher.update(&buf[..pos]);
    }
}

/// Encodes `tokens` (`u16`) into a `.tpk` container file at `path` using `CodecId::RansOrder0`.
pub fn write_u16_file(
    path: &Path,
    tokens: &[u16],
    vocab_size: u32,
    block_tokens: u32,
) -> Result<Header, TokpackError> {
    write_u16_file_with_codec(path, tokens, vocab_size, block_tokens, CodecId::RansOrder0)
}

/// Encodes `tokens` (`u16`) into a `.tpk` container file at `path` using the specified `codec`.
pub fn write_u16_file_with_codec(
    path: &Path,
    tokens: &[u16],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
) -> Result<Header, TokpackError> {
    write_file_impl(path, tokens, vocab_size, block_tokens, codec)
}

/// Encodes `tokens` (`u32`) into a `.tpk` container file at `path` using `CodecId::RansOrder0`.
pub fn write_u32_file(
    path: &Path,
    tokens: &[u32],
    vocab_size: u32,
    block_tokens: u32,
) -> Result<Header, TokpackError> {
    write_u32_file_with_codec(path, tokens, vocab_size, block_tokens, CodecId::RansOrder0)
}

/// Encodes `tokens` (`u32`) into a `.tpk` container file at `path` using the specified `codec`.
pub fn write_u32_file_with_codec(
    path: &Path,
    tokens: &[u32],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
) -> Result<Header, TokpackError> {
    write_file_impl(path, tokens, vocab_size, block_tokens, codec)
}

fn build_unigram_ranks<T: WriterToken>(
    tokens: &[T],
    vocab_size: u32,
) -> Result<(Vec<u32>, Vec<u32>), TokpackError> {
    let mut counts = vec![0u64; vocab_size as usize];
    for &tok in tokens {
        let idx = tok.to_u32() as usize;
        let slot = counts.get_mut(idx).ok_or_else(|| {
            TokpackError::InvalidModel(format!(
                "token {idx} out of bounds for vocab_size {vocab_size}"
            ))
        })?;
        *slot += 1;
    }

    let mut active: Vec<(u32, u64)> = counts
        .into_iter()
        .enumerate()
        .filter_map(|(tok, c)| (c > 0).then_some((tok as u32, c)))
        .collect();
    active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let rank_to_tok: Vec<u32> = active.iter().map(|&(tok, _)| tok).collect();
    let mut tok_to_rank = vec![u32::MAX; vocab_size as usize];
    for (rk, &tok) in rank_to_tok.iter().enumerate() {
        tok_to_rank[tok as usize] = rk as u32;
    }
    Ok((rank_to_tok, tok_to_rank))
}

fn write_container(
    path: &Path,
    header: &Header,
    model_bytes: &[u8],
    blocks: &[Vec<u8>],
) -> Result<(), TokpackError> {
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    offsets.push(0u64);
    let mut payload_len: u64 = 0;
    for block in blocks {
        payload_len = payload_len
            .checked_add(block.len() as u64)
            .ok_or_else(|| TokpackError::CorruptIndex("payload size overflow".to_string()))?;
        offsets.push(payload_len);
    }
    let index = BlockIndex { offsets };

    let footer_offset = (HEADER_SIZE as u64)
        .checked_add(model_bytes.len() as u64)
        .and_then(|v| v.checked_add(payload_len))
        .ok_or_else(|| TokpackError::CorruptIndex("footer offset overflow".to_string()))?;

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    header.write_to(&mut writer)?;
    writer.write_all(model_bytes)?;
    for block in blocks {
        writer.write_all(block)?;
    }
    index.write_to(&mut writer)?;
    writer.write_all(&footer_offset.to_le_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_file_impl<T: WriterToken>(
    path: &Path,
    tokens: &[T],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
) -> Result<Header, TokpackError> {
    if block_tokens == 0 {
        return Err(TokpackError::CorruptHeader(
            "block_tokens must be > 0".to_string(),
        ));
    }

    let total_tokens = u64::try_from(tokens.len())
        .map_err(|_| TokpackError::CorruptHeader("token count exceeds u64::MAX".to_string()))?;
    let num_blocks = total_tokens.div_ceil(u64::from(block_tokens));
    let prob_bits = match codec {
        CodecId::RansOrder0 => DEFAULT_PROB_BITS,
        CodecId::BigramLzRans => V2_EV_PROB_BITS,
    };

    let mut header = Header {
        version: FORMAT_VERSION,
        dtype: T::DTYPE,
        codec,
        prob_bits,
        vocab_size,
        block_tokens,
        total_tokens,
        num_blocks,
        sha256: [0u8; 32],
    };
    header.validate()?;

    match codec {
        CodecId::RansOrder0 => {
            let (model_res, sha256) = rayon::join(
                || T::build_model(tokens, vocab_size, DEFAULT_PROB_BITS),
                || T::hash_tokens(tokens),
            );
            let model = model_res?;
            header.sha256 = sha256;

            let blocks: Vec<Vec<u8>> = if tokens.is_empty() {
                Vec::new()
            } else {
                tokens
                    .par_chunks(block_tokens as usize)
                    .map(|chunk| T::encode_block(chunk, &model))
                    .collect::<Result<Vec<_>, _>>()?
            };

            let mut model_bytes = Vec::new();
            model.write_to(&mut model_bytes)?;
            write_container(path, &header, &model_bytes, &blocks)?;
        }
        CodecId::BigramLzRans => {
            if tokens.is_empty() {
                header.sha256 = T::hash_tokens(&[]);
                let ev_model = FreqModel::from_counts(
                    &vec![0u64; EVENT_VOCAB_SIZE as usize],
                    V2_EV_PROB_BITS,
                )?;
                let dist_model = FreqModel::from_counts(
                    &vec![0u64; DIST_VOCAB_SIZE as usize],
                    V2_DIST_PROB_BITS,
                )?;
                let bigram = BigramTable {
                    entries: Vec::new(),
                    row_start: vec![0u32; vocab_size as usize],
                    row_len: vec![0u8; vocab_size as usize],
                };
                let model = BigramLzModel::new(
                    T::DTYPE,
                    vocab_size,
                    Vec::new(),
                    bigram,
                    ev_model,
                    dist_model,
                )?;
                let mut model_bytes = Vec::new();
                model.write_to(&mut model_bytes)?;
                write_container(path, &header, &model_bytes, &[])?;
            } else {
                let (prep_res, sha256) = rayon::join(
                    || -> Result<_, TokpackError> {
                        let (rank_to_tok, tok_to_rank) = build_unigram_ranks(tokens, vocab_size)?;
                        let bigram = T::build_bigram(tokens, &rank_to_tok, vocab_size)?;
                        Ok((rank_to_tok, tok_to_rank, bigram))
                    },
                    || T::hash_tokens(tokens),
                );
                let (rank_to_tok, tok_to_rank, bigram) = prep_res?;
                header.sha256 = sha256;

                let analyzed_blocks: Vec<AnalyzedBlock> = tokens
                    .par_chunks(block_tokens as usize)
                    .map(|chunk| T::analyze_block(chunk, &tok_to_rank, &bigram))
                    .collect::<Result<Vec<_>, _>>()?;
                drop(tok_to_rank);

                let mut ev_counts = vec![0u64; EVENT_VOCAB_SIZE as usize];
                let mut dist_counts = vec![0u64; DIST_VOCAB_SIZE as usize];
                for blk in &analyzed_blocks {
                    for &ev in &blk.events {
                        ev_counts[ev as usize] += 1;
                    }
                    for &dc in &blk.dist_codes {
                        dist_counts[dc as usize] += 1;
                    }
                }

                let ev_model = FreqModel::from_counts(&ev_counts, V2_EV_PROB_BITS)?;
                let dist_model = FreqModel::from_counts(&dist_counts, V2_DIST_PROB_BITS)?;
                let model = BigramLzModel::new(
                    T::DTYPE,
                    vocab_size,
                    rank_to_tok,
                    bigram,
                    ev_model,
                    dist_model,
                )?;

                let blocks: Vec<Vec<u8>> = analyzed_blocks
                    .into_par_iter()
                    .map(|blk| encode_analyzed_block(&blk, &model.ev_model, &model.dist_model))
                    .collect::<Result<Vec<_>, _>>()?;

                let mut model_bytes = Vec::new();
                model.write_to(&mut model_bytes)?;
                write_container(path, &header, &model_bytes, &blocks)?;
            }
        }
    }

    Ok(header)
}
