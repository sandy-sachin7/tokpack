use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{
    encode_block_u16, encode_block_u32, BlockIndex, CodecId, Dtype, FreqModel, Header, TokzipError,
    FORMAT_VERSION, HEADER_SIZE,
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
    fn hash_tokens(tokens: &[Self]) -> [u8; 32];
    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokzipError>;
    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokzipError>;
}

impl WriterToken for u16 {
    const DTYPE: Dtype = Dtype::U16;

    fn hash_tokens(tokens: &[Self]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        update_sha256_le(&mut hasher, tokens, u16::to_le_bytes);
        hasher.finalize().into()
    }

    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokzipError> {
        FreqModel::from_tokens_u16(tokens, vocab_size, prob_bits)
    }

    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokzipError> {
        encode_block_u16(tokens, model)
    }
}

impl WriterToken for u32 {
    const DTYPE: Dtype = Dtype::U32;

    fn hash_tokens(tokens: &[Self]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        update_sha256_le(&mut hasher, tokens, u32::to_le_bytes);
        hasher.finalize().into()
    }

    fn build_model(
        tokens: &[Self],
        vocab_size: u32,
        prob_bits: u8,
    ) -> Result<FreqModel, TokzipError> {
        FreqModel::from_tokens_u32(tokens, vocab_size, prob_bits)
    }

    fn encode_block(tokens: &[Self], model: &FreqModel) -> Result<Vec<u8>, TokzipError> {
        encode_block_u32(tokens, model)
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

/// Encodes `tokens` (`u16`) into a `.tzp` container file at `path` using parallel block encoding.
pub fn write_u16_file(
    path: &Path,
    tokens: &[u16],
    vocab_size: u32,
    block_tokens: u32,
) -> Result<Header, TokzipError> {
    write_file_impl(path, tokens, vocab_size, block_tokens)
}

/// Encodes `tokens` (`u32`) into a `.tzp` container file at `path` using parallel block encoding.
pub fn write_u32_file(
    path: &Path,
    tokens: &[u32],
    vocab_size: u32,
    block_tokens: u32,
) -> Result<Header, TokzipError> {
    write_file_impl(path, tokens, vocab_size, block_tokens)
}

fn write_file_impl<T: WriterToken>(
    path: &Path,
    tokens: &[T],
    vocab_size: u32,
    block_tokens: u32,
) -> Result<Header, TokzipError> {
    if block_tokens == 0 {
        return Err(TokzipError::CorruptHeader(
            "block_tokens must be > 0".to_string(),
        ));
    }

    let total_tokens = u64::try_from(tokens.len())
        .map_err(|_| TokzipError::CorruptHeader("token count exceeds u64::MAX".to_string()))?;
    let num_blocks = total_tokens.div_ceil(u64::from(block_tokens));

    let mut header = Header {
        version: FORMAT_VERSION,
        dtype: T::DTYPE,
        codec: CodecId::RansOrder0,
        prob_bits: DEFAULT_PROB_BITS,
        vocab_size,
        block_tokens,
        total_tokens,
        num_blocks,
        sha256: [0u8; 32],
    };
    header.validate()?;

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

    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    offsets.push(0u64);
    let mut payload_len: u64 = 0;
    for block in &blocks {
        payload_len = payload_len
            .checked_add(block.len() as u64)
            .ok_or_else(|| TokzipError::CorruptIndex("payload size overflow".to_string()))?;
        offsets.push(payload_len);
    }
    let index = BlockIndex { offsets };

    let footer_offset = (HEADER_SIZE as u64)
        .checked_add(model_bytes.len() as u64)
        .and_then(|v| v.checked_add(payload_len))
        .ok_or_else(|| TokzipError::CorruptIndex("footer offset overflow".to_string()))?;

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    header.write_to(&mut writer)?;
    writer.write_all(&model_bytes)?;
    for block in &blocks {
        writer.write_all(block)?;
    }
    index.write_to(&mut writer)?;
    writer.write_all(&footer_offset.to_le_bytes())?;
    writer.flush()?;

    Ok(header)
}
