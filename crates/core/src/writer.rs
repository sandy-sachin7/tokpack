use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::bigram_model::{DIST_VOCAB_SIZE, EVENT_VOCAB_SIZE, V2_DIST_PROB_BITS, V2_EV_PROB_BITS};
use crate::format::{crc32_ieee, crc32_ieee_two};
use crate::{
    analyze_block_u16, analyze_block_u32, encode_analyzed_block, encode_block_u16,
    encode_block_u32, validate_shape, AnalyzedBlock, BigramLzModel, BigramTable, BlockIndex,
    CodecId, DocIndex, Dtype, FreqModel, Header, RvqModel, TokpackError, FORMAT_VERSION,
    HEADER_SIZE, V3_PROB_BITS,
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
    write_file_impl(path, tokens, vocab_size, block_tokens, codec, None)
}

/// Encodes `tokens` (`u16`) into a `.tpk` file with an embedded `DOC1` document index.
pub fn write_u16_file_with_docs(
    path: &Path,
    tokens: &[u16],
    vocab_size: u32,
    block_tokens: u32,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_u16_file_with_codec_and_docs(
        path,
        tokens,
        vocab_size,
        block_tokens,
        CodecId::RansOrder0,
        doc_lengths,
    )
}

/// Encodes `tokens` (`u16`) with the specified `codec` and an embedded `DOC1` document index.
pub fn write_u16_file_with_codec_and_docs(
    path: &Path,
    tokens: &[u16],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_file_impl(
        path,
        tokens,
        vocab_size,
        block_tokens,
        codec,
        Some(doc_lengths),
    )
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
    write_file_impl(path, tokens, vocab_size, block_tokens, codec, None)
}

/// Encodes `tokens` (`u32`) into a `.tpk` file with an embedded `DOC1` document index.
pub fn write_u32_file_with_docs(
    path: &Path,
    tokens: &[u32],
    vocab_size: u32,
    block_tokens: u32,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_u32_file_with_codec_and_docs(
        path,
        tokens,
        vocab_size,
        block_tokens,
        CodecId::RansOrder0,
        doc_lengths,
    )
}

/// Encodes `tokens` (`u32`) with the specified `codec` and an embedded `DOC1` document index.
pub fn write_u32_file_with_codec_and_docs(
    path: &Path,
    tokens: &[u32],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_file_impl(
        path,
        tokens,
        vocab_size,
        block_tokens,
        codec,
        Some(doc_lengths),
    )
}

/// Encodes multimodal `u16` tokens (`[T, Q]` or `[T, H, W]`) into a `.tpk` shard using `CodecId::MultimodalRvqRans`.
pub fn write_multimodal_u16_file(
    path: &Path,
    tokens: &[u16],
    shape: &[u64],
    vocab_size: u32,
    block_frames: u32,
) -> Result<Header, TokpackError> {
    write_multimodal_impl(path, tokens, shape, vocab_size, block_frames, None)
}

/// Encodes multimodal `u16` tokens (`[T, Q]` or `[T, H, W]`) with an embedded `DOC1` index.
pub fn write_multimodal_u16_file_with_docs(
    path: &Path,
    tokens: &[u16],
    shape: &[u64],
    vocab_size: u32,
    block_frames: u32,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_multimodal_impl(
        path,
        tokens,
        shape,
        vocab_size,
        block_frames,
        Some(doc_lengths),
    )
}

/// Encodes multimodal `u32` tokens (`[T, Q]` or `[T, H, W]`) into a `.tpk` shard using `CodecId::MultimodalRvqRans`.
pub fn write_multimodal_u32_file(
    path: &Path,
    tokens: &[u32],
    shape: &[u64],
    vocab_size: u32,
    block_frames: u32,
) -> Result<Header, TokpackError> {
    write_multimodal_impl(path, tokens, shape, vocab_size, block_frames, None)
}

/// Encodes multimodal `u32` tokens (`[T, Q]` or `[T, H, W]`) with an embedded `DOC1` index.
pub fn write_multimodal_u32_file_with_docs(
    path: &Path,
    tokens: &[u32],
    shape: &[u64],
    vocab_size: u32,
    block_frames: u32,
    doc_lengths: &[u32],
) -> Result<Header, TokpackError> {
    write_multimodal_impl(
        path,
        tokens,
        shape,
        vocab_size,
        block_frames,
        Some(doc_lengths),
    )
}

fn write_multimodal_impl<T: WriterToken>(
    path: &Path,
    tokens: &[T],
    shape: &[u64],
    vocab_size: u32,
    block_frames: u32,
    doc_lengths: Option<&[u32]>,
) -> Result<Header, TokpackError> {
    if block_frames == 0 {
        return Err(TokpackError::CorruptHeader(
            "block_frames must be > 0".to_string(),
        ));
    }
    let total_tokens = u64::try_from(tokens.len())
        .map_err(|_| TokpackError::CorruptHeader("token count exceeds u64::MAX".to_string()))?;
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
    let block_tokens_u64 = u64::from(block_frames)
        .checked_mul(frame_stride)
        .ok_or_else(|| {
            TokpackError::CorruptHeader("block_frames * frame_stride overflows u64".to_string())
        })?;
    let block_tokens = u32::try_from(block_tokens_u64).map_err(|_| {
        TokpackError::CorruptHeader(format!("block_tokens {block_tokens_u64} exceeds u32::MAX"))
    })?;
    validate_shape(shape, total_tokens, block_tokens)?;

    let num_blocks = total_tokens.div_ceil(u64::from(block_tokens));
    let mut header = Header {
        version: FORMAT_VERSION,
        dtype: T::DTYPE,
        codec: CodecId::MultimodalRvqRans,
        prob_bits: V3_PROB_BITS,
        vocab_size,
        block_tokens,
        total_tokens,
        num_blocks,
        sha256: [0u8; 32],
    };
    header.validate()?;
    let doc_index = doc_lengths
        .map(|lengths| DocIndex::from_lengths(lengths, total_tokens))
        .transpose()?;

    let tokens_u32: Vec<u32> = tokens.iter().map(|t| t.to_u32()).collect();
    let (model_res, sha256) = rayon::join(
        || RvqModel::train(&tokens_u32, shape, vocab_size, V3_PROB_BITS, block_tokens),
        || T::hash_tokens(tokens),
    );
    let model = model_res?;
    header.sha256 = sha256;

    let blocks: Vec<Vec<u8>> = if tokens_u32.is_empty() {
        Vec::new()
    } else {
        tokens_u32
            .par_chunks(block_tokens as usize)
            .map(|chunk| model.encode_block(chunk))
            .collect::<Result<Vec<_>, _>>()?
    };

    let mut model_bytes = Vec::new();
    model.write_to(&mut model_bytes)?;
    write_container(path, &header, &model_bytes, &blocks, doc_index.as_ref())?;
    Ok(header)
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

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> io::Result<()> {
    let dir = File::open(parent_dir(path))?;
    match dir.sync_all() {
        Ok(()) => Ok(()),
        // Ignore EINVAL / EBADF on filesystems that do not support directory fsync.
        Err(err) if err.kind() == io::ErrorKind::InvalidInput || err.raw_os_error() == Some(9) => {
            Ok(())
        }
        Err(err) => Err(err),
    }
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

fn create_sibling_temp_file(path: &Path) -> io::Result<(PathBuf, File)> {
    let file_name = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "destination path has no file name",
        )
    })?;
    let parent = parent_dir(path);
    let pid = std::process::id();
    loop {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp_name = OsString::from(".");
        tmp_name.push(file_name);
        tmp_name.push(format!(".tokpack_tmp_{pid}_{seq}"));
        let tmp_path = parent.join(tmp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
}

fn write_container_to_file(
    file: File,
    header: &Header,
    model_bytes: &[u8],
    blocks: &[Vec<u8>],
    index: &BlockIndex,
    footer_offset: u64,
) -> Result<(), TokpackError> {
    let mut writer = BufWriter::new(file);
    header.write_to(&mut writer)?;
    writer.write_all(model_bytes)?;
    for block in blocks {
        writer.write_all(block)?;
    }
    index.write_to(&mut writer)?;
    writer.write_all(&footer_offset.to_le_bytes())?;
    writer.flush()?;
    let file = writer.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;
    drop(file);
    Ok(())
}

fn write_container(
    path: &Path,
    header: &Header,
    model_bytes: &[u8],
    blocks: &[Vec<u8>],
    doc_index: Option<&DocIndex>,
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
    let mut hdr_buf = [0u8; HEADER_SIZE];
    header.write_to(&mut hdr_buf.as_mut_slice())?;
    let metadata_crc32 = Some(crc32_ieee_two(&hdr_buf, model_bytes));
    let block_crc32 = Some(blocks.iter().map(|b| crc32_ieee(b)).collect());
    let index = BlockIndex {
        offsets,
        block_crc32,
        metadata_crc32,
        doc_index: doc_index.cloned(),
    };

    let footer_offset = (HEADER_SIZE as u64)
        .checked_add(model_bytes.len() as u64)
        .and_then(|v| v.checked_add(payload_len))
        .ok_or_else(|| TokpackError::CorruptIndex("footer offset overflow".to_string()))?;

    let (tmp_path, file) = create_sibling_temp_file(path)?;
    let write_res =
        write_container_to_file(file, header, model_bytes, blocks, &index, footer_offset).and_then(
            |()| {
                std::fs::rename(&tmp_path, path)?;
                Ok(())
            },
        );
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    sync_parent_dir(path)?;
    Ok(())
}

fn write_file_impl<T: WriterToken>(
    path: &Path,
    tokens: &[T],
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
    doc_lengths: Option<&[u32]>,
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
        CodecId::MultimodalRvqRans => {
            return Err(TokpackError::InvalidModel(
                "use write_multimodal_u16_file / write_multimodal_u32_file for CodecId::MultimodalRvqRans"
                    .to_string(),
            ));
        }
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
    let doc_index = doc_lengths
        .map(|lengths| DocIndex::from_lengths(lengths, total_tokens))
        .transpose()?;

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
            write_container(path, &header, &model_bytes, &blocks, doc_index.as_ref())?;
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
                write_container(path, &header, &model_bytes, &[], doc_index.as_ref())?;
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
                write_container(path, &header, &model_bytes, &blocks, doc_index.as_ref())?;
            }
        }
        CodecId::MultimodalRvqRans => unreachable!("handled above"),
    }

    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TpkReader;
    use std::fs;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("tokpack_writer_test_{pid}_{id}_{label}"));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn count_tmp_files(dir: &Path) -> usize {
        fs::read_dir(dir)
            .expect("read_dir should succeed")
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".tokpack_tmp_")
            })
            .count()
    }

    #[test]
    fn test_atomic_overwrite_and_error_preserves_existing_file() {
        let dir = TempDir::new("atomic_overwrite");
        let dst = dir.path().join("shard.tpk");

        let initial_tokens: Vec<u16> = (0..500).map(|i| (i % 32) as u16).collect();
        write_u16_file_with_codec(&dst, &initial_tokens, 64, 128, CodecId::BigramLzRans)
            .expect("initial write should succeed");
        assert_eq!(count_tmp_files(dir.path()), 0);

        let updated_tokens: Vec<u16> = (0..300).map(|i| ((i * 3) % 48) as u16).collect();
        write_u16_file_with_codec(&dst, &updated_tokens, 64, 128, CodecId::BigramLzRans)
            .expect("overwrite should succeed");
        assert_eq!(count_tmp_files(dir.path()), 0);

        let reader = TpkReader::open(&dst).expect("open overwritten file");
        reader.verify_sha256().expect("sha256 should verify");
        assert_eq!(reader.read_all_u16().expect("read_all_u16"), updated_tokens);

        let original_bytes = fs::read(&dst).expect("read valid tpk bytes");

        // Out-of-vocab error must not clobber existing valid .tpk or leave temp files.
        let bad_tokens = vec![0u16, 1, 99, 2];
        for codec in [CodecId::RansOrder0, CodecId::BigramLzRans] {
            let err = write_u16_file_with_codec(&dst, &bad_tokens, 64, 128, codec)
                .expect_err("out-of-vocab write must fail");
            assert!(matches!(err, TokpackError::InvalidModel(_)));
            assert_eq!(count_tmp_files(dir.path()), 0);
            assert_eq!(
                fs::read(&dst).expect("read preserved bytes"),
                original_bytes
            );
        }

        // Failure inside write_container (e.g. rename onto an existing directory)
        // must clean up the sibling temp file.
        let dir_target = dir.path().join("existing_dir.tpk");
        fs::create_dir(&dir_target).expect("create target dir");
        let err = write_u16_file(&dir_target, &updated_tokens, 64, 128)
            .expect_err("renaming over directory must fail");
        assert!(matches!(err, TokpackError::Io(_)));
        assert_eq!(count_tmp_files(dir.path()), 0);
    }

    #[test]
    fn test_sync_parent_dir_and_parent_dir_fallback() {
        assert_eq!(parent_dir(Path::new("shard.tpk")), Path::new("."));
        let dir = TempDir::new("sync_parent");
        sync_parent_dir(&dir.path().join("shard.tpk")).expect("sync_parent_dir should succeed");
    }
}
