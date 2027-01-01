#[cfg(feature = "native")]
use std::fs::File;
use std::io::Cursor;
#[cfg(feature = "native")]
use std::path::Path;

#[cfg(feature = "native")]
use memmap2::Mmap;
#[cfg(feature = "native")]
use rayon::prelude::*;
#[cfg(feature = "native")]
use sha2::{Digest, Sha256};

use crate::bigram_model::V2_EV_PROB_BITS;
use crate::format::{crc32_ieee, crc32_ieee_two};
use crate::rans::{decode_block_u16_fast, decode_block_u32_fast, DecodeTable};
#[cfg(feature = "native")]
use crate::writer::update_sha256_le;
use crate::{
    decode_block_v2_u16_fast, decode_block_v2_u32, BigramLzModel, BlockIndex, CodecId, Dtype,
    FastV2U16Tables, FreqModel, Header, RvqModel, TokpackError, HEADER_SIZE, MIN_V3_GROUP_BYTES,
};

mod private {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

trait ReaderToken: Copy + Default + Send + Sync + private::Sealed {
    const DTYPE: Dtype;
    fn decode_block(
        data: &[u8],
        num_tokens: usize,
        table: &DecodeTable,
        out: &mut [Self],
    ) -> Result<(), TokpackError>;
    fn decode_block_v2_u16(
        data: &[u8],
        num_tokens: usize,
        reader: &FastV2U16Reader,
        out: &mut [Self],
    ) -> Result<(), TokpackError>;
    fn decode_block_v2_u32(
        data: &[u8],
        num_tokens: usize,
        model: &BigramLzModel,
        out: &mut [Self],
    ) -> Result<(), TokpackError>;
    fn decode_block_v3(
        data: &[u8],
        num_tokens: usize,
        model: &RvqModel,
        out: &mut [Self],
    ) -> Result<(), TokpackError>;
    #[cfg(feature = "native")]
    fn update_sha256(hasher: &mut Sha256, tokens: &[Self]);
}

impl ReaderToken for u16 {
    const DTYPE: Dtype = Dtype::U16;

    fn decode_block(
        data: &[u8],
        num_tokens: usize,
        table: &DecodeTable,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        decode_block_u16_fast(data, num_tokens, table, out)
    }

    fn decode_block_v2_u16(
        data: &[u8],
        num_tokens: usize,
        reader: &FastV2U16Reader,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        decode_block_v2_u16_fast(
            data,
            num_tokens,
            &reader.ev_table,
            reader.dist_table.as_ref(),
            &reader.tables,
            out,
        )
    }

    fn decode_block_v2_u32(
        _data: &[u8],
        _num_tokens: usize,
        _model: &BigramLzModel,
        _out: &mut [Self],
    ) -> Result<(), TokpackError> {
        Err(TokpackError::InvalidModel(
            "U32 BigramLz model cannot decode U16 shard".to_string(),
        ))
    }

    fn decode_block_v3(
        data: &[u8],
        num_tokens: usize,
        model: &RvqModel,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        model.decode_block_u16(data, num_tokens, out)
    }

    #[cfg(feature = "native")]
    fn update_sha256(hasher: &mut Sha256, tokens: &[Self]) {
        update_sha256_le(hasher, tokens, u16::to_le_bytes);
    }
}

impl ReaderToken for u32 {
    const DTYPE: Dtype = Dtype::U32;

    fn decode_block(
        data: &[u8],
        num_tokens: usize,
        table: &DecodeTable,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        decode_block_u32_fast(data, num_tokens, table, out)
    }

    fn decode_block_v2_u16(
        _data: &[u8],
        _num_tokens: usize,
        _reader: &FastV2U16Reader,
        _out: &mut [Self],
    ) -> Result<(), TokpackError> {
        Err(TokpackError::InvalidModel(
            "U16 BigramLz model cannot decode U32 shard".to_string(),
        ))
    }

    fn decode_block_v2_u32(
        data: &[u8],
        num_tokens: usize,
        model: &BigramLzModel,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        decode_block_v2_u32(data, num_tokens, model, out)
    }

    fn decode_block_v3(
        data: &[u8],
        num_tokens: usize,
        model: &RvqModel,
        out: &mut [Self],
    ) -> Result<(), TokpackError> {
        model.decode_block_u32(data, num_tokens, out)
    }

    #[cfg(feature = "native")]
    fn update_sha256(hasher: &mut Sha256, tokens: &[Self]) {
        update_sha256_le(hasher, tokens, u32::to_le_bytes);
    }
}

struct FastV2U16Reader {
    ev_table: DecodeTable,
    dist_table: Option<DecodeTable>,
    tables: FastV2U16Tables,
}

enum ReaderModel {
    Empty,
    RansOrder0(DecodeTable),
    BigramLzU16(Box<FastV2U16Reader>),
    BigramLzU32(Box<BigramLzModel>),
    MultimodalRvq(Box<RvqModel>),
}

const MIN_V1_BLOCK_BYTES: u64 = 20;
const MIN_V2_BLOCK_BYTES: u64 = 36;

#[cfg(feature = "native")]
enum ReaderBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

#[cfg(feature = "native")]
impl ReaderBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => mmap,
            Self::Owned(bytes) => bytes,
        }
    }
}

/// Random-access reader for `.tpk` container files (memory-mapped or owned bytes).
#[cfg(feature = "native")]
pub struct TpkReader {
    backing: ReaderBacking,
    decoder: TpkBlockDecoder,
}

/// Transport-agnostic block decoder for `.tpk` containers initialized from metadata slices.
pub struct TpkBlockDecoder {
    header: Header,
    model: ReaderModel,
    index: BlockIndex,
    payload_start: u64,
    file_len: u64,
}

fn validate_file_len(file_len: u64) -> Result<(), TokpackError> {
    if file_len < (HEADER_SIZE + 8) as u64 {
        return Err(TokpackError::CorruptHeader(format!(
            "container too short ({file_len} bytes, minimum {})",
            HEADER_SIZE + 8
        )));
    }
    Ok(())
}

fn validate_footer_offset(footer_offset: u64, file_len: u64) -> Result<u64, TokpackError> {
    validate_file_len(file_len)?;
    let max_footer_offset = file_len - 8;
    if footer_offset < HEADER_SIZE as u64 || footer_offset > max_footer_offset {
        return Err(TokpackError::CorruptIndex(format!(
            "footer_offset {footer_offset} out of valid range {HEADER_SIZE}..={max_footer_offset}"
        )));
    }
    Ok(footer_offset)
}

fn parse_reader_model(
    header: &Header,
    model_cursor: &mut Cursor<&[u8]>,
) -> Result<ReaderModel, TokpackError> {
    match header.codec {
        CodecId::RansOrder0 => {
            let freq_model =
                FreqModel::read_from(model_cursor, header.vocab_size, header.prob_bits)?;
            if header.total_tokens > 0
                && freq_model.cdfs.last().copied() != Some(freq_model.scale())
            {
                return Err(TokpackError::InvalidModel(
                    "non-empty shard cannot use empty frequency model".to_string(),
                ));
            }
            if header.total_tokens > 0 {
                Ok(ReaderModel::RansOrder0(DecodeTable::from_model(
                    &freq_model,
                )?))
            } else {
                Ok(ReaderModel::Empty)
            }
        }
        CodecId::BigramLzRans => {
            if header.prob_bits != V2_EV_PROB_BITS {
                return Err(TokpackError::CorruptHeader(format!(
                    "BigramLzRans requires prob_bits={V2_EV_PROB_BITS}, got {}",
                    header.prob_bits
                )));
            }
            let v2_model = BigramLzModel::read_from(model_cursor, header.dtype, header.vocab_size)?;
            if header.total_tokens > 0 && v2_model.ev_table.is_none() {
                return Err(TokpackError::InvalidModel(
                    "non-empty shard cannot use empty event model".to_string(),
                ));
            }
            if header.total_tokens > 0 {
                match header.dtype {
                    Dtype::U16 => {
                        let tables = v2_model.build_fast_u16_tables()?;
                        let ev_table = v2_model.ev_table.ok_or_else(|| {
                            TokpackError::InvalidModel(
                                "non-empty shard cannot use empty event model".to_string(),
                            )
                        })?;
                        Ok(ReaderModel::BigramLzU16(Box::new(FastV2U16Reader {
                            ev_table,
                            dist_table: v2_model.dist_table,
                            tables,
                        })))
                    }
                    Dtype::U32 => Ok(ReaderModel::BigramLzU32(Box::new(v2_model))),
                }
            } else {
                Ok(ReaderModel::Empty)
            }
        }
        CodecId::MultimodalRvqRans => {
            let rvq_model = RvqModel::read_from(
                model_cursor,
                header.vocab_size,
                header.prob_bits,
                header.total_tokens,
                header.block_tokens,
            )?;
            Ok(ReaderModel::MultimodalRvq(Box::new(rvq_model)))
        }
    }
}

impl TpkBlockDecoder {
    /// Parses and validates the trailing 8-byte `footer_offset` against `file_len`.
    pub fn parse_footer_offset(tail8: &[u8; 8], file_len: u64) -> Result<u64, TokpackError> {
        validate_file_len(file_len)?;
        let footer_offset = u64::from_le_bytes(*tail8);
        validate_footer_offset(footer_offset, file_len)
    }

    /// Builds and validates a block decoder from pre-fetched header+model prefix and footer index slices.
    pub fn from_metadata_slices(
        header_and_model: &[u8],
        footer_index_bytes: &[u8],
        footer_offset: u64,
        file_len: u64,
    ) -> Result<Self, TokpackError> {
        validate_file_len(file_len)?;
        if header_and_model.len() < HEADER_SIZE {
            return Err(TokpackError::CorruptHeader(format!(
                "header_and_model too short ({} bytes, minimum {HEADER_SIZE})",
                header_and_model.len()
            )));
        }

        let header_bytes = &header_and_model[..HEADER_SIZE];
        let mut header_cursor = Cursor::new(header_bytes);
        let header = Header::read_from(&mut header_cursor)?;
        validate_footer_offset(footer_offset, file_len)?;

        let max_model_bytes = (footer_offset - HEADER_SIZE as u64)
            .min((header_and_model.len() - HEADER_SIZE) as u64)
            as usize;
        let model_slice = &header_and_model[HEADER_SIZE..HEADER_SIZE + max_model_bytes];
        Self::from_validated_parts(
            header,
            header_bytes,
            model_slice,
            footer_index_bytes,
            footer_offset,
            file_len,
        )
    }

    fn from_validated_parts(
        header: Header,
        header_bytes: &[u8],
        model_slice: &[u8],
        footer_index_bytes: &[u8],
        footer_offset: u64,
        file_len: u64,
    ) -> Result<Self, TokpackError> {
        let mut model_cursor = Cursor::new(model_slice);
        let model = parse_reader_model(&header, &mut model_cursor)?;
        let model_len = model_cursor.position();
        let payload_start = (HEADER_SIZE as u64)
            .checked_add(model_len)
            .ok_or_else(|| TokpackError::CorruptIndex("payload_start overflow".to_string()))?;
        if payload_start > footer_offset {
            return Err(TokpackError::CorruptIndex(format!(
                "model_end {payload_start} exceeds footer_offset {footer_offset}"
            )));
        }

        let payload_len = footer_offset - payload_start;
        let index = BlockIndex::read_from_slice(
            footer_index_bytes,
            header.num_blocks,
            payload_len,
            header.total_tokens,
        )?;

        if let Some(expected_meta_crc) = index.metadata_crc32() {
            let actual_meta_crc = crc32_ieee_two(header_bytes, &model_slice[..model_len as usize]);
            if actual_meta_crc != expected_meta_crc {
                return Err(TokpackError::CorruptHeader(
                    "metadata CRC32 mismatch".to_string(),
                ));
            }
        }

        let first_offset = index.offsets.first().copied();
        let last_offset = index.offsets.last().copied();
        if first_offset != Some(0) || last_offset != Some(payload_len) {
            return Err(TokpackError::CorruptIndex(format!(
                "block index must span 0..={payload_len}, got {first_offset:?}..={last_offset:?}"
            )));
        }

        let min_block_bytes = match header.codec {
            CodecId::RansOrder0 => MIN_V1_BLOCK_BYTES,
            CodecId::BigramLzRans => MIN_V2_BLOCK_BYTES,
            CodecId::MultimodalRvqRans => match &model {
                ReaderModel::MultimodalRvq(m) => (m.num_groups as u64) * MIN_V3_GROUP_BYTES,
                _ => 0,
            },
        };
        for (block_idx, pair) in index.offsets.windows(2).enumerate() {
            let block_bytes = pair[1] - pair[0];
            if block_bytes < min_block_bytes {
                return Err(TokpackError::CorruptIndex(format!(
                    "block {block_idx} payload length {block_bytes} is below minimum {min_block_bytes}"
                )));
            }
        }

        Ok(Self {
            header,
            model,
            index,
            payload_start,
            file_len,
        })
    }

    /// Returns the parsed `.tpk` container header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Returns the multimodal tensor shape (`[T, Q]` or `[T, H, W]`) when `CodecId::MultimodalRvqRans` is used.
    pub fn tensor_shape(&self) -> Option<&[u64]> {
        match &self.model {
            ReaderModel::MultimodalRvq(m) => Some(&m.shape_dims),
            _ => None,
        }
    }

    /// Returns whether the optional metadata CRC-32 footer checksum is present and verified.
    pub fn has_metadata_crc32(&self) -> bool {
        self.index.metadata_crc32().is_some()
    }

    /// Returns the embedded document count when the `DOC1` footer extension is present.
    pub fn doc_count(&self) -> Option<usize> {
        self.index.doc_index.as_ref().map(|d| d.doc_count())
    }

    /// Returns the SHA-256 hex digest over the `DOC1` `doc_starts` array when present.
    #[cfg(feature = "native")]
    pub fn doc_index_sha256(&self) -> Option<String> {
        self.index.doc_index.as_ref().map(|d| d.sha256_hex())
    }

    /// Returns the `(start_token, end_token)` range for document `doc_idx`.
    pub fn doc_range(&self, doc_idx: usize) -> Result<(u64, u64), TokpackError> {
        match &self.index.doc_index {
            Some(doc_index) => doc_index.doc_range(doc_idx),
            None => Err(TokpackError::CorruptFooter(
                "missing DOC1 document index footer extension".to_string(),
            )),
        }
    }

    /// Returns the byte offset where compressed block payloads begin.
    pub fn payload_start(&self) -> u64 {
        self.payload_start
    }

    /// Returns the total `.tpk` container byte length.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns the absolute `(start_byte, end_byte)` range for `block_idx` in the container.
    pub fn block_byte_range(&self, block_idx: u64) -> Result<(u64, u64), TokpackError> {
        if block_idx >= self.header.num_blocks {
            return Err(TokpackError::OutOfBounds {
                requested: block_idx,
                total: self.header.num_blocks,
            });
        }
        let idx = block_idx as usize;
        let start = self
            .payload_start
            .checked_add(self.index.offsets[idx])
            .ok_or_else(|| TokpackError::CorruptIndex("block start offset overflow".to_string()))?;
        let end = self
            .payload_start
            .checked_add(self.index.offsets[idx + 1])
            .ok_or_else(|| TokpackError::CorruptIndex("block end offset overflow".to_string()))?;
        Ok((start, end))
    }

    /// Decodes a pre-fetched `u16` block payload at `block_idx` into `out`.
    pub fn decode_block_payload_u16(
        &self,
        block_idx: u64,
        payload: &[u8],
        out: &mut Vec<u16>,
    ) -> Result<(), TokpackError> {
        self.decode_block_payload(block_idx, payload, out)
    }

    /// Decodes a pre-fetched `u32` block payload at `block_idx` into `out`.
    pub fn decode_block_payload_u32(
        &self,
        block_idx: u64,
        payload: &[u8],
        out: &mut Vec<u32>,
    ) -> Result<(), TokpackError> {
        self.decode_block_payload(block_idx, payload, out)
    }

    fn check_dtype(&self, expected: Dtype) -> Result<(), TokpackError> {
        if self.header.dtype != expected {
            return Err(TokpackError::CorruptHeader(format!(
                "dtype mismatch: shard has {:?}, requested {:?}",
                self.header.dtype, expected
            )));
        }
        Ok(())
    }

    fn block_token_count(&self, block_idx: u64) -> Result<usize, TokpackError> {
        let block_start = block_idx * u64::from(self.header.block_tokens);
        let remaining = self.header.total_tokens - block_start;
        let count_u64 = remaining.min(u64::from(self.header.block_tokens));
        usize::try_from(count_u64).map_err(|_| TokpackError::OutOfBounds {
            requested: count_u64,
            total: usize::MAX as u64,
        })
    }

    fn ensure_nonempty_model(&self) -> Result<&ReaderModel, TokpackError> {
        if matches!(self.model, ReaderModel::Empty) {
            return Err(TokpackError::InvalidModel(
                "missing decode model for non-empty shard".to_string(),
            ));
        }
        Ok(&self.model)
    }

    fn decode_block_payload<T: ReaderToken>(
        &self,
        block_idx: u64,
        payload: &[u8],
        out: &mut Vec<T>,
    ) -> Result<(), TokpackError> {
        self.check_dtype(T::DTYPE)?;
        let (start, end) = self.block_byte_range(block_idx)?;
        if payload.len() as u64 != end - start {
            return Err(TokpackError::CorruptBlock(block_idx as usize));
        }
        if let Some(expected_crc) = self.index.block_crc32(block_idx as usize) {
            if crc32_ieee(payload) != expected_crc {
                return Err(TokpackError::CorruptBlock(block_idx as usize));
            }
        }
        let model = self.ensure_nonempty_model()?;
        let count = self.block_token_count(block_idx)?;
        try_resize_zeroed(out, count, self.header.total_tokens)?;
        if let Err(err) = decode_block_indexed::<T>(payload, count, model, out, block_idx as usize)
        {
            out.clear();
            return Err(err);
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
impl TpkReader {
    /// Opens and validates a `.tpk` container header, frequency model, and block index via `mmap`.
    pub fn open(path: &Path) -> Result<Self, TokpackError> {
        let file = File::open(path)?;
        let meta_len = file.metadata()?.len();
        if meta_len < (HEADER_SIZE + 8) as u64 {
            return Err(TokpackError::CorruptHeader(format!(
                "file too short ({meta_len} bytes, minimum {})",
                HEADER_SIZE + 8
            )));
        }

        // SAFETY: `file` is open for reading and `TpkReader` only exposes immutable `&[u8]`
        // slices derived from `mmap`, assuming the underlying file is not truncated or mutated
        // concurrently while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(ReaderBacking::Mmap(mmap))
    }

    /// Opens and validates a `.tpk` container from an in-memory byte buffer.
    pub fn open_bytes(bytes: Vec<u8>) -> Result<Self, TokpackError> {
        Self::from_backing(ReaderBacking::Owned(bytes))
    }

    fn from_backing(backing: ReaderBacking) -> Result<Self, TokpackError> {
        let data = backing.as_slice();
        let file_len = data.len();
        validate_file_len(file_len as u64)?;

        let header_bytes = &data[..HEADER_SIZE];
        let mut header_cursor = Cursor::new(header_bytes);
        let header = Header::read_from(&mut header_cursor)?;

        let tail8: &[u8; 8] = data[file_len - 8..file_len].try_into().unwrap();
        let footer_offset_u64 = TpkBlockDecoder::parse_footer_offset(tail8, file_len as u64)?;
        let footer_offset = footer_offset_u64 as usize;

        let decoder = TpkBlockDecoder::from_validated_parts(
            header,
            header_bytes,
            &data[HEADER_SIZE..footer_offset],
            &data[footer_offset..file_len - 8],
            footer_offset_u64,
            file_len as u64,
        )?;

        Ok(Self { backing, decoder })
    }

    /// Returns the parsed `.tpk` container header.
    pub fn header(&self) -> &Header {
        self.decoder.header()
    }

    /// Returns the multimodal tensor shape (`[T, Q]` or `[T, H, W]`) when `CodecId::MultimodalRvqRans` is used.
    pub fn tensor_shape(&self) -> Option<&[u64]> {
        self.decoder.tensor_shape()
    }

    /// Decodes `num_frames` contiguous `u16` frames starting at `start_frame` into `out`.
    pub fn read_frames_u16(
        &self,
        start_frame: u64,
        num_frames: usize,
        out: &mut Vec<u16>,
    ) -> Result<(), TokpackError> {
        self.read_frames_inner(start_frame, num_frames, out)
    }

    /// Decodes `num_frames` contiguous `u32` frames starting at `start_frame` into `out`.
    pub fn read_frames_u32(
        &self,
        start_frame: u64,
        num_frames: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), TokpackError> {
        self.read_frames_inner(start_frame, num_frames, out)
    }

    fn read_frames_inner<T: ReaderToken>(
        &self,
        start_frame: u64,
        num_frames: usize,
        out: &mut Vec<T>,
    ) -> Result<(), TokpackError> {
        self.decoder.check_dtype(T::DTYPE)?;
        let (total_frames, frame_stride) = match &self.decoder.model {
            ReaderModel::MultimodalRvq(m) => (m.shape_dims[0], m.frame_stride),
            _ => {
                return Err(TokpackError::InvalidModel(
                    "read_frames requires a CodecId::MultimodalRvqRans shard".to_string(),
                ));
            }
        };
        let end_frame =
            start_frame
                .checked_add(num_frames as u64)
                .ok_or(TokpackError::OutOfBounds {
                    requested: u64::MAX,
                    total: total_frames,
                })?;
        if end_frame > total_frames {
            return Err(TokpackError::OutOfBounds {
                requested: end_frame,
                total: total_frames,
            });
        }
        let start_tok = start_frame
            .checked_mul(frame_stride)
            .ok_or(TokpackError::OutOfBounds {
                requested: u64::MAX,
                total: self.decoder.header.total_tokens,
            })?;
        let len_toks_u64 =
            (num_frames as u64)
                .checked_mul(frame_stride)
                .ok_or(TokpackError::OutOfBounds {
                    requested: u64::MAX,
                    total: self.decoder.header.total_tokens,
                })?;
        let len_toks = usize::try_from(len_toks_u64).map_err(|_| TokpackError::OutOfBounds {
            requested: len_toks_u64,
            total: usize::MAX as u64,
        })?;
        self.read_range_inner(start_tok, len_toks, out)
    }

    /// Decodes a single `u16` block at `block_idx` into `out`.
    pub fn read_block_u16(&self, block_idx: u64, out: &mut Vec<u16>) -> Result<(), TokpackError> {
        self.read_block_inner(block_idx, out)
    }

    /// Decodes a single `u32` block at `block_idx` into `out`.
    pub fn read_block_u32(&self, block_idx: u64, out: &mut Vec<u32>) -> Result<(), TokpackError> {
        self.read_block_inner(block_idx, out)
    }

    /// Decodes `len` `u16` tokens starting at `start` into `out`.
    pub fn read_range_u16(
        &self,
        start: u64,
        len: usize,
        out: &mut Vec<u16>,
    ) -> Result<(), TokpackError> {
        self.read_range_inner(start, len, out)
    }

    /// Decodes `len` `u32` tokens starting at `start` into `out`.
    pub fn read_range_u32(
        &self,
        start: u64,
        len: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), TokpackError> {
        self.read_range_inner(start, len, out)
    }

    /// Decodes all `u16` tokens in the shard in parallel.
    pub fn read_all_u16(&self) -> Result<Vec<u16>, TokpackError> {
        self.read_all_inner()
    }

    /// Decodes all `u32` tokens in the shard in parallel.
    pub fn read_all_u32(&self) -> Result<Vec<u32>, TokpackError> {
        self.read_all_inner()
    }

    /// Decodes all blocks in parallel and verifies their raw little-endian bytes against `header.sha256`.
    pub fn verify_sha256(&self) -> Result<(), TokpackError> {
        match self.decoder.header.dtype {
            Dtype::U16 => self.verify_sha256_inner::<u16>(),
            Dtype::U32 => self.verify_sha256_inner::<u32>(),
        }
    }

    /// Returns whether the optional metadata CRC-32 footer checksum is present and verified.
    pub fn has_metadata_crc32(&self) -> bool {
        self.decoder.has_metadata_crc32()
    }

    /// Returns the embedded document count when the `DOC1` footer extension is present.
    pub fn doc_count(&self) -> Option<usize> {
        self.decoder.doc_count()
    }

    /// Returns the SHA-256 hex digest over the `DOC1` `doc_starts` array when present.
    pub fn doc_index_sha256(&self) -> Option<String> {
        self.decoder.doc_index_sha256()
    }

    /// Returns the `(start_token, end_token)` range for document `doc_idx`.
    pub fn doc_range(&self, doc_idx: usize) -> Result<(u64, u64), TokpackError> {
        self.decoder.doc_range(doc_idx)
    }

    /// Decodes all `u16` tokens of document `doc_idx` into `out`.
    pub fn read_doc_u16(&self, doc_idx: usize, out: &mut Vec<u16>) -> Result<(), TokpackError> {
        self.read_doc_inner(doc_idx, out)
    }

    /// Decodes all `u32` tokens of document `doc_idx` into `out`.
    pub fn read_doc_u32(&self, doc_idx: usize, out: &mut Vec<u32>) -> Result<(), TokpackError> {
        self.read_doc_inner(doc_idx, out)
    }

    fn read_doc_inner<T: ReaderToken>(
        &self,
        doc_idx: usize,
        out: &mut Vec<T>,
    ) -> Result<(), TokpackError> {
        let (start, end) = self.decoder.doc_range(doc_idx)?;
        let len_u64 = end - start;
        let len = usize::try_from(len_u64).map_err(|_| TokpackError::OutOfBounds {
            requested: len_u64,
            total: usize::MAX as u64,
        })?;
        self.read_range_inner(start, len, out)
    }

    fn block_payload(&self, block_idx: u64) -> &[u8] {
        let idx = block_idx as usize;
        let start = self.decoder.payload_start as usize + self.decoder.index.offsets[idx] as usize;
        let end =
            self.decoder.payload_start as usize + self.decoder.index.offsets[idx + 1] as usize;
        &self.backing.as_slice()[start..end]
    }

    fn read_block_inner<T: ReaderToken>(
        &self,
        block_idx: u64,
        out: &mut Vec<T>,
    ) -> Result<(), TokpackError> {
        self.decoder.check_dtype(T::DTYPE)?;
        let (start, end) = self.decoder.block_byte_range(block_idx)?;
        let payload = &self.backing.as_slice()[start as usize..end as usize];
        self.decoder.decode_block_payload(block_idx, payload, out)
    }

    fn read_range_inner<T: ReaderToken>(
        &self,
        start: u64,
        len: usize,
        out: &mut Vec<T>,
    ) -> Result<(), TokpackError> {
        let header = &self.decoder.header;
        self.decoder.check_dtype(T::DTYPE)?;
        let end = start
            .checked_add(len as u64)
            .ok_or(TokpackError::OutOfBounds {
                requested: u64::MAX,
                total: header.total_tokens,
            })?;
        if end > header.total_tokens {
            return Err(TokpackError::OutOfBounds {
                requested: end,
                total: header.total_tokens,
            });
        }

        out.clear();
        if len == 0 {
            return Ok(());
        }

        let _ = self.decoder.ensure_nonempty_model()?;
        let bt = u64::from(header.block_tokens);
        let first_block = start / bt;
        let last_block = (end - 1) / bt;

        out.try_reserve(len)
            .map_err(|_| TokpackError::OutOfBounds {
                requested: len as u64,
                total: header.total_tokens,
            })?;
        let mut block_buf = Vec::new();
        for block_idx in first_block..=last_block {
            let count = self.decoder.block_token_count(block_idx)?;
            let payload = self.block_payload(block_idx);
            if let Err(err) = self
                .decoder
                .decode_block_payload(block_idx, payload, &mut block_buf)
            {
                out.clear();
                return Err(err);
            }

            let block_start_tok = block_idx * bt;
            let slice_start = if block_idx == first_block {
                (start - block_start_tok) as usize
            } else {
                0
            };
            let slice_end = if block_idx == last_block {
                (end - block_start_tok) as usize
            } else {
                count
            };
            out.extend_from_slice(&block_buf[slice_start..slice_end]);
        }

        Ok(())
    }

    fn read_all_inner<T: ReaderToken>(&self) -> Result<Vec<T>, TokpackError> {
        let header = &self.decoder.header;
        self.decoder.check_dtype(T::DTYPE)?;
        if header.total_tokens == 0 {
            return Ok(Vec::new());
        }

        let model = self.decoder.ensure_nonempty_model()?;
        let total =
            usize::try_from(header.total_tokens).map_err(|_| TokpackError::OutOfBounds {
                requested: header.total_tokens,
                total: usize::MAX as u64,
            })?;
        let block_tokens =
            usize::try_from(header.block_tokens).map_err(|_| TokpackError::OutOfBounds {
                requested: u64::from(header.block_tokens),
                total: usize::MAX as u64,
            })?;
        let mut out = Vec::new();
        try_resize_zeroed(&mut out, total, header.total_tokens)?;
        out.par_chunks_mut(block_tokens)
            .enumerate()
            .try_for_each(|(idx, chunk)| {
                let payload = self.block_payload(idx as u64);
                decode_block_indexed::<T>(payload, chunk.len(), model, chunk, idx)
            })?;
        Ok(out)
    }

    fn verify_sha256_inner<T: ReaderToken>(&self) -> Result<(), TokpackError> {
        let header = &self.decoder.header;
        let mut hasher = Sha256::new();
        let num_blocks = header.num_blocks;
        if num_blocks > 0 {
            let _ = self.decoder.ensure_nonempty_model()?;
            // Decode in bounded parallel batches so large shards keep memory bounded (~16 MB) while
            // saturating Rayon workers and feeding SHA-256 sequentially in block order.
            let bytes_per_block =
                u64::from(header.block_tokens) * (std::mem::size_of::<T>() as u64);
            let max_by_mem = ((16 * 1024 * 1024) / bytes_per_block.max(1)).max(1);
            let batch_blocks = ((rayon::current_num_threads().max(1) * 4) as u64)
                .min(max_by_mem)
                .clamp(1, 256);
            let mut batch_start = 0u64;
            while batch_start < num_blocks {
                let batch_end = (batch_start + batch_blocks).min(num_blocks);
                let decoded_blocks: Vec<Vec<T>> = (batch_start..batch_end)
                    .into_par_iter()
                    .map(|block_idx| {
                        let payload = self.block_payload(block_idx);
                        let mut buf = Vec::new();
                        self.decoder
                            .decode_block_payload(block_idx, payload, &mut buf)?;
                        Ok(buf)
                    })
                    .collect::<Result<Vec<_>, TokpackError>>()?;
                for buf in &decoded_blocks {
                    T::update_sha256(&mut hasher, buf);
                }
                batch_start = batch_end;
            }
        }

        let digest: [u8; 32] = hasher.finalize().into();
        if digest == header.sha256 {
            Ok(())
        } else {
            Err(TokpackError::ChecksumMismatch)
        }
    }
}

fn try_resize_zeroed<T: Copy + Default>(
    buf: &mut Vec<T>,
    len: usize,
    total: u64,
) -> Result<(), TokpackError> {
    if len > buf.len() {
        buf.try_reserve(len - buf.len())
            .map_err(|_| TokpackError::OutOfBounds {
                requested: len as u64,
                total,
            })?;
    }
    buf.resize(len, T::default());
    Ok(())
}

fn decode_block_indexed<T: ReaderToken>(
    payload: &[u8],
    count: usize,
    model: &ReaderModel,
    out: &mut [T],
    block_idx: usize,
) -> Result<(), TokpackError> {
    let res = match model {
        ReaderModel::Empty => {
            return Err(TokpackError::InvalidModel(
                "missing decode model for non-empty shard".to_string(),
            ));
        }
        ReaderModel::RansOrder0(table) => T::decode_block(payload, count, table, out),
        ReaderModel::BigramLzU16(v2_reader) => {
            T::decode_block_v2_u16(payload, count, v2_reader, out)
        }
        ReaderModel::BigramLzU32(v2_model) => T::decode_block_v2_u32(payload, count, v2_model, out),
        ReaderModel::MultimodalRvq(rvq_model) => T::decode_block_v3(payload, count, rvq_model, out),
    };
    res.map_err(|err| match err {
        TokpackError::CorruptBlock(_) => TokpackError::CorruptBlock(block_idx),
        other => other,
    })
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use crate::{write_u16_file, write_u32_file, Dtype, HEADER_SIZE};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(name: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("tokpack_test_{pid}_{id}_{name}.tpk"));
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn zipfian_u16_tokens(len: usize, vocab_size: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(len);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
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
    fn test_roundtrip_partial_final_block_and_cross_block_range() {
        let tmp = TempFile::new("partial_final_block");
        let tokens = zipfian_u16_tokens(10_000, 4096);
        let header =
            write_u16_file(tmp.path(), &tokens, 4096, 4096).expect("write_u16_file should succeed");
        assert_eq!(header.dtype, Dtype::U16);
        assert_eq!(header.total_tokens, 10_000);
        assert_eq!(header.num_blocks, 3);
        assert_eq!(header.block_tokens, 4096);

        let reader = TpkReader::open(tmp.path()).expect("open should succeed");
        assert_eq!(reader.header(), &header);
        reader
            .verify_sha256()
            .expect("verify_sha256 should succeed");

        let mut block2 = Vec::new();
        reader
            .read_block_u16(2, &mut block2)
            .expect("read_block_u16(2) should succeed");
        assert_eq!(block2.len(), 1808);
        assert_eq!(block2, tokens[8192..10_000]);

        let mut range1 = Vec::new();
        reader
            .read_range_u16(4090, 20, &mut range1)
            .expect("cross-block range 4090..4110 should succeed");
        assert_eq!(range1, tokens[4090..4110]);

        let mut range2 = Vec::new();
        reader
            .read_range_u16(8190, 1810, &mut range2)
            .expect("cross-block range 8190..10000 should succeed");
        assert_eq!(range2, tokens[8190..10_000]);

        let mut empty_range = vec![123u16];
        reader
            .read_range_u16(0, 0, &mut empty_range)
            .expect("read_range_u16(0, 0) should succeed");
        assert!(empty_range.is_empty());

        reader
            .read_range_u16(10_000, 0, &mut empty_range)
            .expect("read_range_u16(10_000, 0) at end should succeed");
        assert!(empty_range.is_empty());

        let all = reader.read_all_u16().expect("read_all_u16 should succeed");
        assert_eq!(all, tokens);
    }

    #[test]
    fn test_empty_shard_roundtrip() {
        let tmp = TempFile::new("empty_shard");
        let header = write_u16_file(tmp.path(), &[], 0, 4096)
            .expect("writing empty u16 shard should succeed");
        assert_eq!(header.total_tokens, 0);
        assert_eq!(header.num_blocks, 0);

        let reader = TpkReader::open(tmp.path()).expect("open empty shard should succeed");
        reader
            .verify_sha256()
            .expect("empty shard verify_sha256 should succeed");

        let mut range = vec![99u16];
        reader
            .read_range_u16(0, 0, &mut range)
            .expect("read_range_u16(0, 0) on empty shard should succeed");
        assert!(range.is_empty());

        let mut blk = Vec::new();
        let err = reader.read_block_u16(0, &mut blk).unwrap_err();
        assert!(
            matches!(
                err,
                TokpackError::OutOfBounds {
                    requested: 0,
                    total: 0
                }
            ),
            "got {err:?}"
        );

        assert!(reader.read_all_u16().unwrap().is_empty());
    }

    #[test]
    fn test_u32_shard_roundtrip() {
        let tmp = TempFile::new("u32_shard");
        let vocab_size = 128_256u32;
        let mut tokens = Vec::with_capacity(9_000);
        for i in 0..9_000u32 {
            let tok = match i % 10 {
                0..=3 => i % 16,
                4..=6 => 100 + (i % 500),
                7..=8 => 50_000 + (i % 2000),
                _ => 120_000 + (i % 8_001),
            };
            tokens.push(tok);
        }

        let header = write_u32_file(tmp.path(), &tokens, vocab_size, 4096)
            .expect("write_u32_file should succeed");
        assert_eq!(header.dtype, Dtype::U32);
        assert_eq!(header.total_tokens, 9_000);
        assert_eq!(header.num_blocks, 3);

        let reader = TpkReader::open(tmp.path()).expect("open u32 shard should succeed");
        reader
            .verify_sha256()
            .expect("u32 verify_sha256 should succeed");

        let mut block = Vec::new();
        reader.read_block_u32(2, &mut block).unwrap();
        assert_eq!(block, tokens[8192..9000]);

        let mut range = Vec::new();
        reader.read_range_u32(4000, 300, &mut range).unwrap();
        assert_eq!(range, tokens[4000..4300]);

        let all = reader.read_all_u32().unwrap();
        assert_eq!(all, tokens);
    }

    #[test]
    fn test_tampered_payload_fails_verify() {
        let tmp = TempFile::new("tampered_payload");
        let tokens = zipfian_u16_tokens(5000, 1024);
        write_u16_file(tmp.path(), &tokens, 1024, 4096).unwrap();

        let mut bytes = fs::read(tmp.path()).unwrap();
        let len = bytes.len();
        let footer_offset = u64::from_le_bytes(bytes[len - 8..len].try_into().unwrap()) as usize;
        // Flip the last byte of compressed block payload right before BlockIndex.
        bytes[footer_offset - 1] ^= 0xFF;
        fs::write(tmp.path(), &bytes).unwrap();

        let reader = TpkReader::open(tmp.path()).unwrap();
        let mut blk0 = Vec::new();
        reader
            .read_block_u16(0, &mut blk0)
            .expect("untampered block 0 should still decode");
        assert_eq!(blk0, tokens[..4096]);

        let err = reader.verify_sha256().unwrap_err();
        assert!(
            matches!(
                err,
                TokpackError::ChecksumMismatch | TokpackError::CorruptBlock(1)
            ),
            "expected ChecksumMismatch or CorruptBlock(1), got {err:?}"
        );

        // Flipping header.sha256 without updating metadata_crc32 fails immediately on open.
        let mut bytes2 = fs::read(tmp.path()).unwrap();
        bytes2[footer_offset - 1] ^= 0xFF;
        bytes2[33] ^= 0x01;
        fs::write(tmp.path(), &bytes2).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err(),
            Some(TokpackError::CorruptHeader(_))
        ));

        // Also test explicit ChecksumMismatch when metadata_crc32 matches the tampered header.
        let payload_start = reader.decoder.payload_start() as usize;
        let new_meta_crc = crc32_ieee(&bytes2[..payload_start]);
        let meta_crc_pos = bytes2.len() - 12;
        bytes2[meta_crc_pos..meta_crc_pos + 4].copy_from_slice(&new_meta_crc.to_le_bytes());
        fs::write(tmp.path(), &bytes2).unwrap();

        let reader2 = TpkReader::open(tmp.path()).unwrap();
        let err2 = reader2.verify_sha256().unwrap_err();
        assert!(
            matches!(err2, TokpackError::ChecksumMismatch),
            "expected ChecksumMismatch, got {err2:?}"
        );
    }

    #[test]
    fn test_out_of_bounds_range_returns_error() {
        let tmp = TempFile::new("oob_range");
        let tokens = zipfian_u16_tokens(10_000, 512);
        write_u16_file(tmp.path(), &tokens, 512, 4096).unwrap();

        let reader = TpkReader::open(tmp.path()).unwrap();
        let mut out = Vec::new();

        let err = reader.read_range_u16(9995, 10, &mut out).unwrap_err();
        assert!(
            matches!(
                err,
                TokpackError::OutOfBounds {
                    requested: 10_005,
                    total: 10_000
                }
            ),
            "got {err:?}"
        );

        let err_overflow = reader.read_range_u16(u64::MAX, 1, &mut out).unwrap_err();
        assert!(
            matches!(err_overflow, TokpackError::OutOfBounds { .. }),
            "got {err_overflow:?}"
        );

        let err_zero_len_oob = reader.read_range_u16(10_001, 0, &mut out).unwrap_err();
        assert!(
            matches!(
                err_zero_len_oob,
                TokpackError::OutOfBounds {
                    requested: 10_001,
                    total: 10_000
                }
            ),
            "got {err_zero_len_oob:?}"
        );

        let err_blk = reader.read_block_u16(3, &mut out).unwrap_err();
        assert!(
            matches!(
                err_blk,
                TokpackError::OutOfBounds {
                    requested: 3,
                    total: 3
                }
            ),
            "got {err_blk:?}"
        );
    }

    #[test]
    fn test_dtype_mismatch_returns_corrupt_header() {
        let tmp16 = TempFile::new("dtype_u16");
        write_u16_file(tmp16.path(), &[1, 2, 3, 4], 16, 4).unwrap();
        let r16 = TpkReader::open(tmp16.path()).unwrap();

        let mut out32 = Vec::new();
        assert!(matches!(
            r16.read_block_u32(0, &mut out32).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r16.read_range_u32(0, 2, &mut out32).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r16.read_range_u32(0, 0, &mut out32).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r16.read_all_u32().unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));

        let tmp32 = TempFile::new("dtype_u32");
        write_u32_file(tmp32.path(), &[1, 2, 3, 4], 70_000, 4).unwrap();
        let r32 = TpkReader::open(tmp32.path()).unwrap();

        let mut out16 = Vec::new();
        assert!(matches!(
            r32.read_block_u16(0, &mut out16).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r32.read_range_u16(0, 2, &mut out16).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r32.read_range_u16(0, 0, &mut out16).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            r32.read_all_u16().unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
    }

    #[test]
    fn test_truncated_and_corrupt_footer_or_index_rejected() {
        let tmp = TempFile::new("corrupt_container");
        let tokens = zipfian_u16_tokens(500, 128);
        write_u16_file(tmp.path(), &tokens, 128, 256).unwrap();
        let orig = fs::read(tmp.path()).unwrap();

        // 1. Truncated below HEADER_SIZE + 8
        for trunc_len in [0usize, 10, HEADER_SIZE, HEADER_SIZE + 7] {
            fs::write(tmp.path(), &orig[..trunc_len]).unwrap();
            let err = TpkReader::open(tmp.path()).err().unwrap();
            assert!(
                matches!(err, TokpackError::CorruptHeader(_)),
                "trunc_len={trunc_len} expected CorruptHeader, got {err:?}"
            );
        }

        // 2. footer_offset < HEADER_SIZE or > file_len - 8
        let mut bad_footer_low = orig.clone();
        let len = bad_footer_low.len();
        bad_footer_low[len - 8..len].copy_from_slice(&((HEADER_SIZE - 1) as u64).to_le_bytes());
        fs::write(tmp.path(), &bad_footer_low).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptIndex(_)
        ));

        let mut bad_footer_high = orig.clone();
        bad_footer_high[len - 8..len].copy_from_slice(&((len - 7) as u64).to_le_bytes());
        fs::write(tmp.path(), &bad_footer_high).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptIndex(_)
        ));

        // 3. Truncated mid-payload (footer_offset points past file_len - 8)
        fs::write(tmp.path(), &orig[..orig.len() - 10]).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptIndex(_) | TokpackError::InvalidModel(_) | TokpackError::Io(_)
        ));

        // 4. offsets[0] != 0 and offsets[last] != payload_len
        let footer_offset = u64::from_le_bytes(orig[len - 8..len].try_into().unwrap()) as usize;
        let mut nonzero_first_offset = orig.clone();
        nonzero_first_offset[footer_offset..footer_offset + 8].copy_from_slice(&1u64.to_le_bytes());
        fs::write(tmp.path(), &nonzero_first_offset).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptIndex(_)
        ));

        let num_blocks = u64::from_le_bytes(orig[25..33].try_into().unwrap()) as usize;
        let mut short_last_offset = orig.clone();
        let last_off_pos = footer_offset + num_blocks * 8;
        let orig_last = u64::from_le_bytes(
            short_last_offset[last_off_pos..last_off_pos + 8]
                .try_into()
                .unwrap(),
        );
        short_last_offset[last_off_pos..last_off_pos + 8]
            .copy_from_slice(&(orig_last - 1).to_le_bytes());
        fs::write(tmp.path(), &short_last_offset).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptIndex(_)
        ));

        // 5. Flip 1 bit in block 0 payload -> per-block CRC32 rejects partial read immediately
        let mut flipped = orig;
        let reader_orig = TpkReader::open_bytes(flipped.clone()).unwrap();
        let (b0_start, b0_end) = reader_orig.decoder.block_byte_range(0).unwrap();
        assert!(b0_end > b0_start);
        flipped[b0_start as usize] ^= 0x01;
        let reader_bad = TpkReader::open_bytes(flipped).unwrap();
        let mut out_u16 = Vec::new();
        assert!(matches!(
            reader_bad.read_block_u16(0, &mut out_u16),
            Err(TokpackError::CorruptBlock(0))
        ));
    }

    #[test]
    fn test_writer_validates_inputs_upfront() {
        let tmp = TempFile::new("writer_validation");

        assert!(matches!(
            write_u16_file(tmp.path(), &[1, 2], 10, 0).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            write_u32_file(tmp.path(), &[1, 2], 10, 0).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            write_u16_file(tmp.path(), &[1, 2], 65_537, 16).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            write_u16_file(tmp.path(), &[1, 2], 0, 16).unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            write_u16_file(tmp.path(), &[10], 10, 16).unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(!tmp.path().exists(), "failed writes should not create file");
    }

    #[test]
    fn test_open_validates_header_before_footer_offset() {
        let tmp = TempFile::new("header_before_footer");

        // 128 non-zero bytes with bad trailing footer_offset must fail with InvalidMagic, not CorruptIndex.
        let mut non_tpk = vec![0xAAu8; 128];
        non_tpk[120..128].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(tmp.path(), &non_tpk).unwrap();
        let err = TpkReader::open(tmp.path()).err().unwrap();
        assert!(matches!(err, TokpackError::InvalidMagic), "got {err:?}");

        // Future version (>= 73 bytes) with bad trailing footer_offset must fail with UnsupportedVersion.
        let mut future_ver = vec![0u8; 128];
        future_ver[0..4].copy_from_slice(crate::MAGIC);
        future_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        future_ver[120..128].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(tmp.path(), &future_ver).unwrap();
        let err = TpkReader::open(tmp.path()).err().unwrap();
        assert!(
            matches!(err, TokpackError::UnsupportedVersion(99)),
            "got {err:?}"
        );
    }

    #[test]
    fn test_open_rejects_empty_model_for_non_empty_shard() {
        let tmp = TempFile::new("empty_model_nonempty_shard");
        let header = Header {
            version: crate::FORMAT_VERSION,
            dtype: Dtype::U16,
            codec: crate::CodecId::RansOrder0,
            prob_bits: crate::DEFAULT_PROB_BITS,
            vocab_size: 16,
            block_tokens: 4,
            total_tokens: 4,
            num_blocks: 1,
            sha256: [0u8; 32],
        };

        let mut buf = Vec::new();
        header.write_to(&mut buf).unwrap();
        // Serialized empty FreqModel (num_active = 0)
        buf.extend_from_slice(&0u32.to_le_bytes());
        let footer_offset = buf.len() as u64;
        // BlockIndex for 1 empty block [0, 0]
        BlockIndex {
            offsets: vec![0, 0],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        }
        .write_to(&mut buf)
        .unwrap();
        buf.extend_from_slice(&footer_offset.to_le_bytes());

        fs::write(tmp.path(), &buf).unwrap();
        let err = TpkReader::open(tmp.path()).err().unwrap();
        assert!(matches!(err, TokpackError::InvalidModel(_)), "got {err:?}");
    }

    fn text_like_u16_tokens(len: usize) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(len);
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let phrase_a: [u16; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        let phrase_b: [u16; 6] = [5, 6, 7, 8, 9, 10];
        let bigram_chain: [u16; 4] = [1, 2, 3, 4];

        while tokens.len() < len {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sel = (rng >> 32) % 100;
            if sel < 35 {
                let take = phrase_a.len().min(len - tokens.len());
                tokens.extend_from_slice(&phrase_a[..take]);
            } else if sel < 55 {
                let take = phrase_b.len().min(len - tokens.len());
                tokens.extend_from_slice(&phrase_b[..take]);
            } else if sel < 80 {
                let take = bigram_chain.len().min(len - tokens.len());
                tokens.extend_from_slice(&bigram_chain[..take]);
            } else {
                let tok = ((rng >> 48) as u32 % 4096) as u16;
                tokens.push(tok);
            }
        }
        tokens
    }

    #[test]
    fn test_v2_shard_roundtrip_u16_and_partial_block() {
        let v1_tmp = TempFile::new("v1_coexist_u16");
        let v2_tmp = TempFile::new("v2_partial_u16");
        let tokens = text_like_u16_tokens(10_000);

        let v1_header = crate::write_u16_file_with_codec(
            v1_tmp.path(),
            &tokens,
            4096,
            4096,
            crate::CodecId::RansOrder0,
        )
        .expect("v1 write_u16_file_with_codec should succeed");
        let v2_header = crate::write_u16_file_with_codec(
            v2_tmp.path(),
            &tokens,
            4096,
            4096,
            crate::CodecId::BigramLzRans,
        )
        .expect("v2 write_u16_file_with_codec should succeed");

        assert_eq!(v1_header.codec, crate::CodecId::RansOrder0);
        assert_eq!(v1_header.prob_bits, crate::DEFAULT_PROB_BITS);
        assert_eq!(v2_header.codec, crate::CodecId::BigramLzRans);
        assert_eq!(v2_header.prob_bits, crate::bigram_model::V2_EV_PROB_BITS);
        assert_eq!(v2_header.dtype, Dtype::U16);
        assert_eq!(v2_header.total_tokens, 10_000);
        assert_eq!(v2_header.num_blocks, 3);
        assert_eq!(v2_header.block_tokens, 4096);
        assert_eq!(v2_header.sha256, v1_header.sha256);

        let v1_reader = TpkReader::open(v1_tmp.path()).expect("v1 open should succeed");
        let v2_reader = TpkReader::open(v2_tmp.path()).expect("v2 open should succeed");
        assert_eq!(v1_reader.header(), &v1_header);
        assert_eq!(v2_reader.header(), &v2_header);

        v1_reader.verify_sha256().expect("v1 verify should succeed");
        v2_reader.verify_sha256().expect("v2 verify should succeed");

        let mut blk2 = Vec::new();
        v2_reader.read_block_u16(2, &mut blk2).unwrap();
        assert_eq!(blk2, tokens[8192..10_000]);

        let mut range = Vec::new();
        v2_reader.read_range_u16(4090, 30, &mut range).unwrap();
        assert_eq!(range, tokens[4090..4120]);

        let mut empty_range = vec![99u16];
        v2_reader
            .read_range_u16(10_000, 0, &mut empty_range)
            .unwrap();
        assert!(empty_range.is_empty());

        assert_eq!(v1_reader.read_all_u16().unwrap(), tokens);
        assert_eq!(v2_reader.read_all_u16().unwrap(), tokens);

        let v2_size = fs::metadata(v2_tmp.path()).unwrap().len();
        let v1_size = fs::metadata(v1_tmp.path()).unwrap().len();
        assert!(
            v2_size < v1_size,
            "expected v2 shard ({v2_size} B) < v1 shard ({v1_size} B)"
        );
    }

    #[test]
    fn test_v2_shard_roundtrip_u32() {
        let tmp = TempFile::new("v2_u32");
        let vocab_size = 128_256u32;
        let mut tokens = Vec::with_capacity(9_500);
        for i in 0..9_500u32 {
            let tok = match i % 10 {
                0..=3 => i % 16,
                4..=6 => 100 + (i % 400),
                7..=8 => 50_000 + (i % 2000),
                _ => 120_000 + (i % 8_001),
            };
            tokens.push(tok);
        }

        let header = crate::write_u32_file_with_codec(
            tmp.path(),
            &tokens,
            vocab_size,
            4096,
            crate::CodecId::BigramLzRans,
        )
        .expect("v2 write_u32_file_with_codec should succeed");
        assert_eq!(header.dtype, Dtype::U32);
        assert_eq!(header.codec, crate::CodecId::BigramLzRans);
        assert_eq!(header.prob_bits, crate::bigram_model::V2_EV_PROB_BITS);
        assert_eq!(header.total_tokens, 9_500);
        assert_eq!(header.num_blocks, 3);

        let reader = TpkReader::open(tmp.path()).expect("open v2 u32 should succeed");
        reader
            .verify_sha256()
            .expect("v2 u32 verify should succeed");

        let mut blk = Vec::new();
        reader.read_block_u32(2, &mut blk).unwrap();
        assert_eq!(blk, tokens[8192..9500]);

        let mut range = Vec::new();
        reader.read_range_u32(4000, 300, &mut range).unwrap();
        assert_eq!(range, tokens[4000..4300]);

        assert_eq!(reader.read_all_u32().unwrap(), tokens);
    }

    #[test]
    fn test_v2_empty_shard_and_tampered_sha256() {
        let empty_tmp = TempFile::new("v2_empty");
        let empty_header = crate::write_u16_file_with_codec(
            empty_tmp.path(),
            &[],
            0,
            4096,
            crate::CodecId::BigramLzRans,
        )
        .expect("v2 empty shard write should succeed");
        assert_eq!(empty_header.codec, crate::CodecId::BigramLzRans);
        assert_eq!(empty_header.total_tokens, 0);
        assert_eq!(empty_header.num_blocks, 0);

        let empty_reader = TpkReader::open(empty_tmp.path()).expect("open v2 empty should succeed");
        empty_reader
            .verify_sha256()
            .expect("v2 empty verify should succeed");
        assert!(empty_reader.read_all_u16().unwrap().is_empty());
        let mut range = vec![1u16];
        empty_reader.read_range_u16(0, 0, &mut range).unwrap();
        assert!(range.is_empty());

        let tmp = TempFile::new("v2_tampered");
        let tokens = text_like_u16_tokens(5_000);
        crate::write_u16_file_with_codec(
            tmp.path(),
            &tokens,
            4096,
            4096,
            crate::CodecId::BigramLzRans,
        )
        .unwrap();

        let orig = fs::read(tmp.path()).unwrap();
        let len = orig.len();
        let footer_offset = u64::from_le_bytes(orig[len - 8..len].try_into().unwrap()) as usize;

        // Tamper block 1 payload byte -> verify must fail with ChecksumMismatch or CorruptBlock(1)
        let mut bad_payload = orig.clone();
        bad_payload[footer_offset - 1] ^= 0xFF;
        fs::write(tmp.path(), &bad_payload).unwrap();
        let reader_bad_payload = TpkReader::open(tmp.path()).unwrap();
        let mut blk0 = Vec::new();
        reader_bad_payload.read_block_u16(0, &mut blk0).unwrap();
        assert_eq!(blk0, tokens[..4096]);
        let err = reader_bad_payload.verify_sha256().unwrap_err();
        assert!(
            matches!(
                err,
                TokpackError::ChecksumMismatch | TokpackError::CorruptBlock(1)
            ),
            "expected ChecksumMismatch or CorruptBlock(1), got {err:?}"
        );

        // Tamper header sha256 -> open must fail immediately due to metadata_crc32
        let mut bad_sha = orig.clone();
        bad_sha[33] ^= 0x01;
        fs::write(tmp.path(), &bad_sha).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err(),
            Some(TokpackError::CorruptHeader(_))
        ));

        // With metadata_crc32 updated to match the tampered header -> verify must fail with ChecksumMismatch
        let payload_start = TpkReader::open_bytes(orig).unwrap().decoder.payload_start() as usize;
        let new_meta_crc = crc32_ieee(&bad_sha[..payload_start]);
        let meta_crc_pos = bad_sha.len() - 12;
        bad_sha[meta_crc_pos..meta_crc_pos + 4].copy_from_slice(&new_meta_crc.to_le_bytes());
        fs::write(tmp.path(), &bad_sha).unwrap();
        let reader_bad_sha = TpkReader::open(tmp.path()).unwrap();
        assert!(matches!(
            reader_bad_sha.verify_sha256().unwrap_err(),
            TokpackError::ChecksumMismatch
        ));
    }

    #[test]
    fn test_v2_validation_and_corrupt_header_rejection() {
        let bad_tmp = TempFile::new("v2_bad_inputs");
        assert!(matches!(
            crate::write_u16_file_with_codec(
                bad_tmp.path(),
                &[1, 2],
                10,
                0,
                crate::CodecId::BigramLzRans
            )
            .unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            crate::write_u16_file_with_codec(
                bad_tmp.path(),
                &[1, 2],
                65_537,
                16,
                crate::CodecId::BigramLzRans
            )
            .unwrap_err(),
            TokpackError::CorruptHeader(_)
        ));
        assert!(matches!(
            crate::write_u16_file_with_codec(
                bad_tmp.path(),
                &[10],
                10,
                16,
                crate::CodecId::BigramLzRans
            )
            .unwrap_err(),
            TokpackError::InvalidModel(_)
        ));
        assert!(
            !bad_tmp.path().exists(),
            "failed v2 writes should not create file"
        );

        let tmp = TempFile::new("v2_bad_prob_bits");
        let tokens = text_like_u16_tokens(512);
        crate::write_u16_file_with_codec(
            tmp.path(),
            &tokens,
            4096,
            256,
            crate::CodecId::BigramLzRans,
        )
        .unwrap();
        let mut raw = fs::read(tmp.path()).unwrap();
        // prob_bits is byte 8 in Header
        raw[8] = crate::DEFAULT_PROB_BITS;
        fs::write(tmp.path(), &raw).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::CorruptHeader(_)
        ));

        // Non-empty v2 shard with empty BigramLzModel must fail with InvalidModel
        let empty_v2_header = Header {
            version: crate::FORMAT_VERSION,
            dtype: Dtype::U16,
            codec: crate::CodecId::BigramLzRans,
            prob_bits: crate::bigram_model::V2_EV_PROB_BITS,
            vocab_size: 16,
            block_tokens: 4,
            total_tokens: 4,
            num_blocks: 1,
            sha256: [0u8; 32],
        };
        let empty_ev = FreqModel::from_counts(
            &vec![0u64; crate::bigram_model::EVENT_VOCAB_SIZE as usize],
            crate::bigram_model::V2_EV_PROB_BITS,
        )
        .unwrap();
        let empty_dist = FreqModel::from_counts(
            &vec![0u64; crate::bigram_model::DIST_VOCAB_SIZE as usize],
            crate::bigram_model::V2_DIST_PROB_BITS,
        )
        .unwrap();
        let empty_bg = crate::BigramTable {
            entries: Vec::new(),
            row_start: vec![0u32; 16],
            row_len: vec![0u8; 16],
        };
        let empty_v2_model =
            crate::BigramLzModel::new(Dtype::U16, 16, Vec::new(), empty_bg, empty_ev, empty_dist)
                .unwrap();
        let mut buf = Vec::new();
        empty_v2_header.write_to(&mut buf).unwrap();
        empty_v2_model.write_to(&mut buf).unwrap();
        let footer_offset = buf.len() as u64;
        BlockIndex {
            offsets: vec![0, 0],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        }
        .write_to(&mut buf)
        .unwrap();
        buf.extend_from_slice(&footer_offset.to_le_bytes());
        fs::write(tmp.path(), &buf).unwrap();
        assert!(matches!(
            TpkReader::open(tmp.path()).err().unwrap(),
            TokpackError::InvalidModel(_)
        ));
    }

    fn exercise_reader_safely(reader: &TpkReader) {
        let header = reader.header();
        if let Some(doc_count) = reader.doc_count() {
            if doc_count > 0 {
                let _ = reader.doc_range(0);
                let _ = reader.doc_range(doc_count - 1);
                let _ = reader.doc_range(doc_count);
            }
        } else {
            let _ = reader.doc_range(0);
        }
        if header.block_tokens <= 65_536 && header.num_blocks <= 64 {
            match header.dtype {
                Dtype::U16 => {
                    let mut blk = Vec::new();
                    if header.num_blocks > 0 {
                        for idx in [0, header.num_blocks / 2, header.num_blocks - 1] {
                            let _ = reader.read_block_u16(idx, &mut blk);
                        }
                    }
                    let mut range = Vec::new();
                    let _ = reader.read_range_u16(0, 16, &mut range);
                    let tail_start = header.total_tokens.saturating_sub(16);
                    let _ = reader.read_range_u16(tail_start, 16, &mut range);
                    if let Some(doc_count) = reader.doc_count() {
                        if doc_count > 0 {
                            let mut doc = Vec::new();
                            let _ = reader.read_doc_u16(0, &mut doc);
                            let _ = reader.read_doc_u16(doc_count - 1, &mut doc);
                        }
                    }
                }
                Dtype::U32 => {
                    let mut blk = Vec::new();
                    if header.num_blocks > 0 {
                        for idx in [0, header.num_blocks / 2, header.num_blocks - 1] {
                            let _ = reader.read_block_u32(idx, &mut blk);
                        }
                    }
                    let mut range = Vec::new();
                    let _ = reader.read_range_u32(0, 16, &mut range);
                    let tail_start = header.total_tokens.saturating_sub(16);
                    let _ = reader.read_range_u32(tail_start, 16, &mut range);
                    if let Some(doc_count) = reader.doc_count() {
                        if doc_count > 0 {
                            let mut doc = Vec::new();
                            let _ = reader.read_doc_u32(0, &mut doc);
                            let _ = reader.read_doc_u32(doc_count - 1, &mut doc);
                        }
                    }
                }
            }
            let _ = reader.verify_sha256();
        } else {
            let mut range16 = Vec::new();
            let mut range32 = Vec::new();
            let _ = reader.read_range_u16(0, 16, &mut range16);
            let _ = reader.read_range_u32(0, 16, &mut range32);
        }
    }

    #[test]
    fn test_adversarial_untrusted_inputs_no_panic_or_oom() {
        // 1. All truncated lengths 0..=128
        for len in 0..=128usize {
            assert!(TpkReader::open_bytes(vec![0u8; len]).is_err());
            assert!(TpkReader::open_bytes(vec![0xFFu8; len]).is_err());
        }

        // 2. All-zeros and all-0xFF across larger sizes
        for len in [256usize, 512, 4096] {
            assert!(TpkReader::open_bytes(vec![0u8; len]).is_err());
            assert!(TpkReader::open_bytes(vec![0xFFu8; len]).is_err());
        }

        // 3. Crafted extreme header fields (without calling Header::write_to which validates)
        let build_raw_header = |dtype: u8,
                                codec: u8,
                                prob_bits: u8,
                                vocab_size: u32,
                                block_tokens: u32,
                                total_tokens: u64,
                                num_blocks: u64,
                                footer_offset: u64| {
            let mut buf = vec![0u8; 128];
            buf[0..4].copy_from_slice(crate::MAGIC);
            buf[4..6].copy_from_slice(&crate::FORMAT_VERSION.to_le_bytes());
            buf[6] = dtype;
            buf[7] = codec;
            buf[8] = prob_bits;
            buf[9..13].copy_from_slice(&vocab_size.to_le_bytes());
            buf[13..17].copy_from_slice(&block_tokens.to_le_bytes());
            buf[17..25].copy_from_slice(&total_tokens.to_le_bytes());
            buf[25..33].copy_from_slice(&num_blocks.to_le_bytes());
            let len = buf.len();
            buf[len - 8..len].copy_from_slice(&footer_offset.to_le_bytes());
            buf
        };

        let extreme_cases = [
            build_raw_header(1, 1, 12, u32::MAX, 4096, 100, 1, 77),
            build_raw_header(1, 1, 12, 16, u32::MAX, 100, 1, 77),
            build_raw_header(1, 1, 12, 16, 4096, u64::MAX, 1, 77),
            build_raw_header(1, 1, 12, 16, 4096, 100, u64::MAX, 77),
            build_raw_header(1, 1, 12, 16, 4096, 100, 1, u64::MAX),
            build_raw_header(1, 0, 12, 16, 4096, 100, 1, 77),
            build_raw_header(1, 3, 12, 16, 4096, 100, 1, 77),
            build_raw_header(1, 255, 12, 16, 4096, 100, 1, 77),
            build_raw_header(0, 1, 12, 16, 4096, 100, 1, 77),
            build_raw_header(3, 1, 12, 16, 4096, 100, 1, 77),
            build_raw_header(255, 1, 12, 16, 4096, 100, 1, 77),
            build_raw_header(1, 1, 0, 16, 4096, 100, 1, 77),
            build_raw_header(1, 1, 7, 16, 4096, 100, 1, 77),
            build_raw_header(1, 1, 15, 16, 4096, 100, 1, 77),
            build_raw_header(1, 1, 255, 16, 4096, 100, 1, 77),
        ];
        for raw in extreme_cases {
            assert!(TpkReader::open_bytes(raw).is_err());
        }

        // 4. Forged valid-looking header + model with 0-byte block offsets in BlockIndex
        let forged_header = Header {
            version: crate::FORMAT_VERSION,
            dtype: Dtype::U16,
            codec: crate::CodecId::RansOrder0,
            prob_bits: 8,
            vocab_size: 2,
            block_tokens: crate::MAX_BLOCK_TOKENS,
            total_tokens: u64::from(crate::MAX_BLOCK_TOKENS) * 16,
            num_blocks: 16,
            sha256: [0u8; 32],
        };
        let freq_model = FreqModel::from_tokens_u16(&[0u16; 8], 2, 8).unwrap();
        let mut forged = Vec::new();
        forged_header.write_to(&mut forged).unwrap();
        freq_model.write_to(&mut forged).unwrap();
        let footer_offset = forged.len() as u64;
        BlockIndex {
            offsets: vec![0u64; 17],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        }
        .write_to(&mut forged)
        .unwrap();
        forged.extend_from_slice(&footer_offset.to_le_bytes());
        assert!(matches!(
            TpkReader::open_bytes(forged),
            Err(TokpackError::CorruptIndex(_))
        ));
    }

    #[test]
    fn test_deterministic_mutation_fuzz_2000() {
        let tmp_u16_v1 = TempFile::new("fuzz_seed_u16_v1");
        let tmp_u32_v1 = TempFile::new("fuzz_seed_u32_v1");
        let tmp_u16_v2 = TempFile::new("fuzz_seed_u16_v2");
        let tmp_u32_v2 = TempFile::new("fuzz_seed_u32_v2");
        let tmp_u16_docs = TempFile::new("fuzz_seed_u16_docs");
        let tmp_u32_docs = TempFile::new("fuzz_seed_u32_docs");

        let tokens_u16 = text_like_u16_tokens(1_500);
        let tokens_u32: Vec<u32> = tokens_u16
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if i % 11 == 0 {
                    70_000 + u32::from(t)
                } else {
                    u32::from(t)
                }
            })
            .collect();

        crate::write_u16_file_with_codec(
            tmp_u16_v1.path(),
            &tokens_u16,
            4096,
            512,
            crate::CodecId::RansOrder0,
        )
        .unwrap();
        crate::write_u32_file_with_codec(
            tmp_u32_v1.path(),
            &tokens_u32,
            80_000,
            512,
            crate::CodecId::RansOrder0,
        )
        .unwrap();
        crate::write_u16_file_with_codec(
            tmp_u16_v2.path(),
            &tokens_u16,
            4096,
            512,
            crate::CodecId::BigramLzRans,
        )
        .unwrap();
        crate::write_u32_file_with_codec(
            tmp_u32_v2.path(),
            &tokens_u32,
            80_000,
            512,
            crate::CodecId::BigramLzRans,
        )
        .unwrap();
        let doc_lengths = [1u32, 7, 256, 3, 333, 900];
        debug_assert_eq!(
            doc_lengths.iter().map(|&v| v as usize).sum::<usize>(),
            tokens_u16.len()
        );
        crate::write_u16_file_with_codec_and_docs(
            tmp_u16_docs.path(),
            &tokens_u16,
            4096,
            512,
            crate::CodecId::BigramLzRans,
            &doc_lengths,
        )
        .unwrap();
        crate::write_u32_file_with_codec_and_docs(
            tmp_u32_docs.path(),
            &tokens_u32,
            80_000,
            512,
            crate::CodecId::BigramLzRans,
            &doc_lengths,
        )
        .unwrap();

        let seeds = [
            fs::read(tmp_u16_v1.path()).unwrap(),
            fs::read(tmp_u32_v1.path()).unwrap(),
            fs::read(tmp_u16_v2.path()).unwrap(),
            fs::read(tmp_u32_v2.path()).unwrap(),
            fs::read(tmp_u16_docs.path()).unwrap(),
            fs::read(tmp_u32_docs.path()).unwrap(),
        ];

        for (seed_idx, seed) in seeds.iter().enumerate() {
            let reader = TpkReader::open_bytes(seed.clone()).unwrap();
            reader.verify_sha256().unwrap();
            if seed_idx >= 4 {
                assert_eq!(reader.doc_count(), Some(doc_lengths.len()));
            }
        }

        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        for iter in 0..2_000usize {
            let base = &seeds[iter % seeds.len()];
            let mut mutated = base.clone();
            let ops = 1 + (next_u64() as usize % 4);
            for _ in 0..ops {
                let kind = next_u64() % 5;
                if mutated.is_empty() {
                    break;
                }
                match kind {
                    // Bit flip
                    0 => {
                        let idx = next_u64() as usize % mutated.len();
                        let bit = (next_u64() % 8) as u8;
                        mutated[idx] ^= 1 << bit;
                    }
                    // Byte overwrite
                    1 => {
                        let idx = next_u64() as usize % mutated.len();
                        mutated[idx] = (next_u64() & 0xFF) as u8;
                    }
                    // Truncation
                    2 => {
                        let new_len = next_u64() as usize % (mutated.len() + 1);
                        mutated.truncate(new_len);
                    }
                    // Splice / insertion
                    3 => {
                        let pos = next_u64() as usize % (mutated.len() + 1);
                        let extra_len = 1 + (next_u64() as usize % 16);
                        let mut extra = Vec::with_capacity(extra_len);
                        for _ in 0..extra_len {
                            extra.push((next_u64() & 0xFF) as u8);
                        }
                        mutated.splice(pos..pos, extra);
                    }
                    // Footer / index targeted corruption
                    _ => {
                        let tail_span = mutated.len().min(40);
                        let idx = mutated.len() - 1 - (next_u64() as usize % tail_span);
                        mutated[idx] ^= ((next_u64() & 0xFF) as u8) | 1;
                    }
                }
            }

            if let Ok(reader) = TpkReader::open_bytes(mutated) {
                exercise_reader_safely(&reader);
            }
        }
    }

    fn build_decoder_from_bytes(bytes: &[u8]) -> TpkBlockDecoder {
        let file_len = bytes.len() as u64;
        let tail8: &[u8; 8] = bytes[bytes.len() - 8..].try_into().unwrap();
        let footer_offset =
            TpkBlockDecoder::parse_footer_offset(tail8, file_len).expect("valid footer offset");
        let fo = footer_offset as usize;
        TpkBlockDecoder::from_metadata_slices(
            &bytes[..fo],
            &bytes[fo..bytes.len() - 8],
            footer_offset,
            file_len,
        )
        .expect("from_metadata_slices should succeed")
    }

    #[test]
    fn test_block_decoder_matches_reader_v1_and_v2_u16_u32_and_empty() {
        let u16_tokens = text_like_u16_tokens(10_000);
        let u32_tokens: Vec<u32> = u16_tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if i % 9 == 0 {
                    70_000 + u32::from(t)
                } else {
                    u32::from(t)
                }
            })
            .collect();

        // v1 & v2 u16 with partial final block (10_000 tokens, block_tokens=4096 => 3 blocks)
        for codec in [CodecId::RansOrder0, CodecId::BigramLzRans] {
            let tmp = TempFile::new("decoder_u16");
            crate::write_u16_file_with_codec(tmp.path(), &u16_tokens, 4096, 4096, codec).unwrap();
            let bytes = fs::read(tmp.path()).unwrap();
            let reader = TpkReader::open_bytes(bytes.clone()).unwrap();
            let decoder = build_decoder_from_bytes(&bytes);

            assert_eq!(decoder.header(), reader.header());
            assert_eq!(decoder.file_len(), bytes.len() as u64);

            // Also verify prefix-only slice (exact payload_start bytes) and oversized full-file slice.
            let fo = TpkBlockDecoder::parse_footer_offset(
                bytes[bytes.len() - 8..].try_into().unwrap(),
                bytes.len() as u64,
            )
            .unwrap();
            let footer_slice = &bytes[fo as usize..bytes.len() - 8];
            let exact_prefix = TpkBlockDecoder::from_metadata_slices(
                &bytes[..decoder.payload_start() as usize],
                footer_slice,
                fo,
                bytes.len() as u64,
            )
            .unwrap();
            assert_eq!(exact_prefix.payload_start(), decoder.payload_start());

            let full_prefix =
                TpkBlockDecoder::from_metadata_slices(&bytes, footer_slice, fo, bytes.len() as u64)
                    .unwrap();
            assert_eq!(full_prefix.payload_start(), decoder.payload_start());

            for block_idx in 0..decoder.header().num_blocks {
                let (start, end) = decoder.block_byte_range(block_idx).unwrap();
                let mut reader_blk = Vec::new();
                reader.read_block_u16(block_idx, &mut reader_blk).unwrap();

                let mut dec_blk = Vec::new();
                decoder
                    .decode_block_payload_u16(
                        block_idx,
                        &bytes[start as usize..end as usize],
                        &mut dec_blk,
                    )
                    .unwrap();
                assert_eq!(dec_blk, reader_blk);

                let mut exact_blk = Vec::new();
                exact_prefix
                    .decode_block_payload_u16(
                        block_idx,
                        &bytes[start as usize..end as usize],
                        &mut exact_blk,
                    )
                    .unwrap();
                assert_eq!(exact_blk, reader_blk);
            }

            // Type mismatch and wrong payload length checks
            let (s0, e0) = decoder.block_byte_range(0).unwrap();
            let mut wrong_u32 = Vec::new();
            assert!(matches!(
                decoder.decode_block_payload_u32(
                    0,
                    &bytes[s0 as usize..e0 as usize],
                    &mut wrong_u32
                ),
                Err(TokpackError::CorruptHeader(_))
            ));
            let mut out_u16 = Vec::new();
            assert!(matches!(
                decoder.decode_block_payload_u16(
                    0,
                    &bytes[s0 as usize..e0 as usize - 1],
                    &mut out_u16
                ),
                Err(TokpackError::CorruptBlock(0))
            ));
            assert!(matches!(
                decoder.block_byte_range(decoder.header().num_blocks),
                Err(TokpackError::OutOfBounds { .. })
            ));
        }

        // v1 & v2 u32 with partial final block
        for codec in [CodecId::RansOrder0, CodecId::BigramLzRans] {
            let tmp = TempFile::new("decoder_u32");
            crate::write_u32_file_with_codec(tmp.path(), &u32_tokens, 80_000, 4096, codec).unwrap();
            let bytes = fs::read(tmp.path()).unwrap();
            let reader = TpkReader::open_bytes(bytes.clone()).unwrap();
            let decoder = build_decoder_from_bytes(&bytes);

            assert_eq!(decoder.header(), reader.header());
            for block_idx in 0..decoder.header().num_blocks {
                let (start, end) = decoder.block_byte_range(block_idx).unwrap();
                let mut reader_blk = Vec::new();
                reader.read_block_u32(block_idx, &mut reader_blk).unwrap();

                let mut dec_blk = Vec::new();
                decoder
                    .decode_block_payload_u32(
                        block_idx,
                        &bytes[start as usize..end as usize],
                        &mut dec_blk,
                    )
                    .unwrap();
                assert_eq!(dec_blk, reader_blk);
            }

            let (s0, e0) = decoder.block_byte_range(0).unwrap();
            let mut wrong_u16 = Vec::new();
            assert!(matches!(
                decoder.decode_block_payload_u16(
                    0,
                    &bytes[s0 as usize..e0 as usize],
                    &mut wrong_u16
                ),
                Err(TokpackError::CorruptHeader(_))
            ));
        }

        // Empty shards (v1 and v2, u16 and u32)
        for codec in [CodecId::RansOrder0, CodecId::BigramLzRans] {
            let tmp16 = TempFile::new("decoder_empty_u16");
            crate::write_u16_file_with_codec(tmp16.path(), &[], 0, 4096, codec).unwrap();
            let bytes16 = fs::read(tmp16.path()).unwrap();
            let dec16 = build_decoder_from_bytes(&bytes16);
            assert_eq!(dec16.header().num_blocks, 0);
            assert_eq!(dec16.header().total_tokens, 0);
            assert!(matches!(
                dec16.block_byte_range(0),
                Err(TokpackError::OutOfBounds {
                    requested: 0,
                    total: 0
                })
            ));
            let mut out16 = Vec::new();
            assert!(matches!(
                dec16.decode_block_payload_u16(0, &[], &mut out16),
                Err(TokpackError::OutOfBounds {
                    requested: 0,
                    total: 0
                })
            ));

            let tmp32 = TempFile::new("decoder_empty_u32");
            crate::write_u32_file_with_codec(tmp32.path(), &[], 0, 4096, codec).unwrap();
            let bytes32 = fs::read(tmp32.path()).unwrap();
            let dec32 = build_decoder_from_bytes(&bytes32);
            assert_eq!(dec32.header().num_blocks, 0);
            let mut out32 = Vec::new();
            assert!(matches!(
                dec32.decode_block_payload_u32(0, &[], &mut out32),
                Err(TokpackError::OutOfBounds {
                    requested: 0,
                    total: 0
                })
            ));
        }
    }

    #[test]
    fn test_block_decoder_validation_errors() {
        let tmp = TempFile::new("decoder_validation");
        let tokens = zipfian_u16_tokens(500, 128);
        write_u16_file(tmp.path(), &tokens, 128, 256).unwrap();
        let bytes = fs::read(tmp.path()).unwrap();
        let file_len = bytes.len() as u64;
        let tail8: &[u8; 8] = bytes[bytes.len() - 8..].try_into().unwrap();
        let fo = TpkBlockDecoder::parse_footer_offset(tail8, file_len).unwrap();

        assert!(matches!(
            TpkBlockDecoder::parse_footer_offset(tail8, (HEADER_SIZE + 7) as u64),
            Err(TokpackError::CorruptHeader(_))
        ));
        assert!(matches!(
            TpkBlockDecoder::parse_footer_offset(
                &((HEADER_SIZE - 1) as u64).to_le_bytes(),
                file_len
            ),
            Err(TokpackError::CorruptIndex(_))
        ));
        assert!(matches!(
            TpkBlockDecoder::parse_footer_offset(&(file_len - 7).to_le_bytes(), file_len),
            Err(TokpackError::CorruptIndex(_))
        ));

        assert!(matches!(
            TpkBlockDecoder::from_metadata_slices(
                &bytes[..HEADER_SIZE - 1],
                &bytes[fo as usize..bytes.len() - 8],
                fo,
                file_len
            ),
            Err(TokpackError::CorruptHeader(_))
        ));

        // Truncated model prefix returns Io(UnexpectedEof)
        assert!(matches!(
            TpkBlockDecoder::from_metadata_slices(
                &bytes[..HEADER_SIZE],
                &bytes[fo as usize..bytes.len() - 8],
                fo,
                file_len
            ),
            Err(TokpackError::Io(_))
        ));
    }

    #[test]
    fn test_metadata_crc32_rejects_header_and_model_bitflips() {
        let tokens = text_like_u16_tokens(4_096);

        // 1-bit flip in header sha256 (byte 33), which otherwise passes Header::read_from.
        for codec in [CodecId::RansOrder0, CodecId::BigramLzRans] {
            let tmp = TempFile::new("meta_crc_header_flip");
            crate::write_u16_file_with_codec(tmp.path(), &tokens, 4096, 1024, codec).unwrap();
            let mut bytes = fs::read(tmp.path()).unwrap();
            bytes[33] ^= 0x01;
            let err = TpkReader::open_bytes(bytes).err().unwrap();
            assert!(
                matches!(err, TokpackError::CorruptHeader(_)),
                "codec={codec:?} expected CorruptHeader for header bitflip, got {err:?}"
            );
        }

        // 1-bit flip in RansOrder0 model section (FreqModel entry symbol/freq).
        let tmp_v1 = TempFile::new("meta_crc_v1_model_flip");
        write_u16_file(tmp_v1.path(), &tokens, 4096, 1024).unwrap();
        let mut bytes_v1 = fs::read(tmp_v1.path()).unwrap();
        bytes_v1[HEADER_SIZE + 4] ^= 0x01;
        let err_v1 = TpkReader::open_bytes(bytes_v1).err().unwrap();
        assert!(
            matches!(
                err_v1,
                TokpackError::CorruptHeader(_) | TokpackError::InvalidModel(_)
            ),
            "expected CorruptHeader or InvalidModel for v1 model bitflip, got {err_v1:?}"
        );

        // 1-bit flip in BigramLzRans model section (first rank_to_tok entry).
        let tmp_v2 = TempFile::new("meta_crc_v2_model_flip");
        crate::write_u16_file_with_codec(tmp_v2.path(), &tokens, 4096, 1024, CodecId::BigramLzRans)
            .unwrap();
        let mut bytes_v2 = fs::read(tmp_v2.path()).unwrap();
        bytes_v2[HEADER_SIZE + 4] ^= 0x01;
        let err_v2 = TpkReader::open_bytes(bytes_v2).err().unwrap();
        assert!(
            matches!(
                err_v2,
                TokpackError::CorruptHeader(_) | TokpackError::InvalidModel(_)
            ),
            "expected CorruptHeader or InvalidModel for v2 model bitflip, got {err_v2:?}"
        );
    }
    fn append_footer_tlv(mut tpk_bytes: Vec<u8>, tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let split = tpk_bytes.len() - 8;
        let footer_offset = tpk_bytes[split..].to_vec();
        tpk_bytes.truncate(split);
        crate::format::write_tlv_record(&mut tpk_bytes, tag, payload).unwrap();
        tpk_bytes.extend_from_slice(&footer_offset);
        tpk_bytes
    }

    #[test]
    fn test_doc1_roundtrip_ranges_and_reads() {
        let tokens: Vec<u16> = (0..20).map(|i| (i * 7 % 19) as u16).collect();
        let docs = [3u32, 1, 9, 7];
        let tmp = TempFile::new("doc1_roundtrip_u16");
        crate::write_u16_file_with_docs(tmp.path(), &tokens, 32, 8, &docs).unwrap();
        let reader = TpkReader::open(tmp.path()).unwrap();
        let header = reader.header();
        assert_eq!(header.total_tokens, 20);
        assert_eq!(reader.doc_count(), Some(4));
        reader.verify_sha256().unwrap();
        let mut expected_start = 0u64;
        for (idx, &len) in docs.iter().enumerate() {
            let range = reader.doc_range(idx).unwrap();
            assert_eq!(range, (expected_start, expected_start + u64::from(len)));
            let mut out = Vec::new();
            reader.read_doc_u16(idx, &mut out).unwrap();
            assert_eq!(out, tokens[range.0 as usize..range.1 as usize]);
            expected_start += u64::from(len);
        }
        assert!(matches!(
            reader.doc_range(4),
            Err(TokpackError::OutOfBounds {
                requested: 4,
                total: 4
            })
        ));
        let bytes = fs::read(tmp.path()).unwrap();
        let decoder = build_decoder_from_bytes(&bytes);
        assert_eq!(decoder.doc_count(), Some(4));
        assert_eq!(decoder.doc_range(2).unwrap(), (4, 13));
        assert!(matches!(
            decoder.doc_range(9),
            Err(TokpackError::OutOfBounds { .. })
        ));

        let tokens32: Vec<u32> = tokens.iter().map(|&t| 70_000 + u32::from(t)).collect();
        let tmp32 = TempFile::new("doc1_roundtrip_u32");
        crate::write_u32_file_with_docs(tmp32.path(), &tokens32, 100_000, 8, &docs).unwrap();
        let reader32 = TpkReader::open(tmp32.path()).unwrap();
        assert_eq!(reader32.doc_count(), Some(4));
        for (idx, &len) in docs.iter().enumerate() {
            let (start, end) = reader32.doc_range(idx).unwrap();
            assert_eq!(end - start, u64::from(len));
            let mut out = Vec::new();
            reader32.read_doc_u32(idx, &mut out).unwrap();
            assert_eq!(out, tokens32[start as usize..end as usize]);
        }
        let bytes32 = fs::read(tmp32.path()).unwrap();
        let decoder32 = build_decoder_from_bytes(&bytes32);
        assert_eq!(decoder32.doc_count(), Some(4));
    }

    #[test]
    fn test_doc1_bitflips_in_tag_payload_and_crc_rejected() {
        let tokens: Vec<u16> = (0..12).map(|i| i as u16).collect();
        let docs = [4u32, 8];
        let tmp = TempFile::new("doc1_bitflip");
        crate::write_u16_file_with_docs(tmp.path(), &tokens, 16, 4, &docs).unwrap();
        let base = fs::read(tmp.path()).unwrap();
        let footer_offset = u64::from_le_bytes(base[base.len() - 8..].try_into().unwrap()) as usize;
        let num_blocks = 3usize;
        let base_len = (num_blocks + 1) * 8 + num_blocks * 4 + 4;
        let doc1_start = footer_offset + base_len;

        // tag bitflip (first byte of DOC1 tag)
        let mut bad_tag = base.clone();
        bad_tag[doc1_start] ^= 0x01;
        assert!(matches!(
            TpkReader::open_bytes(bad_tag).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // payload bitflip (first byte after tag + payload_len)
        let mut bad_payload = base.clone();
        bad_payload[doc1_start + 8] ^= 0x01;
        assert!(matches!(
            TpkReader::open_bytes(bad_payload).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // ext_crc32 bitflip (last record byte is final CRC byte)
        let mut bad_crc = base;
        let last = bad_crc.len() - 8 - 1;
        bad_crc[last] ^= 0x01;
        assert!(matches!(
            TpkReader::open_bytes(bad_crc).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));
    }

    #[test]
    fn test_doc1_validation_unknown_skip_duplicates_and_trailing_garbage() {
        let tokens: Vec<u16> = (0..10).map(|i| i as u16).collect();
        let tmp = TempFile::new("doc1_validation");
        write_u16_file(tmp.path(), &tokens, 16, 4).unwrap();
        let plain = fs::read(tmp.path()).unwrap();

        // Unknown TLV with valid CRC is skipped; no DOC1 results in doc_count None.
        let unknown = append_footer_tlv(plain.clone(), b"ZZ9!", b"opaque");
        let reader = TpkReader::open_bytes(unknown).unwrap();
        assert_eq!(reader.doc_count(), None);
        assert!(matches!(
            reader.doc_range(0),
            Err(TokpackError::CorruptFooter(_))
        ));
        assert_eq!(reader.read_all_u16().unwrap(), tokens);

        // sum(doc_lengths) != total_tokens rejected (valid TLV CRC, invalid DOC1 sum).
        let mut bad_sum_payload = Vec::new();
        bad_sum_payload.extend_from_slice(&1u64.to_le_bytes());
        bad_sum_payload.push(9); // total is 10
        let bad_sum = append_footer_tlv(plain.clone(), &crate::format::DOC1_TAG, &bad_sum_payload);
        assert!(matches!(
            TpkReader::open_bytes(bad_sum).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // num_docs > total_tokens rejected before allocation.
        let mut huge_docs_payload = Vec::new();
        huge_docs_payload.extend_from_slice(&u64::MAX.to_le_bytes());
        let huge_docs =
            append_footer_tlv(plain.clone(), &crate::format::DOC1_TAG, &huge_docs_payload);
        assert!(matches!(
            TpkReader::open_bytes(huge_docs).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // Duplicate DOC1 records rejected.
        let mut good_payload = Vec::new();
        good_payload.extend_from_slice(&2u64.to_le_bytes());
        good_payload.extend_from_slice(&[4, 6]);
        let duplicate = append_footer_tlv(
            append_footer_tlv(plain.clone(), &crate::format::DOC1_TAG, &good_payload),
            &crate::format::DOC1_TAG,
            &good_payload,
        );
        assert!(matches!(
            TpkReader::open_bytes(duplicate).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // Truncated TLV / trailing garbage rejected.
        let mut truncated = plain.clone();
        let split = truncated.len() - 8;
        let footer_offset = truncated.split_off(split);
        truncated.extend_from_slice(b"DOC1\x01\x00");
        truncated.extend_from_slice(&footer_offset);
        assert!(matches!(
            TpkReader::open_bytes(truncated).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        let mut trailing = plain.clone();
        let split = trailing.len() - 8;
        let footer_offset = trailing.split_off(split);
        trailing.extend_from_slice(b"garbage");
        trailing.extend_from_slice(&footer_offset);
        assert!(matches!(
            TpkReader::open_bytes(trailing).err().unwrap(),
            TokpackError::CorruptFooter(_)
        ));

        // Writer rejects invalid document lengths before touching the destination.
        let dst = TempFile::new("doc1_write_validation");
        assert!(matches!(
            crate::write_u16_file_with_docs(dst.path(), &tokens, 16, 4, &[4, 5]).unwrap_err(),
            TokpackError::CorruptFooter(_)
        ));
        assert!(matches!(
            crate::write_u16_file_with_docs(dst.path(), &tokens, 16, 4, &[0, 10]).unwrap_err(),
            TokpackError::CorruptFooter(_)
        ));
        assert!(!dst.path().exists());
    }

    #[test]
    fn test_legacy_golden_vectors_remain_readable_without_doc1() {
        let vectors_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/vectors");
        for name in [
            "empty_u16.tpk",
            "v1_u16.tpk",
            "v1_u32.tpk",
            "v2_u16.tpk",
            "v2_u32.tpk",
        ] {
            let path = vectors_dir.join(name);
            let reader = TpkReader::open(&path)
                .unwrap_or_else(|err| panic!("legacy golden vector {name} should open: {err:?}"));
            assert_eq!(reader.doc_count(), None, "{name} should not have DOC1");
            assert!(matches!(
                reader.doc_range(0),
                Err(TokpackError::CorruptFooter(_))
            ));
            reader
                .verify_sha256()
                .unwrap_or_else(|err| panic!("legacy golden vector {name} verify: {err:?}"));
        }
    }
}
