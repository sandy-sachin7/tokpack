pub mod bigram_lz;
pub mod bigram_model;
pub mod format;
pub mod model;
pub mod multimodal;
pub mod rans;
pub mod reader;
#[cfg(feature = "remote")]
pub mod remote;
#[cfg(feature = "native")]
pub mod writer;

pub use bigram_lz::{
    analyze_block_u16, analyze_block_u32, decode_block_v2_u16, decode_block_v2_u16_fast,
    decode_block_v2_u32, encode_analyzed_block, AnalyzedBlock,
};
pub use bigram_model::{BigramLzModel, BigramTable, BitReader, BitWriter, FastV2U16Tables};
pub use format::{
    BlockIndex, CodecId, DocIndex, Dtype, Header, DOC1_TAG, FORMAT_VERSION, HEADER_SIZE, MAGIC,
    MAX_BLOCK_TOKENS, MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS,
};
pub use model::FreqModel;
pub use multimodal::{
    default_num_groups, validate_shape, vocab_bits, RvqGroupMode, RvqModel, MAX_RLE_RUN,
    MAX_RVQ_GROUPS, MIN_V3_GROUP_BYTES, NUM_RLE_SYMS, V3_PROB_BITS,
};
pub use rans::{decode_block_u16, decode_block_u32, encode_block_u16, encode_block_u32};
pub use reader::TpkBlockDecoder;
#[cfg(feature = "native")]
pub use reader::TpkReader;
#[cfg(feature = "remote")]
pub use remote::{RemoteConfig, RemoteStats, RemoteTpkShard};
#[cfg(feature = "native")]
pub use writer::{
    write_multimodal_u16_file, write_multimodal_u16_file_with_docs, write_multimodal_u32_file,
    write_multimodal_u32_file_with_docs, write_u16_file, write_u16_file_with_codec,
    write_u16_file_with_codec_and_docs, write_u16_file_with_docs, write_u32_file,
    write_u32_file_with_codec, write_u32_file_with_codec_and_docs, write_u32_file_with_docs,
    DEFAULT_PROB_BITS,
};

use thiserror::Error;

/// Errors returned by `tokpack-core` container parsing, encoding, and decoding.
#[derive(Debug, Error)]
pub enum TokpackError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid magic bytes (expected TPK1)")]
    InvalidMagic,

    #[error("unsupported format version: {0}")]
    UnsupportedVersion(u16),

    #[error("corrupt header: {0}")]
    CorruptHeader(String),

    #[error("corrupt block index: {0}")]
    CorruptIndex(String),

    #[error("corrupt footer extension: {0}")]
    CorruptFooter(String),

    #[error("corrupt compressed block {0}")]
    CorruptBlock(usize),

    #[error("requested range/index {requested} exceeds total {total}")]
    OutOfBounds { requested: u64, total: u64 },

    #[error("SHA-256 checksum mismatch")]
    ChecksumMismatch,

    #[error("invalid frequency model: {0}")]
    InvalidModel(String),
}
