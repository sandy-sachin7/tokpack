pub mod bigram_lz;
pub mod bigram_model;
pub mod format;
pub mod model;
pub mod rans;
pub mod reader;
pub mod writer;

pub use bigram_lz::{
    analyze_block_u16, analyze_block_u32, decode_block_v2_u16, decode_block_v2_u16_fast,
    decode_block_v2_u32, encode_analyzed_block, AnalyzedBlock,
};
pub use bigram_model::{BigramLzModel, BigramTable, BitReader, BitWriter, FastV2U16Tables};
pub use format::{
    BlockIndex, CodecId, Dtype, Header, FORMAT_VERSION, HEADER_SIZE, MAGIC, MAX_BLOCK_TOKENS,
    MAX_PROB_BITS, MAX_VOCAB_SIZE, MIN_PROB_BITS,
};
pub use model::FreqModel;
pub use rans::{decode_block_u16, decode_block_u32, encode_block_u16, encode_block_u32};
pub use reader::{TpkBlockDecoder, TpkReader};
pub use writer::{
    write_u16_file, write_u16_file_with_codec, write_u32_file, write_u32_file_with_codec,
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

    #[error("corrupt compressed block {0}")]
    CorruptBlock(usize),

    #[error("requested range/index {requested} exceeds total {total}")]
    OutOfBounds { requested: u64, total: u64 },

    #[error("SHA-256 checksum mismatch")]
    ChecksumMismatch,

    #[error("invalid frequency model: {0}")]
    InvalidModel(String),
}
