use tokpack_core::{CodecId, Dtype, TokpackError, TpkBlockDecoder};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn checked_f64_to_u64(val: f64, name: &str) -> Result<u64, JsValue> {
    if !val.is_finite() || val < 0.0 || val.fract() != 0.0 || val > 9_007_199_254_740_991.0 {
        return Err(to_js_err(format!(
            "{name} must be a non-negative safe integer, got {val}"
        )));
    }
    Ok(val as u64)
}

/// Transport-agnostic WebAssembly decoder for `.tpk` token containers.
#[wasm_bindgen]
pub struct WasmTpkDecoder {
    inner: TpkBlockDecoder,
}

#[wasm_bindgen]
impl WasmTpkDecoder {
    /// Parses and validates the trailing 8-byte `footer_offset` against `file_size`.
    pub fn parse_footer_offset(tail8: &[u8], file_size: f64) -> Result<f64, JsValue> {
        let bytes: &[u8; 8] = tail8
            .try_into()
            .map_err(|_| to_js_err(format!("tail8 must be 8 bytes, got {}", tail8.len())))?;
        let file_len = checked_f64_to_u64(file_size, "file_size")?;
        let offset = TpkBlockDecoder::parse_footer_offset(bytes, file_len).map_err(to_js_err)?;
        Ok(offset as f64)
    }

    /// Initializes a decoder from the pre-fetched header+model prefix and footer index bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(
        header_and_model: &[u8],
        footer_index_bytes: &[u8],
        footer_offset: f64,
        file_size: f64,
    ) -> Result<WasmTpkDecoder, JsValue> {
        let footer_off = checked_f64_to_u64(footer_offset, "footer_offset")?;
        let file_len = checked_f64_to_u64(file_size, "file_size")?;
        let inner = TpkBlockDecoder::from_metadata_slices(
            header_and_model,
            footer_index_bytes,
            footer_off,
            file_len,
        )
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Returns the container format version (e.g. `1`).
    pub fn format_version(&self) -> u16 {
        self.inner.header().version
    }

    /// Returns the token dtype (`"u16"` or `"u32"`).
    pub fn dtype(&self) -> String {
        match self.inner.header().dtype {
            Dtype::U16 => "u16".to_string(),
            Dtype::U32 => "u32".to_string(),
        }
    }

    /// Returns the compression codec name (`"rans_order0"`, `"bigram_lz"`, or `"multimodal_rvq"`).
    pub fn codec(&self) -> String {
        match self.inner.header().codec {
            CodecId::RansOrder0 => "rans_order0".to_string(),
            CodecId::BigramLzRans => "bigram_lz".to_string(),
            CodecId::MultimodalRvqRans => "multimodal_rvq".to_string(),
        }
    }

    pub fn vocab_size(&self) -> u32 {
        self.inner.header().vocab_size
    }

    pub fn block_tokens(&self) -> u32 {
        self.inner.header().block_tokens
    }

    pub fn total_tokens(&self) -> f64 {
        self.inner.header().total_tokens as f64
    }

    pub fn num_blocks(&self) -> f64 {
        self.inner.header().num_blocks as f64
    }

    pub fn payload_start(&self) -> f64 {
        self.inner.payload_start() as f64
    }

    pub fn file_len(&self) -> f64 {
        self.inner.file_len() as f64
    }

    pub fn doc_count(&self) -> Option<f64> {
        self.inner.doc_count().map(|n| n as f64)
    }

    pub fn tensor_shape(&self) -> Option<Vec<f64>> {
        self.inner
            .tensor_shape()
            .map(|dims| dims.iter().map(|&d| d as f64).collect())
    }

    pub fn sha256_hex(&self) -> String {
        let bytes = self.inner.header().sha256;
        let mut out = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn has_metadata_crc32(&self) -> bool {
        self.inner.has_metadata_crc32()
    }

    /// Returns `[start_byte, end_byte]` for the compressed payload of `block_idx`.
    pub fn block_byte_range(&self, block_idx: u32) -> Result<Vec<f64>, JsValue> {
        let (start, end) = self
            .inner
            .block_byte_range(u64::from(block_idx))
            .map_err(to_js_err)?;
        Ok(vec![start as f64, end as f64])
    }

    /// Returns the compressed byte length of every block in the shard.
    pub fn block_sizes(&self) -> Result<Vec<u32>, JsValue> {
        let num_blocks = self.inner.header().num_blocks;
        let cap = usize::try_from(num_blocks)
            .map_err(|_| to_js_err(format!("num_blocks {num_blocks} exceeds usize")))?;
        let mut sizes = Vec::with_capacity(cap);
        for i in 0..num_blocks {
            let (start, end) = self.inner.block_byte_range(i).map_err(to_js_err)?;
            let len = u32::try_from(end - start).map_err(|_| {
                to_js_err(format!("block {i} size {} exceeds u32::MAX", end - start))
            })?;
            sizes.push(len);
        }
        Ok(sizes)
    }

    /// Decodes a pre-fetched compressed block payload into `u32` token IDs (works for both `u16` and `u32` shards).
    pub fn decode_block_u32(&self, block_idx: u32, payload: &[u8]) -> Result<Vec<u32>, JsValue> {
        let idx = u64::from(block_idx);
        match self.inner.header().dtype {
            Dtype::U16 => {
                let mut out_u16 = Vec::new();
                self.inner
                    .decode_block_payload_u16(idx, payload, &mut out_u16)
                    .map_err(to_js_err)?;
                Ok(out_u16.into_iter().map(u32::from).collect())
            }
            Dtype::U32 => {
                let mut out_u32 = Vec::new();
                self.inner
                    .decode_block_payload_u32(idx, payload, &mut out_u32)
                    .map_err(to_js_err)?;
                Ok(out_u32)
            }
        }
    }
}

/// Ensures error formatting is reachable when checking non-WASM builds.
#[allow(dead_code)]
fn _err_msg(e: TokpackError) -> String {
    e.to_string()
}
