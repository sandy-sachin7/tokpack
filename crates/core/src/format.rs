use std::io::{Read, Write};

use crate::TokpackError;

/// Magic bytes identifying a `.tpk` v1 container.
pub const MAGIC: &[u8; 4] = b"TPK1";

/// Current `.tpk` container format version.
pub const FORMAT_VERSION: u16 = 1;

/// Fixed serialized byte size of [`Header`] in little-endian layout.
pub const HEADER_SIZE: usize = 65;

/// Minimum supported frequency quantization precision in bits.
pub const MIN_PROB_BITS: u8 = 8;

/// Maximum supported frequency quantization precision in bits (Ruling 1: keeps `cum2sym` in L2 cache and prevents `u16`/rANS overflow).
pub const MAX_PROB_BITS: u8 = 14;

/// Maximum allowed `vocab_size` to prevent untrusted headers from triggering OOM allocations (16M).
pub const MAX_VOCAB_SIZE: u32 = 1 << 24;

/// Maximum allowed `block_tokens` to prevent untrusted headers from triggering OOM allocations (16M).
pub const MAX_BLOCK_TOKENS: u32 = 1 << 24;

/// Token integer width stored in a `.tpk` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Dtype {
    U16 = 1,
    U32 = 2,
}

impl TryFrom<u8> for Dtype {
    type Error = TokpackError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::U16),
            2 => Ok(Self::U32),
            other => Err(TokpackError::CorruptHeader(format!(
                "unknown dtype id: {other}"
            ))),
        }
    }
}

/// Entropy codec identifier stored in a `.tpk` shard header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CodecId {
    RansOrder0 = 1,
    BigramLzRans = 2,
    MultimodalRvqRans = 3,
}

impl TryFrom<u8> for CodecId {
    type Error = TokpackError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::RansOrder0),
            2 => Ok(Self::BigramLzRans),
            3 => Ok(Self::MultimodalRvqRans),
            other => Err(TokpackError::CorruptHeader(format!(
                "unknown codec id: {other}"
            ))),
        }
    }
}

/// Fixed-size binary header at the start of every `.tpk` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub version: u16,
    pub dtype: Dtype,
    pub codec: CodecId,
    pub prob_bits: u8,
    pub vocab_size: u32,
    pub block_tokens: u32,
    pub total_tokens: u64,
    pub num_blocks: u64,
    pub sha256: [u8; 32],
}

impl Header {
    /// Validates all header invariants.
    pub fn validate(&self) -> Result<(), TokpackError> {
        if self.version != FORMAT_VERSION {
            return Err(TokpackError::UnsupportedVersion(self.version));
        }
        if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&self.prob_bits) {
            return Err(TokpackError::CorruptHeader(format!(
                "prob_bits {} out of supported range {MIN_PROB_BITS}..={MAX_PROB_BITS}",
                self.prob_bits
            )));
        }
        if self.block_tokens == 0 {
            return Err(TokpackError::CorruptHeader(
                "block_tokens must be > 0".to_string(),
            ));
        }
        if self.block_tokens > MAX_BLOCK_TOKENS {
            return Err(TokpackError::CorruptHeader(format!(
                "block_tokens {} exceeds maximum {MAX_BLOCK_TOKENS}",
                self.block_tokens
            )));
        }
        if matches!(self.dtype, Dtype::U16) && self.vocab_size > 65_536 {
            return Err(TokpackError::CorruptHeader(format!(
                "vocab_size {} exceeds U16 maximum 65536",
                self.vocab_size
            )));
        }
        if self.vocab_size > MAX_VOCAB_SIZE {
            return Err(TokpackError::CorruptHeader(format!(
                "vocab_size {} exceeds maximum {MAX_VOCAB_SIZE}",
                self.vocab_size
            )));
        }
        if self.total_tokens > 0 && self.vocab_size == 0 {
            return Err(TokpackError::CorruptHeader(
                "vocab_size must be > 0 when total_tokens > 0".to_string(),
            ));
        }
        let expected_blocks = self.total_tokens.div_ceil(u64::from(self.block_tokens));
        if self.num_blocks != expected_blocks {
            return Err(TokpackError::CorruptHeader(format!(
                "num_blocks {} does not match expected {expected_blocks} for total_tokens={} and block_tokens={}",
                self.num_blocks, self.total_tokens, self.block_tokens
            )));
        }
        Ok(())
    }

    /// Serializes this header in fixed-size little-endian format with magic `b"TPK1"`.
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), TokpackError> {
        self.validate()?;

        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6] = self.dtype as u8;
        buf[7] = self.codec as u8;
        buf[8] = self.prob_bits;
        buf[9..13].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[13..17].copy_from_slice(&self.block_tokens.to_le_bytes());
        buf[17..25].copy_from_slice(&self.total_tokens.to_le_bytes());
        buf[25..33].copy_from_slice(&self.num_blocks.to_le_bytes());
        buf[33..65].copy_from_slice(&self.sha256);

        w.write_all(&buf)?;
        Ok(())
    }

    /// Reads and validates a `.tpk` header from `r`.
    pub fn read_from(r: &mut impl Read) -> Result<Self, TokpackError> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(TokpackError::InvalidMagic);
        }

        let mut ver_bytes = [0u8; 2];
        r.read_exact(&mut ver_bytes)?;
        let version = u16::from_le_bytes(ver_bytes);
        if version != FORMAT_VERSION {
            return Err(TokpackError::UnsupportedVersion(version));
        }

        let mut rest = [0u8; HEADER_SIZE - 6];
        r.read_exact(&mut rest)?;

        let dtype = Dtype::try_from(rest[0])?;
        let codec = CodecId::try_from(rest[1])?;
        let prob_bits = rest[2];
        let vocab_size = u32::from_le_bytes(rest[3..7].try_into().unwrap());
        let block_tokens = u32::from_le_bytes(rest[7..11].try_into().unwrap());
        let total_tokens = u64::from_le_bytes(rest[11..19].try_into().unwrap());
        let num_blocks = u64::from_le_bytes(rest[19..27].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&rest[27..59]);

        let header = Self {
            version,
            dtype,
            codec,
            prob_bits,
            vocab_size,
            block_tokens,
            total_tokens,
            num_blocks,
            sha256,
        };
        header.validate()?;
        Ok(header)
    }
}

const CRC32_IEEE_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Updates a running IEEE 802.3 CRC-32 checksum (polynomial `0xEDB88320`, matching `zlib.crc32`).
pub fn crc32_ieee_update(crc: u32, data: &[u8]) -> u32 {
    let mut state = !crc;
    for &b in data {
        state = CRC32_IEEE_TABLE[((state ^ u32::from(b)) & 0xFF) as usize] ^ (state >> 8);
    }
    !state
}

/// Computes the standard IEEE 802.3 CRC-32 checksum (polynomial `0xEDB88320`, matching `zlib.crc32`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_ieee_update(0, data)
}

/// Computes the standard IEEE 802.3 CRC-32 checksum over the concatenation `a || b`.
pub fn crc32_ieee_two(a: &[u8], b: &[u8]) -> u32 {
    crc32_ieee_update(crc32_ieee_update(0, a), b)
}

/// TLV tag identifying the embedded document index extension.
pub const DOC1_TAG: [u8; 4] = *b"DOC1";

/// Minimum serialized TLV extension record size: tag (4) + payload_len (4) + ext_crc32 (4).
const MIN_TLV_RECORD_BYTES: usize = 12;

/// Embedded document boundary index (`DOC1` footer TLV payload).
///
/// Stores prefix sums in token coordinates: `doc_starts.len() == num_docs + 1`,
/// `doc_starts[0] == 0`, and `doc_starts[num_docs] == total_tokens`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocIndex {
    pub doc_starts: Vec<u64>,
}

impl DocIndex {
    /// Validates `doc_lengths` against `total_tokens` and builds prefix sums.
    pub fn from_lengths(doc_lengths: &[u32], total_tokens: u64) -> Result<Self, TokpackError> {
        if total_tokens == 0 && !doc_lengths.is_empty() {
            return Err(TokpackError::CorruptFooter(format!(
                "empty shard must have 0 documents, got {}",
                doc_lengths.len()
            )));
        }
        let num_docs = u64::try_from(doc_lengths.len())
            .map_err(|_| TokpackError::CorruptFooter("document count exceeds u64".to_string()))?;
        if num_docs > total_tokens {
            return Err(TokpackError::CorruptFooter(format!(
                "num_docs {num_docs} exceeds total_tokens {total_tokens}"
            )));
        }

        let mut doc_starts = Vec::new();
        doc_starts
            .try_reserve_exact(doc_lengths.len() + 1)
            .map_err(|_| {
                TokpackError::CorruptFooter("document index allocation failed".to_string())
            })?;
        doc_starts.push(0u64);
        let mut running = 0u64;
        for (idx, &len) in doc_lengths.iter().enumerate() {
            let len = u64::from(len);
            if len == 0 || len > total_tokens {
                return Err(TokpackError::CorruptFooter(format!(
                    "document {idx} length {len} outside 1..={total_tokens}"
                )));
            }
            running = running.checked_add(len).ok_or_else(|| {
                TokpackError::CorruptFooter(format!("document {idx} length sum overflows u64"))
            })?;
            if running > total_tokens {
                return Err(TokpackError::CorruptFooter(format!(
                    "document length sum exceeds total_tokens {total_tokens}"
                )));
            }
            doc_starts.push(running);
        }
        if running != total_tokens {
            return Err(TokpackError::CorruptFooter(format!(
                "document length sum {running} != total_tokens {total_tokens}"
            )));
        }
        Ok(Self { doc_starts })
    }

    /// Number of documents in this index.
    pub fn doc_count(&self) -> usize {
        self.doc_starts.len().saturating_sub(1)
    }

    /// Returns the `(start_token, end_token)` half-open range for document `doc_idx`.
    pub fn doc_range(&self, doc_idx: usize) -> Result<(u64, u64), TokpackError> {
        let count = self.doc_count();
        if doc_idx >= count {
            return Err(TokpackError::OutOfBounds {
                requested: doc_idx as u64,
                total: count as u64,
            });
        }
        Ok((self.doc_starts[doc_idx], self.doc_starts[doc_idx + 1]))
    }

    /// Computes the lowercase hex SHA-256 digest over the little-endian `doc_starts` `u64` array.
    #[cfg(feature = "native")]
    pub fn sha256_hex(&self) -> String {
        use sha2::{Digest, Sha256};
        use std::fmt::Write as _;

        let mut hasher = Sha256::new();
        for &offset in &self.doc_starts {
            hasher.update(offset.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut out = String::with_capacity(64);
        for byte in digest {
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Serializes the `DOC1` payload: `num_docs: u64 LE` followed by `num_docs` ULEB128 varints.
    pub fn encode_payload(&self) -> Result<Vec<u8>, TokpackError> {
        let count = self.doc_count();
        let num_docs = u64::try_from(count)
            .map_err(|_| TokpackError::CorruptFooter("document count exceeds u64".to_string()))?;
        let mut payload = Vec::new();
        payload.extend_from_slice(&num_docs.to_le_bytes());
        for idx in 0..count {
            let len = self.doc_starts[idx + 1] - self.doc_starts[idx];
            encode_uleb128(len, &mut payload);
        }
        Ok(payload)
    }

    /// Parses and strictly validates a `DOC1` payload against `total_tokens`.
    pub fn decode_payload(payload: &[u8], total_tokens: u64) -> Result<Self, TokpackError> {
        if payload.len() < 8 {
            return Err(TokpackError::CorruptFooter(
                "DOC1 payload shorter than 8-byte num_docs".to_string(),
            ));
        }
        let num_docs = u64::from_le_bytes(payload[0..8].try_into().unwrap());
        if total_tokens == 0 && num_docs != 0 {
            return Err(TokpackError::CorruptFooter(format!(
                "empty shard DOC1 must have num_docs=0, got {num_docs}"
            )));
        }
        if num_docs > total_tokens {
            return Err(TokpackError::CorruptFooter(format!(
                "DOC1 num_docs {num_docs} exceeds total_tokens {total_tokens}"
            )));
        }
        let num_docs_usize = usize::try_from(num_docs).map_err(|_| {
            TokpackError::CorruptFooter(format!("DOC1 num_docs {num_docs} exceeds usize"))
        })?;
        let varint_bytes = payload.len() - 8;
        if num_docs_usize > varint_bytes {
            return Err(TokpackError::CorruptFooter(format!(
                "DOC1 num_docs {num_docs} exceeds available {varint_bytes} payload bytes"
            )));
        }
        let mut doc_starts = Vec::new();
        doc_starts
            .try_reserve_exact(num_docs_usize.saturating_add(1))
            .map_err(|_| {
                TokpackError::CorruptFooter("document index allocation failed".to_string())
            })?;
        doc_starts.push(0u64);
        let mut running = 0u64;
        let mut pos = 8usize;
        for idx in 0..num_docs_usize {
            let len = decode_uleb128(payload, &mut pos).map_err(|msg| {
                TokpackError::CorruptFooter(format!("DOC1 document {idx} varint: {msg}"))
            })?;
            if len == 0 || len > total_tokens {
                return Err(TokpackError::CorruptFooter(format!(
                    "DOC1 document {idx} length {len} outside 1..={total_tokens}"
                )));
            }
            running = running.checked_add(len).ok_or_else(|| {
                TokpackError::CorruptFooter(format!("DOC1 document {idx} length sum overflows u64"))
            })?;
            if running > total_tokens {
                return Err(TokpackError::CorruptFooter(format!(
                    "DOC1 document length sum exceeds total_tokens {total_tokens}"
                )));
            }
            doc_starts.push(running);
        }
        if pos != payload.len() {
            return Err(TokpackError::CorruptFooter(format!(
                "DOC1 has {} trailing payload bytes",
                payload.len() - pos
            )));
        }
        if running != total_tokens {
            return Err(TokpackError::CorruptFooter(format!(
                "DOC1 document length sum {running} != total_tokens {total_tokens}"
            )));
        }
        Ok(Self { doc_starts })
    }
}

fn encode_uleb128(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn decode_uleb128(buf: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *buf.get(*pos).ok_or("truncated varint")?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && (byte & 0x7E) != 0) {
            return Err("varint overflows u64");
        }
        result |= u64::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err("varint overflows u64");
        }
    }
}

/// Appends one TLV extension record to a footer byte buffer.
pub fn write_tlv_record(
    buf: &mut Vec<u8>,
    tag: &[u8; 4],
    payload: &[u8],
) -> Result<(), TokpackError> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        TokpackError::CorruptFooter("TLV payload exceeds u32::MAX bytes".to_string())
    })?;
    let len_bytes = payload_len.to_le_bytes();
    let mut crc = crc32_ieee_update(0, tag);
    crc = crc32_ieee_update(crc, &len_bytes);
    crc = crc32_ieee_update(crc, payload);
    buf.extend_from_slice(tag);
    buf.extend_from_slice(&len_bytes);
    buf.extend_from_slice(payload);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Writes a `DOC1` TLV extension record for `doc_index`.
pub fn write_doc1_tlv(w: &mut impl Write, doc_index: &DocIndex) -> Result<(), TokpackError> {
    let payload = doc_index.encode_payload()?;
    let mut record = Vec::new();
    write_tlv_record(&mut record, &DOC1_TAG, &payload)?;
    w.write_all(&record)?;
    Ok(())
}

fn parse_footer_tlvs(
    buf: &[u8],
    ext_start: usize,
    total_tokens: u64,
) -> Result<Option<DocIndex>, TokpackError> {
    let mut pos = ext_start;
    let mut doc_index: Option<DocIndex> = None;
    while pos < buf.len() {
        let remaining = buf.len() - pos;
        if remaining < MIN_TLV_RECORD_BYTES {
            return Err(TokpackError::CorruptFooter(format!(
                "truncated TLV record header at footer byte {pos} ({remaining} bytes remain)"
            )));
        }
        let tag_start = pos;
        let tag: [u8; 4] = buf[pos..pos + 4].try_into().unwrap();
        let len_bytes: [u8; 4] = buf[pos + 4..pos + 8].try_into().unwrap();
        let payload_len = u32::from_le_bytes(len_bytes) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(payload_len).ok_or_else(|| {
            TokpackError::CorruptFooter("TLV payload length overflows usize".to_string())
        })?;
        let record_end = payload_end.checked_add(4).ok_or_else(|| {
            TokpackError::CorruptFooter("TLV record length overflows usize".to_string())
        })?;
        if record_end > buf.len() {
            return Err(TokpackError::CorruptFooter(format!(
                "truncated TLV record {:?}: need {record_end} footer bytes, have {}",
                String::from_utf8_lossy(&tag),
                buf.len()
            )));
        }
        let stored_crc = u32::from_le_bytes(buf[payload_end..record_end].try_into().unwrap());
        let actual_crc = crc32_ieee(&buf[tag_start..payload_end]);
        if actual_crc != stored_crc {
            return Err(TokpackError::CorruptFooter(format!(
                "TLV record {:?} CRC32 mismatch: expected {stored_crc:#010x}, got {actual_crc:#010x}",
                String::from_utf8_lossy(&tag)
            )));
        }
        if tag == DOC1_TAG {
            if doc_index.is_some() {
                return Err(TokpackError::CorruptFooter(
                    "duplicate DOC1 TLV record".to_string(),
                ));
            }
            doc_index = Some(DocIndex::decode_payload(
                &buf[payload_start..payload_end],
                total_tokens,
            )?);
        }
        pos = record_end;
    }
    debug_assert_eq!(pos, buf.len());
    Ok(doc_index)
}

/// Monotonic block payload byte offsets (length `num_blocks + 1`) with optional per-block and metadata CRC32 checksums.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockIndex {
    pub offsets: Vec<u64>,
    pub block_crc32: Option<Vec<u32>>,
    pub metadata_crc32: Option<u32>,
    pub doc_index: Option<DocIndex>,
}

impl BlockIndex {
    /// Returns the expected IEEE CRC-32 checksum for `block_idx`, if present in the footer.
    pub fn block_crc32(&self, block_idx: usize) -> Option<u32> {
        self.block_crc32
            .as_ref()
            .and_then(|v| v.get(block_idx).copied())
    }

    /// Returns the expected IEEE CRC-32 checksum covering `header[0..65] || model_bytes`, if present in the footer.
    pub fn metadata_crc32(&self) -> Option<u32> {
        self.metadata_crc32
    }

    /// Writes `offsets` as little-endian `u64` values, followed by optional little-endian `u32` block CRC32s,
    /// optional little-endian `u32` metadata CRC32, and optional trailing TLV extension records (e.g. `DOC1`).
    pub fn write_to(&self, w: &mut impl Write) -> Result<(), TokpackError> {
        for offset in &self.offsets {
            w.write_all(&offset.to_le_bytes())?;
        }
        if let Some(crcs) = &self.block_crc32 {
            for crc in crcs {
                w.write_all(&crc.to_le_bytes())?;
            }
        }
        if let Some(meta_crc) = self.metadata_crc32 {
            w.write_all(&meta_crc.to_le_bytes())?;
        }
        if let Some(doc_index) = &self.doc_index {
            write_doc1_tlv(w, doc_index)?;
        }
        Ok(())
    }

    /// Parses and validates a `BlockIndex` from a raw footer slice.
    ///
    /// Accepts three legacy exact footer lengths, or the baseline length (with metadata CRC32)
    /// followed by TLV extension records:
    /// - `(num_blocks + 1) * 8`: legacy `TPK1` (no CRCs)
    /// - `(num_blocks + 1) * 8 + num_blocks * 4` (when `num_blocks > 0`): per-block CRC32s
    /// - `(num_blocks + 1) * 8 + num_blocks * 4 + 4`: per-block CRC32s plus `metadata_crc32`
    /// - baseline length + trailing TLV records (`DOC1`, unknown tags skipped)
    pub fn read_from_slice(
        buf: &[u8],
        num_blocks: u64,
        payload_len: u64,
        total_tokens: u64,
    ) -> Result<Self, TokpackError> {
        let expected_count = num_blocks
            .checked_add(1)
            .ok_or_else(|| TokpackError::CorruptIndex("num_blocks overflow".to_string()))?;
        let expected_count_usize = usize::try_from(expected_count)
            .map_err(|_| TokpackError::CorruptIndex("num_blocks exceeds usize".to_string()))?;
        let num_blocks_usize = usize::try_from(num_blocks)
            .map_err(|_| TokpackError::CorruptIndex("num_blocks exceeds usize".to_string()))?;
        let expected_offset_bytes = expected_count_usize
            .checked_mul(8)
            .ok_or_else(|| TokpackError::CorruptIndex("index byte size overflow".to_string()))?;
        let crc_bytes = num_blocks_usize.checked_mul(4).ok_or_else(|| {
            TokpackError::CorruptIndex("crc table byte size overflow".to_string())
        })?;
        let expected_with_crc_bytes = expected_offset_bytes
            .checked_add(crc_bytes)
            .ok_or_else(|| TokpackError::CorruptIndex("index byte size overflow".to_string()))?;
        let expected_with_meta_crc_bytes = expected_with_crc_bytes
            .checked_add(4)
            .ok_or_else(|| TokpackError::CorruptIndex("index byte size overflow".to_string()))?;

        let (has_block_crc, has_meta_crc, has_tlvs) = if buf.len() == expected_offset_bytes {
            (false, false, false)
        } else if num_blocks_usize > 0 && buf.len() == expected_with_crc_bytes {
            (true, false, false)
        } else if buf.len() == expected_with_meta_crc_bytes {
            (true, true, false)
        } else if buf.len() > expected_with_meta_crc_bytes {
            (true, true, true)
        } else {
            return Err(TokpackError::CorruptIndex(format!(
                "expected {expected_offset_bytes}, {expected_with_crc_bytes}, {expected_with_meta_crc_bytes}, or {expected_with_meta_crc_bytes}+TLV footer bytes for {num_blocks} blocks, got {}",
                buf.len()
            )));
        };

        let mut offsets = Vec::with_capacity(expected_count_usize);
        let chunks = buf[..expected_offset_bytes].chunks_exact(8);
        debug_assert!(chunks.remainder().is_empty());
        for chunk in chunks {
            offsets.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }

        for pair in offsets.windows(2) {
            if pair[0] > pair[1] {
                return Err(TokpackError::CorruptIndex(format!(
                    "non-monotonic block offsets: {} > {}",
                    pair[0], pair[1]
                )));
            }
        }

        if let Some(&last) = offsets.last() {
            if last > payload_len {
                return Err(TokpackError::CorruptIndex(format!(
                    "final offset {last} exceeds payload_len {payload_len}"
                )));
            }
        }

        let block_crc32 = if has_block_crc {
            let mut crcs = Vec::with_capacity(num_blocks_usize);
            let crc_chunks = buf[expected_offset_bytes..expected_with_crc_bytes].chunks_exact(4);
            debug_assert!(crc_chunks.remainder().is_empty());
            for chunk in crc_chunks {
                crcs.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Some(crcs)
        } else {
            None
        };

        let metadata_crc32 = if has_meta_crc {
            let raw = buf[expected_with_crc_bytes..expected_with_meta_crc_bytes]
                .try_into()
                .unwrap();
            Some(u32::from_le_bytes(raw))
        } else {
            None
        };

        let doc_index = if has_tlvs {
            parse_footer_tlvs(buf, expected_with_meta_crc_bytes, total_tokens)?
        } else {
            None
        };

        Ok(Self {
            offsets,
            block_crc32,
            metadata_crc32,
            doc_index,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_header() -> Header {
        let mut sha256 = [0u8; 32];
        for (i, b) in sha256.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(1);
        }
        Header {
            version: 1,
            dtype: Dtype::U16,
            codec: CodecId::RansOrder0,
            prob_bits: 12,
            vocab_size: 50257,
            block_tokens: 4096,
            total_tokens: 10000,
            num_blocks: 3,
            sha256,
        }
    }

    #[test]
    fn test_header_roundtrip() {
        let original = sample_header();
        let mut buf = Vec::new();
        original
            .write_to(&mut buf)
            .expect("write_to should succeed");
        assert_eq!(buf.len(), HEADER_SIZE);
        assert_eq!(&buf[0..4], MAGIC);

        let mut cursor = Cursor::new(&buf);
        let decoded = Header::read_from(&mut cursor).expect("read_from should succeed");
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_header_rejects_bad_magic_and_version() {
        let original = sample_header();
        let mut buf = Vec::new();
        original
            .write_to(&mut buf)
            .expect("write_to should succeed");

        let mut bad_magic = buf.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        let err = Header::read_from(&mut Cursor::new(&bad_magic)).unwrap_err();
        assert!(matches!(err, TokpackError::InvalidMagic), "got {err:?}");

        let mut bad_version = buf;
        bad_version[4..6].copy_from_slice(&99u16.to_le_bytes());
        let err = Header::read_from(&mut Cursor::new(&bad_version)).unwrap_err();
        assert!(
            matches!(err, TokpackError::UnsupportedVersion(99)),
            "got {err:?}"
        );
    }

    #[test]
    fn test_header_validates_prob_bits_and_block_tokens() {
        for bad_bits in [7u8, 15, 16] {
            let mut h = sample_header();
            h.prob_bits = bad_bits;
            let mut buf = Vec::new();
            assert!(
                matches!(h.write_to(&mut buf), Err(TokpackError::CorruptHeader(_))),
                "prob_bits={bad_bits} should be rejected on write"
            );

            // Also verify read_from rejects tampered prob_bits in raw bytes.
            let mut raw = Vec::new();
            sample_header().write_to(&mut raw).unwrap();
            raw[8] = bad_bits;
            assert!(
                matches!(
                    Header::read_from(&mut Cursor::new(&raw)),
                    Err(TokpackError::CorruptHeader(_))
                ),
                "prob_bits={bad_bits} should be rejected on read"
            );
        }

        for good_bits in [8u8, 14] {
            let mut h = sample_header();
            h.prob_bits = good_bits;
            let mut buf = Vec::new();
            h.write_to(&mut buf).expect("valid prob_bits should write");
            let decoded =
                Header::read_from(&mut Cursor::new(&buf)).expect("valid prob_bits should read");
            assert_eq!(decoded.prob_bits, good_bits);
        }

        let mut zero_block = sample_header();
        zero_block.block_tokens = 0;
        let mut buf = Vec::new();
        assert!(matches!(
            zero_block.write_to(&mut buf),
            Err(TokpackError::CorruptHeader(_))
        ));

        let mut max_block = sample_header();
        max_block.block_tokens = MAX_BLOCK_TOKENS;
        max_block.num_blocks = max_block.total_tokens.div_ceil(u64::from(MAX_BLOCK_TOKENS));
        let mut ok_block_buf = Vec::new();
        max_block.write_to(&mut ok_block_buf).unwrap();
        assert_eq!(
            Header::read_from(&mut Cursor::new(&ok_block_buf)).unwrap(),
            max_block
        );

        for bad_block in [MAX_BLOCK_TOKENS + 1, u32::MAX] {
            let mut h = sample_header();
            h.block_tokens = bad_block;
            h.num_blocks = h.total_tokens.div_ceil(u64::from(bad_block));
            assert!(
                matches!(
                    h.write_to(&mut Vec::new()),
                    Err(TokpackError::CorruptHeader(_))
                ),
                "block_tokens={bad_block} should be rejected on write"
            );

            let mut raw = ok_block_buf.clone();
            raw[13..17].copy_from_slice(&bad_block.to_le_bytes());
            assert!(
                matches!(
                    Header::read_from(&mut Cursor::new(&raw)),
                    Err(TokpackError::CorruptHeader(_))
                ),
                "block_tokens={bad_block} should be rejected on read"
            );
        }
    }

    #[test]
    fn test_block_index_validates_monotonic_and_bounds() {
        let valid = BlockIndex {
            offsets: vec![0, 120, 350, 500],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        };
        let mut valid_bytes = Vec::new();
        valid.write_to(&mut valid_bytes).unwrap();
        let parsed = BlockIndex::read_from_slice(&valid_bytes, 3, 500, 10000).unwrap();
        assert_eq!(parsed, valid);

        let valid_crc = BlockIndex {
            offsets: vec![0, 120, 350, 500],
            block_crc32: Some(vec![0x1122_3344, 0x5566_7788, 0x99AA_BBCC]),
            metadata_crc32: None,
            doc_index: None,
        };
        let mut valid_crc_bytes = Vec::new();
        valid_crc.write_to(&mut valid_crc_bytes).unwrap();
        let parsed_crc = BlockIndex::read_from_slice(&valid_crc_bytes, 3, 500, 10000).unwrap();
        assert_eq!(parsed_crc, valid_crc);

        let valid_meta_crc = BlockIndex {
            offsets: vec![0, 120, 350, 500],
            block_crc32: Some(vec![0x1122_3344, 0x5566_7788, 0x99AA_BBCC]),
            metadata_crc32: Some(0xDEAD_BEEF),
            doc_index: None,
        };
        let mut valid_meta_crc_bytes = Vec::new();
        valid_meta_crc.write_to(&mut valid_meta_crc_bytes).unwrap();
        let parsed_meta_crc =
            BlockIndex::read_from_slice(&valid_meta_crc_bytes, 3, 500, 10000).unwrap();
        assert_eq!(parsed_meta_crc, valid_meta_crc);
        assert_eq!(parsed_meta_crc.metadata_crc32(), Some(0xDEAD_BEEF));

        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee_two(b"1234", b"56789"), 0xCBF4_3926);

        // Non-monotonic offsets: 350 -> 200
        let non_monotonic = BlockIndex {
            offsets: vec![0, 350, 200, 500],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        };
        let mut bad_bytes = Vec::new();
        non_monotonic.write_to(&mut bad_bytes).unwrap();
        let err = BlockIndex::read_from_slice(&bad_bytes, 3, 500, 10000).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptIndex(_)), "got {err:?}");

        // Exceeds payload_len: 501 > 500
        let out_of_bounds = BlockIndex {
            offsets: vec![0, 120, 350, 501],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        };
        let mut oob_bytes = Vec::new();
        out_of_bounds.write_to(&mut oob_bytes).unwrap();
        let err = BlockIndex::read_from_slice(&oob_bytes, 3, 500, 10000).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptIndex(_)), "got {err:?}");
    }

    #[test]
    fn test_block_index_empty_and_wrong_slice_len() {
        let empty = BlockIndex {
            offsets: vec![0],
            block_crc32: None,
            metadata_crc32: None,
            doc_index: None,
        };
        let mut empty_bytes = Vec::new();
        empty.write_to(&mut empty_bytes).unwrap();
        assert_eq!(
            BlockIndex::read_from_slice(&empty_bytes, 0, 0, 10000).unwrap(),
            empty
        );

        let empty_meta = BlockIndex {
            offsets: vec![0],
            block_crc32: Some(vec![]),
            metadata_crc32: Some(0xCAFE_BABE),
            doc_index: None,
        };
        let mut empty_meta_bytes = Vec::new();
        empty_meta.write_to(&mut empty_meta_bytes).unwrap();
        assert_eq!(empty_meta_bytes.len(), 12);
        assert_eq!(
            BlockIndex::read_from_slice(&empty_meta_bytes, 0, 0, 10000).unwrap(),
            empty_meta
        );

        let err = BlockIndex::read_from_slice(&empty_bytes, 1, 0, 10000).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptIndex(_)), "got {err:?}");

        let err = BlockIndex::read_from_slice(&[0u8; 7], 0, 0, 10000).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptIndex(_)), "got {err:?}");
    }

    #[test]
    fn test_header_rejects_corrupt_fields_and_u32_dtype() {
        let mut h32 = sample_header();
        h32.dtype = Dtype::U32;
        h32.vocab_size = 128_256;
        let mut buf = Vec::new();
        h32.write_to(&mut buf).unwrap();
        assert_eq!(Header::read_from(&mut Cursor::new(&buf)).unwrap(), h32);

        let mut bad_dtype = buf.clone();
        bad_dtype[6] = 99;
        assert!(matches!(
            Header::read_from(&mut Cursor::new(&bad_dtype)),
            Err(TokpackError::CorruptHeader(_))
        ));

        let mut bad_codec = buf;
        bad_codec[7] = 99;
        assert!(matches!(
            Header::read_from(&mut Cursor::new(&bad_codec)),
            Err(TokpackError::CorruptHeader(_))
        ));

        let mut bad_blocks = sample_header();
        bad_blocks.num_blocks = 2;
        assert!(matches!(
            bad_blocks.write_to(&mut Vec::new()),
            Err(TokpackError::CorruptHeader(_))
        ));
    }

    #[test]
    fn test_header_validates_vocab_size_against_dtype_and_total_tokens() {
        // U16 max valid vocab_size is 65_536
        let mut u16_max = sample_header();
        u16_max.vocab_size = 65_536;
        let mut ok_buf = Vec::new();
        u16_max.write_to(&mut ok_buf).unwrap();
        assert_eq!(
            Header::read_from(&mut Cursor::new(&ok_buf)).unwrap(),
            u16_max
        );

        // U16 with vocab_size > 65_536 must fail on both write and read
        let mut u16_oversized = sample_header();
        u16_oversized.vocab_size = 65_537;
        assert!(matches!(
            u16_oversized.write_to(&mut Vec::new()),
            Err(TokpackError::CorruptHeader(_))
        ));
        let mut tampered_vocab = ok_buf.clone();
        tampered_vocab[9..13].copy_from_slice(&65_537u32.to_le_bytes());
        assert!(matches!(
            Header::read_from(&mut Cursor::new(&tampered_vocab)),
            Err(TokpackError::CorruptHeader(_))
        ));

        // total_tokens > 0 with vocab_size == 0 must fail on both write and read
        let mut zero_vocab = sample_header();
        zero_vocab.vocab_size = 0;
        assert!(matches!(
            zero_vocab.write_to(&mut Vec::new()),
            Err(TokpackError::CorruptHeader(_))
        ));
        let mut tampered_zero_vocab = ok_buf;
        tampered_zero_vocab[9..13].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            Header::read_from(&mut Cursor::new(&tampered_zero_vocab)),
            Err(TokpackError::CorruptHeader(_))
        ));

        // Empty shard (total_tokens == 0, num_blocks == 0) with vocab_size == 0 is allowed
        let mut empty_shard = sample_header();
        empty_shard.total_tokens = 0;
        empty_shard.num_blocks = 0;
        empty_shard.vocab_size = 0;
        let mut empty_buf = Vec::new();
        empty_shard.write_to(&mut empty_buf).unwrap();
        assert_eq!(
            Header::read_from(&mut Cursor::new(&empty_buf)).unwrap(),
            empty_shard
        );
    }

    #[test]
    fn test_header_rejects_truncated_buffers_and_block_index_overflow() {
        let mut full = Vec::new();
        sample_header().write_to(&mut full).unwrap();

        for len in [0usize, 3, 5, 64] {
            let err = Header::read_from(&mut Cursor::new(&full[..len])).unwrap_err();
            assert!(
                matches!(err, TokpackError::Io(_)),
                "len={len} should return Io error, got {err:?}"
            );
        }

        let err = BlockIndex::read_from_slice(&[], u64::MAX, 0, 0).unwrap_err();
        assert!(matches!(err, TokpackError::CorruptIndex(_)), "got {err:?}");
    }

    #[test]
    fn test_header_rejects_oversized_vocab_size() {
        let mut max_ok = sample_header();
        max_ok.dtype = Dtype::U32;
        max_ok.vocab_size = MAX_VOCAB_SIZE;
        let mut ok_buf = Vec::new();
        max_ok.write_to(&mut ok_buf).unwrap();
        assert_eq!(
            Header::read_from(&mut Cursor::new(&ok_buf)).unwrap(),
            max_ok
        );

        for bad_vocab in [MAX_VOCAB_SIZE + 1, u32::MAX] {
            let mut h = sample_header();
            h.dtype = Dtype::U32;
            h.vocab_size = bad_vocab;
            assert!(
                matches!(
                    h.write_to(&mut Vec::new()),
                    Err(TokpackError::CorruptHeader(_))
                ),
                "vocab_size={bad_vocab} should be rejected on write"
            );

            let mut raw = ok_buf.clone();
            raw[9..13].copy_from_slice(&bad_vocab.to_le_bytes());
            assert!(
                matches!(
                    Header::read_from(&mut Cursor::new(&raw)),
                    Err(TokpackError::CorruptHeader(_))
                ),
                "vocab_size={bad_vocab} should be rejected on read"
            );
        }
    }

    #[test]
    fn test_bigram_lz_rans_header_roundtrip() {
        for (dtype, vocab_size) in [(Dtype::U16, 50_257u32), (Dtype::U32, 128_256u32)] {
            let mut h = sample_header();
            h.dtype = dtype;
            h.vocab_size = vocab_size;
            h.codec = CodecId::BigramLzRans;

            let mut buf = Vec::new();
            h.write_to(&mut buf).expect("write_to should succeed");
            assert_eq!(buf[7], 2);

            let decoded =
                Header::read_from(&mut Cursor::new(&buf)).expect("read_from should succeed");
            assert_eq!(decoded, h);
        }
    }
}
