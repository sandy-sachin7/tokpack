use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use tokpack_core::{
    write_multimodal_u16_file, write_multimodal_u16_file_with_docs, write_multimodal_u32_file,
    write_multimodal_u32_file_with_docs, write_u16_file_with_codec,
    write_u16_file_with_codec_and_docs, write_u32_file_with_codec,
    write_u32_file_with_codec_and_docs, CodecId, Dtype, Header, TokpackError, TpkBlockDecoder,
    TpkReader,
};
#[cfg(feature = "remote")]
use tokpack_core::{RemoteConfig, RemoteTpkShard};

trait TokenElem: Copy + Default + Sized {
    const BYTES: usize;
    fn from_le_slice(bytes: &[u8]) -> Self;
    fn write_le_bytes(self, dst: &mut [u8]);
    fn write_file(
        path: &Path,
        tokens: &[Self],
        vocab_size: u32,
        block_tokens: u32,
        codec: CodecId,
        doc_lengths: Option<&[u32]>,
    ) -> Result<Header, TokpackError>;
    fn read_block(reader: &TpkReader, idx: u64, out: &mut Vec<Self>) -> Result<(), TokpackError>;
    fn read_range(
        reader: &TpkReader,
        start: u64,
        len: usize,
        out: &mut Vec<Self>,
    ) -> Result<(), TokpackError>;
    fn read_all(reader: &TpkReader) -> Result<Vec<Self>, TokpackError>;
}

impl TokenElem for u16 {
    const BYTES: usize = 2;

    fn from_le_slice(bytes: &[u8]) -> Self {
        u16::from_le_bytes([bytes[0], bytes[1]])
    }

    fn write_le_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_le_bytes());
    }

    fn write_file(
        path: &Path,
        tokens: &[Self],
        vocab_size: u32,
        block_tokens: u32,
        codec: CodecId,
        doc_lengths: Option<&[u32]>,
    ) -> Result<Header, TokpackError> {
        match doc_lengths {
            Some(docs) => write_u16_file_with_codec_and_docs(
                path,
                tokens,
                vocab_size,
                block_tokens,
                codec,
                docs,
            ),
            None => write_u16_file_with_codec(path, tokens, vocab_size, block_tokens, codec),
        }
    }

    fn read_block(reader: &TpkReader, idx: u64, out: &mut Vec<Self>) -> Result<(), TokpackError> {
        reader.read_block_u16(idx, out)
    }

    fn read_range(
        reader: &TpkReader,
        start: u64,
        len: usize,
        out: &mut Vec<Self>,
    ) -> Result<(), TokpackError> {
        reader.read_range_u16(start, len, out)
    }

    fn read_all(reader: &TpkReader) -> Result<Vec<Self>, TokpackError> {
        reader.read_all_u16()
    }
}

impl TokenElem for u32 {
    const BYTES: usize = 4;

    fn from_le_slice(bytes: &[u8]) -> Self {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn write_le_bytes(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_le_bytes());
    }

    fn write_file(
        path: &Path,
        tokens: &[Self],
        vocab_size: u32,
        block_tokens: u32,
        codec: CodecId,
        doc_lengths: Option<&[u32]>,
    ) -> Result<Header, TokpackError> {
        match doc_lengths {
            Some(docs) => write_u32_file_with_codec_and_docs(
                path,
                tokens,
                vocab_size,
                block_tokens,
                codec,
                docs,
            ),
            None => write_u32_file_with_codec(path, tokens, vocab_size, block_tokens, codec),
        }
    }

    fn read_block(reader: &TpkReader, idx: u64, out: &mut Vec<Self>) -> Result<(), TokpackError> {
        reader.read_block_u32(idx, out)
    }

    fn read_range(
        reader: &TpkReader,
        start: u64,
        len: usize,
        out: &mut Vec<Self>,
    ) -> Result<(), TokpackError> {
        reader.read_range_u32(start, len, out)
    }

    fn read_all(reader: &TpkReader) -> Result<Vec<Self>, TokpackError> {
        reader.read_all_u32()
    }
}

enum DecodedTokens {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl DecodedTokens {
    fn into_py_bytearray(self, py: Python<'_>) -> PyResult<Bound<'_, PyByteArray>> {
        match self {
            Self::U16(tokens) => tokens_to_py_bytearray(py, &tokens),
            Self::U32(tokens) => tokens_to_py_bytearray(py, &tokens),
        }
    }
}

fn tokens_to_py_bytearray<'py, T: TokenElem>(
    py: Python<'py>,
    tokens: &[T],
) -> PyResult<Bound<'py, PyByteArray>> {
    let byte_len = tokens
        .len()
        .checked_mul(T::BYTES)
        .ok_or_else(|| PyValueError::new_err("decoded byte length overflows usize"))?;
    PyByteArray::new_with(py, byte_len, |dst| {
        for (chunk, &tok) in dst.chunks_exact_mut(T::BYTES).zip(tokens.iter()) {
            tok.write_le_bytes(chunk);
        }
        Ok(())
    })
}

fn map_tokpack_err(err: TokpackError) -> PyErr {
    match err {
        TokpackError::OutOfBounds { .. } => PyIndexError::new_err(err.to_string()),
        TokpackError::Io(io_err) => PyErr::from(io_err),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_dtype(dtype: &str) -> PyResult<Dtype> {
    match dtype {
        "uint16" => Ok(Dtype::U16),
        "uint32" => Ok(Dtype::U32),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'uint16' or 'uint32'"
        ))),
    }
}

fn dtype_str(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::U16 => "uint16",
        Dtype::U32 => "uint32",
    }
}

fn parse_codec(codec: &str) -> PyResult<CodecId> {
    match codec {
        "bigram_lz" => Ok(CodecId::BigramLzRans),
        "rans_order0" => Ok(CodecId::RansOrder0),
        other => Err(PyValueError::new_err(format!(
            "unsupported codec {other:?}; expected 'bigram_lz' or 'rans_order0'"
        ))),
    }
}

fn parse_doc_lengths(doc_lengths: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u32>>> {
    let Some(obj) = doc_lengths else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let value: i64 = item?.extract().map_err(|_| {
            PyValueError::new_err("doc_lengths entries must be integers in [0, 2**32)")
        })?;
        if !(0..(1i64 << 32)).contains(&value) {
            return Err(PyValueError::new_err(format!(
                "doc_lengths entry {value} out of range [0, 2**32)"
            )));
        }
        out.push(value as u32);
    }
    Ok(Some(out))
}

fn codec_str(codec: CodecId) -> &'static str {
    match codec {
        CodecId::RansOrder0 => "rans_order0",
        CodecId::BigramLzRans => "bigram_lz",
        CodecId::MultimodalRvqRans => "multimodal_rvq",
    }
}

fn hex_sha256(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn header_to_pydict(
    py: Python<'_>,
    path: &str,
    header: &Header,
    compressed_bytes: u64,
) -> PyResult<Py<PyDict>> {
    let elem_bytes: u64 = match header.dtype {
        Dtype::U16 => 2,
        Dtype::U32 => 4,
    };
    let raw_bytes = header.total_tokens.saturating_mul(elem_bytes);
    let ratio = if compressed_bytes == 0 {
        0.0
    } else {
        raw_bytes as f64 / compressed_bytes as f64
    };

    let dict = PyDict::new(py);
    dict.set_item("path", path)?;
    dict.set_item("dtype", dtype_str(header.dtype))?;
    dict.set_item("codec", codec_str(header.codec))?;
    dict.set_item("vocab_size", header.vocab_size)?;
    dict.set_item("block_tokens", header.block_tokens)?;
    dict.set_item("total_tokens", header.total_tokens)?;
    dict.set_item("num_blocks", header.num_blocks)?;
    dict.set_item("prob_bits", header.prob_bits)?;
    dict.set_item("sha256", hex_sha256(&header.sha256))?;
    dict.set_item("raw_bytes", raw_bytes)?;
    dict.set_item("compressed_bytes", compressed_bytes)?;
    dict.set_item("ratio", ratio)?;
    Ok(dict.unbind())
}

fn read_bin_tokens<T: TokenElem>(src: &Path) -> PyResult<Vec<T>> {
    let mut file = File::open(src)?;
    let file_len = file.metadata()?.len();
    if file_len % (T::BYTES as u64) != 0 {
        return Err(PyValueError::new_err(format!(
            "input file byte length {file_len} is not divisible by {}",
            T::BYTES
        )));
    }
    let num_tokens = usize::try_from(file_len / (T::BYTES as u64)).map_err(|_| {
        map_tokpack_err(TokpackError::OutOfBounds {
            requested: file_len,
            total: usize::MAX as u64,
        })
    })?;
    let mut tokens = Vec::with_capacity(num_tokens);
    let mut buf = vec![0u8; 64 * 1024];
    let mut carry = 0usize;
    loop {
        let n = file.read(&mut buf[carry..])?;
        if n == 0 {
            if carry != 0 {
                return Err(PyValueError::new_err(
                    "unexpected trailing bytes in input file",
                ));
            }
            break;
        }
        let total = carry + n;
        let aligned = (total / T::BYTES) * T::BYTES;
        for chunk in buf[..aligned].chunks_exact(T::BYTES) {
            tokens.push(T::from_le_slice(chunk));
        }
        carry = total - aligned;
        if carry > 0 {
            buf.copy_within(aligned..total, 0);
        }
    }
    Ok(tokens)
}

fn encode_bin_typed<T: TokenElem>(
    src_bin: &Path,
    dst_tpk: &Path,
    vocab_size: u32,
    block_tokens: u32,
    codec: CodecId,
    doc_lengths: Option<&[u32]>,
) -> PyResult<(Header, u64)> {
    let tokens = read_bin_tokens::<T>(src_bin)?;
    let header = T::write_file(
        dst_tpk,
        &tokens,
        vocab_size,
        block_tokens,
        codec,
        doc_lengths,
    )
    .map_err(map_tokpack_err)?;
    let compressed_bytes = std::fs::metadata(dst_tpk)?.len();
    Ok((header, compressed_bytes))
}

fn cells_to_tokens<T: TokenElem>(cells: &[ReadOnlyCell<u8>]) -> PyResult<Vec<T>> {
    if cells.len() % T::BYTES != 0 {
        return Err(PyValueError::new_err(format!(
            "byte length {} is not divisible by {}",
            cells.len(),
            T::BYTES
        )));
    }
    let mut out = Vec::with_capacity(cells.len() / T::BYTES);
    let mut tmp = [0u8; 4];
    for chunk in cells.chunks_exact(T::BYTES) {
        for (i, cell) in chunk.iter().enumerate() {
            tmp[i] = cell.get();
        }
        out.push(T::from_le_slice(&tmp[..T::BYTES]));
    }
    Ok(out)
}

fn read_buffer_tokens<T: TokenElem>(py: Python<'_>, buf: &PyBuffer<u8>) -> PyResult<Vec<T>> {
    if buf.len_bytes() == 0 {
        return Ok(Vec::new());
    }
    let cells = buf
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("input buffer must be C-contiguous"))?;
    cells_to_tokens::<T>(cells)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src_bin, dst_tpk, dtype, vocab_size, block_tokens=4096, codec="bigram_lz", doc_lengths=None))]
fn encode_bin(
    py: Python<'_>,
    src_bin: &str,
    dst_tpk: &str,
    dtype: &str,
    vocab_size: u32,
    block_tokens: u32,
    codec: &str,
    doc_lengths: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_dtype = parse_dtype(dtype)?;
    let parsed_codec = parse_codec(codec)?;
    let parsed_docs = parse_doc_lengths(doc_lengths)?;
    let (header, compressed_bytes) = py.allow_threads(|| {
        let src = Path::new(src_bin);
        let dst = Path::new(dst_tpk);
        match parsed_dtype {
            Dtype::U16 => encode_bin_typed::<u16>(
                src,
                dst,
                vocab_size,
                block_tokens,
                parsed_codec,
                parsed_docs.as_deref(),
            ),
            Dtype::U32 => encode_bin_typed::<u32>(
                src,
                dst,
                vocab_size,
                block_tokens,
                parsed_codec,
                parsed_docs.as_deref(),
            ),
        }
    })?;
    header_to_pydict(py, dst_tpk, &header, compressed_bytes)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, dst_tpk, dtype, vocab_size, block_tokens=4096, codec="bigram_lz", doc_lengths=None))]
fn encode_bytes(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    dst_tpk: &str,
    dtype: &str,
    vocab_size: u32,
    block_tokens: u32,
    codec: &str,
    doc_lengths: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_dtype = parse_dtype(dtype)?;
    let parsed_codec = parse_codec(codec)?;
    let parsed_docs = parse_doc_lengths(doc_lengths)?;
    let buf = PyBuffer::<u8>::get(data)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("input buffer must be C-contiguous"));
    }

    let (header, compressed_bytes) = match parsed_dtype {
        Dtype::U16 => {
            let tokens = read_buffer_tokens::<u16>(py, &buf)?;
            drop(buf);
            py.allow_threads(|| {
                let dst = Path::new(dst_tpk);
                let header = u16::write_file(
                    dst,
                    &tokens,
                    vocab_size,
                    block_tokens,
                    parsed_codec,
                    parsed_docs.as_deref(),
                )?;
                let compressed_bytes = std::fs::metadata(dst)?.len();
                Ok::<_, TokpackError>((header, compressed_bytes))
            })
            .map_err(map_tokpack_err)?
        }
        Dtype::U32 => {
            let tokens = read_buffer_tokens::<u32>(py, &buf)?;
            drop(buf);
            py.allow_threads(|| {
                let dst = Path::new(dst_tpk);
                let header = u32::write_file(
                    dst,
                    &tokens,
                    vocab_size,
                    block_tokens,
                    parsed_codec,
                    parsed_docs.as_deref(),
                )?;
                let compressed_bytes = std::fs::metadata(dst)?.len();
                Ok::<_, TokpackError>((header, compressed_bytes))
            })
            .map_err(map_tokpack_err)?
        }
    };

    header_to_pydict(py, dst_tpk, &header, compressed_bytes)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, dst_tpk, dtype, shape, vocab_size, block_frames=256, doc_lengths=None))]
fn encode_multimodal_bytes(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    dst_tpk: &str,
    dtype: &str,
    shape: Vec<u64>,
    vocab_size: u32,
    block_frames: u32,
    doc_lengths: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_dtype = parse_dtype(dtype)?;
    let parsed_docs = parse_doc_lengths(doc_lengths)?;
    let buf = PyBuffer::<u8>::get(data)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("input buffer must be C-contiguous"));
    }

    let (header, compressed_bytes) = match parsed_dtype {
        Dtype::U16 => {
            let tokens = read_buffer_tokens::<u16>(py, &buf)?;
            drop(buf);
            py.allow_threads(|| {
                let dst = Path::new(dst_tpk);
                let header = match parsed_docs.as_deref() {
                    Some(docs) => write_multimodal_u16_file_with_docs(
                        dst,
                        &tokens,
                        &shape,
                        vocab_size,
                        block_frames,
                        docs,
                    )?,
                    None => {
                        write_multimodal_u16_file(dst, &tokens, &shape, vocab_size, block_frames)?
                    }
                };
                let compressed_bytes = std::fs::metadata(dst)?.len();
                Ok::<_, TokpackError>((header, compressed_bytes))
            })
            .map_err(map_tokpack_err)?
        }
        Dtype::U32 => {
            let tokens = read_buffer_tokens::<u32>(py, &buf)?;
            drop(buf);
            py.allow_threads(|| {
                let dst = Path::new(dst_tpk);
                let header = match parsed_docs.as_deref() {
                    Some(docs) => write_multimodal_u32_file_with_docs(
                        dst,
                        &tokens,
                        &shape,
                        vocab_size,
                        block_frames,
                        docs,
                    )?,
                    None => {
                        write_multimodal_u32_file(dst, &tokens, &shape, vocab_size, block_frames)?
                    }
                };
                let compressed_bytes = std::fs::metadata(dst)?.len();
                Ok::<_, TokpackError>((header, compressed_bytes))
            })
            .map_err(map_tokpack_err)?
        }
    };

    header_to_pydict(py, dst_tpk, &header, compressed_bytes)
}

#[pyclass(frozen, name = "_TpkReader")]
struct PyTpkReader {
    inner: TpkReader,
}

impl PyTpkReader {
    fn decode_block(&self, idx: u64) -> Result<DecodedTokens, TokpackError> {
        match self.inner.header().dtype {
            Dtype::U16 => {
                let mut out = Vec::new();
                u16::read_block(&self.inner, idx, &mut out)?;
                Ok(DecodedTokens::U16(out))
            }
            Dtype::U32 => {
                let mut out = Vec::new();
                u32::read_block(&self.inner, idx, &mut out)?;
                Ok(DecodedTokens::U32(out))
            }
        }
    }

    fn decode_range(&self, start: u64, length: usize) -> Result<DecodedTokens, TokpackError> {
        match self.inner.header().dtype {
            Dtype::U16 => {
                let mut out = Vec::new();
                u16::read_range(&self.inner, start, length, &mut out)?;
                Ok(DecodedTokens::U16(out))
            }
            Dtype::U32 => {
                let mut out = Vec::new();
                u32::read_range(&self.inner, start, length, &mut out)?;
                Ok(DecodedTokens::U32(out))
            }
        }
    }

    fn decode_all(&self) -> Result<DecodedTokens, TokpackError> {
        match self.inner.header().dtype {
            Dtype::U16 => Ok(DecodedTokens::U16(u16::read_all(&self.inner)?)),
            Dtype::U32 => Ok(DecodedTokens::U32(u32::read_all(&self.inner)?)),
        }
    }

    fn decode_doc(&self, doc_idx: usize) -> Result<DecodedTokens, TokpackError> {
        match self.inner.header().dtype {
            Dtype::U16 => {
                let mut out = Vec::new();
                self.inner.read_doc_u16(doc_idx, &mut out)?;
                Ok(DecodedTokens::U16(out))
            }
            Dtype::U32 => {
                let mut out = Vec::new();
                self.inner.read_doc_u32(doc_idx, &mut out)?;
                Ok(DecodedTokens::U32(out))
            }
        }
    }
}

#[pymethods]
impl PyTpkReader {
    #[new]
    fn open(py: Python<'_>, path: &str) -> PyResult<Self> {
        let reader = py
            .allow_threads(|| TpkReader::open(Path::new(path)))
            .map_err(map_tokpack_err)?;
        Ok(Self { inner: reader })
    }

    #[getter]
    fn total_tokens(&self) -> u64 {
        self.inner.header().total_tokens
    }

    #[getter]
    fn num_blocks(&self) -> u64 {
        self.inner.header().num_blocks
    }

    #[getter]
    fn block_tokens(&self) -> u32 {
        self.inner.header().block_tokens
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_str(self.inner.header().dtype)
    }

    #[getter]
    fn codec(&self) -> &'static str {
        codec_str(self.inner.header().codec)
    }

    #[getter]
    fn vocab_size(&self) -> u32 {
        self.inner.header().vocab_size
    }

    #[getter]
    fn prob_bits(&self) -> u8 {
        self.inner.header().prob_bits
    }

    #[getter]
    fn sha256(&self) -> String {
        hex_sha256(&self.inner.header().sha256)
    }

    #[getter]
    fn tensor_shape(&self) -> Option<Vec<u64>> {
        self.inner.tensor_shape().map(|s| s.to_vec())
    }

    fn read_frames_bytes<'py>(
        &self,
        py: Python<'py>,
        start_frame: u64,
        num_frames: usize,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let decoded = py
            .allow_threads(|| match self.inner.header().dtype {
                Dtype::U16 => {
                    let mut out = Vec::new();
                    self.inner
                        .read_frames_u16(start_frame, num_frames, &mut out)?;
                    Ok::<_, TokpackError>(DecodedTokens::U16(out))
                }
                Dtype::U32 => {
                    let mut out = Vec::new();
                    self.inner
                        .read_frames_u32(start_frame, num_frames, &mut out)?;
                    Ok::<_, TokpackError>(DecodedTokens::U32(out))
                }
            })
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }

    #[getter]
    fn doc_count(&self) -> Option<usize> {
        self.inner.doc_count()
    }

    #[getter]
    fn doc_index_sha256(&self) -> Option<String> {
        self.inner.doc_index_sha256()
    }

    fn doc_range(&self, doc_idx: usize) -> PyResult<(u64, u64)> {
        self.inner.doc_range(doc_idx).map_err(map_tokpack_err)
    }

    fn read_doc_bytes<'py>(
        &self,
        py: Python<'py>,
        doc_idx: usize,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let decoded = py
            .allow_threads(|| self.decode_doc(doc_idx))
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }

    fn read_block_bytes<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let decoded = py
            .allow_threads(|| self.decode_block(idx))
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }

    fn read_range_bytes<'py>(
        &self,
        py: Python<'py>,
        start: u64,
        length: usize,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let decoded = py
            .allow_threads(|| self.decode_range(start, length))
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }

    fn read_all_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyByteArray>> {
        let decoded = py
            .allow_threads(|| self.decode_all())
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }

    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        let res = py.allow_threads(|| self.inner.verify_sha256());
        match res {
            Ok(()) => Ok(true),
            Err(TokpackError::ChecksumMismatch | TokpackError::CorruptBlock(_)) => Ok(false),
            Err(err) => Err(map_tokpack_err(err)),
        }
    }
}

fn extract_buffer_bytes(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    let buf = PyBuffer::<u8>::get(obj)?;
    buf.to_vec(py)
}

fn with_buffer_slice<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[u8]) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return f(b.as_bytes());
    }
    let bytes = extract_buffer_bytes(py, obj)?;
    f(&bytes)
}

#[pyclass(frozen, name = "_TpkBlockDecoder")]
struct PyTpkBlockDecoder {
    inner: TpkBlockDecoder,
}

impl PyTpkBlockDecoder {
    fn decode_block(&self, idx: u64, payload: &[u8]) -> Result<DecodedTokens, TokpackError> {
        match self.inner.header().dtype {
            Dtype::U16 => {
                let mut out = Vec::new();
                self.inner
                    .decode_block_payload_u16(idx, payload, &mut out)?;
                Ok(DecodedTokens::U16(out))
            }
            Dtype::U32 => {
                let mut out = Vec::new();
                self.inner
                    .decode_block_payload_u32(idx, payload, &mut out)?;
                Ok(DecodedTokens::U32(out))
            }
        }
    }
}

#[pymethods]
impl PyTpkBlockDecoder {
    #[staticmethod]
    fn parse_footer_offset(
        py: Python<'_>,
        tail8: &Bound<'_, PyAny>,
        file_len: u64,
    ) -> PyResult<u64> {
        with_buffer_slice(py, tail8, |bytes| {
            let arr: &[u8; 8] = bytes.try_into().map_err(|_| {
                PyValueError::new_err(format!(
                    "tail8 must be exactly 8 bytes, got {}",
                    bytes.len()
                ))
            })?;
            TpkBlockDecoder::parse_footer_offset(arr, file_len).map_err(map_tokpack_err)
        })
    }

    #[new]
    fn new(
        py: Python<'_>,
        header_and_model: &Bound<'_, PyAny>,
        footer_index_bytes: &Bound<'_, PyAny>,
        footer_offset: u64,
        file_len: u64,
    ) -> PyResult<Self> {
        let inner = with_buffer_slice(py, header_and_model, |hm| {
            with_buffer_slice(py, footer_index_bytes, |fi| {
                TpkBlockDecoder::from_metadata_slices(hm, fi, footer_offset, file_len)
                    .map_err(map_tokpack_err)
            })
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn total_tokens(&self) -> u64 {
        self.inner.header().total_tokens
    }

    #[getter]
    fn num_blocks(&self) -> u64 {
        self.inner.header().num_blocks
    }

    #[getter]
    fn block_tokens(&self) -> u32 {
        self.inner.header().block_tokens
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_str(self.inner.header().dtype)
    }

    #[getter]
    fn codec(&self) -> &'static str {
        codec_str(self.inner.header().codec)
    }

    #[getter]
    fn vocab_size(&self) -> u32 {
        self.inner.header().vocab_size
    }

    #[getter]
    fn prob_bits(&self) -> u8 {
        self.inner.header().prob_bits
    }

    #[getter]
    fn sha256(&self) -> String {
        hex_sha256(&self.inner.header().sha256)
    }

    #[getter]
    fn tensor_shape(&self) -> Option<Vec<u64>> {
        self.inner.tensor_shape().map(|s| s.to_vec())
    }

    #[getter]
    fn doc_count(&self) -> Option<usize> {
        self.inner.doc_count()
    }

    #[getter]
    fn doc_index_sha256(&self) -> Option<String> {
        self.inner.doc_index_sha256()
    }

    fn doc_range(&self, doc_idx: usize) -> PyResult<(u64, u64)> {
        self.inner.doc_range(doc_idx).map_err(map_tokpack_err)
    }

    #[getter]
    fn payload_start(&self) -> u64 {
        self.inner.payload_start()
    }

    fn block_byte_range(&self, idx: u64) -> PyResult<(u64, u64)> {
        self.inner.block_byte_range(idx).map_err(map_tokpack_err)
    }

    fn decode_block_bytes<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
        payload: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let payload_vec = extract_buffer_bytes(py, payload)?;
        let decoded = py
            .allow_threads(|| self.decode_block(idx, &payload_vec))
            .map_err(map_tokpack_err)?;
        decoded.into_py_bytearray(py)
    }
}

#[cfg(feature = "remote")]
#[pyclass(frozen, name = "_RustRemoteShard")]
struct PyRustRemoteShard {
    inner: RemoteTpkShard,
}

#[cfg(feature = "remote")]
#[pymethods]
impl PyRustRemoteShard {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        url,
        *,
        headers=None,
        cache_blocks=64,
        timeout=30.0,
        max_retries=3,
        max_concurrency=8,
        verify_etag=true,
        aws_region=None,
        aws_endpoint=None,
        aws_access_key_id=None,
        aws_secret_access_key=None,
        aws_session_token=None,
    ))]
    fn open(
        py: Python<'_>,
        url: &str,
        headers: Option<&Bound<'_, PyDict>>,
        cache_blocks: usize,
        timeout: f64,
        max_retries: usize,
        max_concurrency: usize,
        verify_etag: bool,
        aws_region: Option<String>,
        aws_endpoint: Option<String>,
        aws_access_key_id: Option<String>,
        aws_secret_access_key: Option<String>,
        aws_session_token: Option<String>,
    ) -> PyResult<Self> {
        if !timeout.is_finite() || timeout <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "timeout must be > 0, got {timeout}"
            )));
        }
        let mut http_headers = std::collections::HashMap::new();
        if let Some(dict) = headers {
            for (k, v) in dict.iter() {
                http_headers.insert(
                    k.str()?.to_string_lossy().into_owned(),
                    v.str()?.to_string_lossy().into_owned(),
                );
            }
        }
        let config = RemoteConfig {
            aws_region,
            aws_endpoint,
            aws_access_key_id,
            aws_secret_access_key,
            aws_session_token,
            http_headers,
            timeout_secs: timeout.ceil().max(1.0) as u64,
            max_retries,
            max_concurrency: max_concurrency.max(1),
            cache_blocks,
            verify_etag,
        };
        let url_owned = url.to_string();
        let inner = py
            .allow_threads(|| RemoteTpkShard::open(&url_owned, config))
            .map_err(map_tokpack_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn url(&self) -> &str {
        self.inner.url()
    }

    #[getter]
    fn etag(&self) -> Option<&str> {
        self.inner.etag()
    }

    #[getter]
    fn total_tokens(&self) -> u64 {
        self.inner.header().total_tokens
    }

    #[getter]
    fn num_blocks(&self) -> u64 {
        self.inner.header().num_blocks
    }

    #[getter]
    fn block_tokens(&self) -> u32 {
        self.inner.header().block_tokens
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_str(self.inner.header().dtype)
    }

    #[getter]
    fn codec(&self) -> &'static str {
        codec_str(self.inner.header().codec)
    }

    #[getter]
    fn vocab_size(&self) -> u32 {
        self.inner.header().vocab_size
    }

    #[getter]
    fn prob_bits(&self) -> u8 {
        self.inner.header().prob_bits
    }

    #[getter]
    fn sha256(&self) -> String {
        hex_sha256(&self.inner.header().sha256)
    }

    #[getter]
    fn tensor_shape(&self) -> Option<Vec<u64>> {
        self.inner.tensor_shape().map(|s| s.to_vec())
    }

    #[getter]
    fn doc_count(&self) -> Option<usize> {
        self.inner.doc_count()
    }

    #[getter]
    fn doc_index_sha256(&self) -> Option<String> {
        self.inner.doc_index_sha256()
    }

    fn doc_range(&self, doc_idx: usize) -> PyResult<(u64, u64)> {
        self.inner.doc_range(doc_idx).map_err(map_tokpack_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let s = self.inner.stats();
        let dict = PyDict::new(py);
        dict.set_item("requests", s.requests)?;
        dict.set_item("bytes_fetched", s.bytes_fetched)?;
        dict.set_item("blocks_decoded", s.blocks_decoded)?;
        dict.set_item("cache_hits", s.cache_hits)?;
        dict.set_item("cache_misses", s.cache_misses)?;
        Ok(dict.unbind())
    }

    fn read_range_bytes<'py>(
        &self,
        py: Python<'py>,
        start: u64,
        length: usize,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let bytes = py
            .allow_threads(|| self.inner.read_range_bytes(start, length))
            .map_err(map_tokpack_err)?;
        Ok(PyByteArray::new(py, &bytes))
    }

    fn read_doc_bytes<'py>(
        &self,
        py: Python<'py>,
        doc_idx: usize,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let bytes = py
            .allow_threads(|| self.inner.read_doc_bytes(doc_idx))
            .map_err(map_tokpack_err)?;
        Ok(PyByteArray::new(py, &bytes))
    }

    fn read_block_bytes<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let header = self.inner.header();
        if idx >= header.num_blocks {
            return Err(PyIndexError::new_err(format!(
                "block index {idx} out of range (num_blocks={})",
                header.num_blocks
            )));
        }
        let bt = u64::from(header.block_tokens);
        let start = idx * bt;
        let len = (header.total_tokens - start).min(bt) as usize;
        let bytes = py
            .allow_threads(|| self.inner.read_range_bytes(start, len))
            .map_err(map_tokpack_err)?;
        Ok(PyByteArray::new(py, &bytes))
    }

    #[pyo3(signature = (ranges, wait=true))]
    fn prefetch_ranges(&self, py: Python<'_>, ranges: Vec<(u64, u64)>, wait: bool) -> PyResult<()> {
        if wait {
            py.allow_threads(|| self.inner.prefetch_ranges(&ranges))
                .map_err(map_tokpack_err)
        } else {
            py.allow_threads(|| self.inner.prefetch_ranges_async(&ranges))
                .map_err(map_tokpack_err)
        }
    }

    fn clear_cache(&self) {
        self.inner.clear_cache();
    }
}

#[pymodule]
fn _tokpack(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_bin, m)?)?;
    m.add_function(wrap_pyfunction!(encode_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(encode_multimodal_bytes, m)?)?;
    m.add_class::<PyTpkReader>()?;
    m.add_class::<PyTpkBlockDecoder>()?;
    #[cfg(feature = "remote")]
    m.add_class::<PyRustRemoteShard>()?;
    Ok(())
}
