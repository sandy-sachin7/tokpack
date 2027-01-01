use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use http::header::{HeaderMap, HeaderName, HeaderValue};
use object_store::aws::AmazonS3Builder;
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::http::HttpBuilder;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{ClientOptions, GetOptions, GetRange, ObjectStore, ObjectStoreExt, RetryConfig};
use tokio::runtime::Runtime;
use tokio::sync::{watch, Semaphore};
use tokio::task::JoinHandle;
use url::Url;

use crate::format::{crc32_ieee, Dtype, Header, HEADER_SIZE};
use crate::reader::TpkBlockDecoder;
use crate::TokpackError;

const INITIAL_TAIL_BYTES: u64 = 262_144;
const INITIAL_MODEL_WINDOW_BYTES: u64 = 2 * 1024 * 1024;
const MIN_BASE_FOOTER_BYTES: usize = 12;

/// Configuration for [`RemoteTpkShard`] object-store access, retries, and caching.
#[derive(Debug, Clone)]
pub struct RemoteConfig {
    pub aws_region: Option<String>,
    pub aws_endpoint: Option<String>,
    pub aws_access_key_id: Option<String>,
    pub aws_secret_access_key: Option<String>,
    pub aws_session_token: Option<String>,
    pub http_headers: HashMap<String, String>,
    pub timeout_secs: u64,
    pub max_retries: usize,
    pub max_concurrency: usize,
    pub cache_blocks: usize,
    pub verify_etag: bool,
}

impl Default for RemoteConfig {
    fn default() -> Self {
        Self {
            aws_region: None,
            aws_endpoint: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
            http_headers: HashMap::new(),
            timeout_secs: 30,
            max_retries: 3,
            max_concurrency: 8,
            cache_blocks: 64,
            verify_etag: true,
        }
    }
}

/// I/O and cache counters for [`RemoteTpkShard`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemoteStats {
    pub requests: u64,
    pub bytes_fetched: u64,
    pub blocks_decoded: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

#[derive(Default)]
struct AtomicStats {
    requests: AtomicU64,
    bytes_fetched: AtomicU64,
    blocks_decoded: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
}

impl AtomicStats {
    fn snapshot(&self) -> RemoteStats {
        RemoteStats {
            requests: self.requests.load(Ordering::Relaxed),
            bytes_fetched: self.bytes_fetched.load(Ordering::Relaxed),
            blocks_decoded: self.blocks_decoded.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
        }
    }
}

enum DecodedBlock {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl DecodedBlock {
    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }
}

struct LruBlockCache {
    pid: u32,
    cap: usize,
    entries: HashMap<u64, Arc<DecodedBlock>>,
    order: VecDeque<u64>,
}

impl LruBlockCache {
    fn new(cap: usize) -> Self {
        Self {
            pid: std::process::id(),
            cap,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn reset_if_forked(&mut self) {
        let now = std::process::id();
        if self.pid != now {
            self.pid = now;
            self.entries.clear();
            self.order.clear();
        }
    }

    fn get(&mut self, block_idx: u64) -> Option<Arc<DecodedBlock>> {
        self.reset_if_forked();
        if self.cap == 0 {
            return None;
        }
        let val = self.entries.get(&block_idx).cloned()?;
        self.touch(block_idx);
        Some(val)
    }

    fn insert(&mut self, block_idx: u64, block: Arc<DecodedBlock>) {
        self.reset_if_forked();
        if self.cap == 0 {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(block_idx) {
            e.insert(block);
            self.touch(block_idx);
            return;
        }
        while self.entries.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        self.entries.insert(block_idx, block);
        self.order.push_back(block_idx);
    }

    fn clear(&mut self) {
        self.pid = std::process::id();
        self.entries.clear();
        self.order.clear();
    }

    fn touch(&mut self, block_idx: u64) {
        if let Some(pos) = self.order.iter().position(|&k| k == block_idx) {
            self.order.remove(pos);
        }
        self.order.push_back(block_idx);
    }
}

struct ForkSafeRuntime {
    pid: u32,
    runtime: Option<Arc<Runtime>>,
    store: Option<Arc<dyn ObjectStore>>,
    semaphore: Arc<Semaphore>,
    prefetch_semaphore: Arc<Semaphore>,
    path: ObjectPath,
}

impl Drop for ForkSafeRuntime {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // Never drop a parent-owned Tokio runtime or HTTP client pool in a
            // forked child: Tokio's Drop joins worker threads that no longer exist.
            if let Some(rt) = self.runtime.take() {
                std::mem::forget(rt);
            }
            if let Some(st) = self.store.take() {
                std::mem::forget(st);
            }
        }
    }
}

type InFlightResult = Result<Arc<DecodedBlock>, String>;
type InFlightReceiver = watch::Receiver<Option<InFlightResult>>;
type InFlightSender = watch::Sender<Option<InFlightResult>>;
type PrefetchHandle = JoinHandle<Result<(), TokpackError>>;

/// Async object-store backed `.tpk` shard reader with coalesced range reads,
/// bounded LRU caching, `ETag` verification, and per-PID Tokio runtime isolation.
pub struct RemoteTpkShard {
    url: String,
    config: RemoteConfig,
    decoder: Arc<TpkBlockDecoder>,
    etag: Option<String>,
    file_len: u64,
    owner_pid: AtomicU32,
    cache: Arc<Mutex<LruBlockCache>>,
    in_flight: Arc<Mutex<HashMap<u64, InFlightReceiver>>>,
    stats: Arc<AtomicStats>,
    state: Mutex<ForkSafeRuntime>,
}

fn map_os_err(err: object_store::Error) -> TokpackError {
    let kind = match err {
        object_store::Error::NotFound { .. } => std::io::ErrorKind::NotFound,
        object_store::Error::Precondition { .. } => std::io::ErrorKind::InvalidData,
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => std::io::ErrorKind::PermissionDenied,
        object_store::Error::InvalidPath { .. } => std::io::ErrorKind::InvalidInput,
        _ => std::io::ErrorKind::Other,
    };
    TokpackError::Io(std::io::Error::new(kind, err.to_string()))
}

fn build_runtime() -> Result<Arc<Runtime>, TokpackError> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map(Arc::new)
        .map_err(|e| TokpackError::Io(std::io::Error::other(e)))
}

fn build_client_options(
    config: &RemoteConfig,
    allow_http: bool,
) -> Result<ClientOptions, TokpackError> {
    let mut opts = ClientOptions::new()
        .with_timeout(Duration::from_secs(config.timeout_secs.max(1)))
        .with_allow_http(allow_http);

    if !config.http_headers.is_empty() {
        let mut header_map = HeaderMap::new();
        for (k, v) in &config.http_headers {
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(|e| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid HTTP header name {k:?}: {e}"),
                ))
            })?;
            let val = HeaderValue::from_str(v).map_err(|e| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid HTTP header value for {k:?}: {e}"),
                ))
            })?;
            header_map.insert(name, val);
        }
        opts = opts.with_default_headers(header_map);
    }

    Ok(opts)
}

fn build_retry_config(config: &RemoteConfig) -> RetryConfig {
    RetryConfig {
        max_retries: config.max_retries,
        ..Default::default()
    }
}

fn build_store(
    url_str: &str,
    config: &RemoteConfig,
) -> Result<(Arc<dyn ObjectStore>, ObjectPath), TokpackError> {
    let parsed = Url::parse(url_str).map_err(|e| {
        TokpackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid URL {url_str:?}: {e}"),
        ))
    })?;

    let scheme = parsed.scheme().to_ascii_lowercase();
    match scheme.as_str() {
        "s3" | "r2" => {
            let bucket = parsed.host_str().ok_or_else(|| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("missing bucket name in {url_str:?}"),
                ))
            })?;
            let key = parsed.path().trim_start_matches('/');
            if key.is_empty() {
                return Err(TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("missing object key in {url_str:?}"),
                )));
            }
            let allow_http = config
                .aws_endpoint
                .as_deref()
                .map(|ep| ep.starts_with("http://"))
                .unwrap_or(false);
            let mut builder = AmazonS3Builder::from_env()
                .with_bucket_name(bucket)
                .with_client_options(build_client_options(config, allow_http)?)
                .with_retry(build_retry_config(config));
            if let Some(region) = &config.aws_region {
                builder = builder.with_region(region);
            } else if scheme == "r2" {
                builder = builder.with_region("auto");
            }
            if let Some(endpoint) = &config.aws_endpoint {
                builder = builder.with_endpoint(endpoint);
            }
            if let Some(key_id) = &config.aws_access_key_id {
                builder = builder.with_access_key_id(key_id);
            }
            if let Some(secret) = &config.aws_secret_access_key {
                builder = builder.with_secret_access_key(secret);
            }
            if let Some(token) = &config.aws_session_token {
                builder = builder.with_token(token);
            }
            let store = builder.build().map_err(map_os_err)?;
            let path = ObjectPath::from(key);
            Ok((Arc::new(store), path))
        }
        "gs" => {
            let bucket = parsed.host_str().ok_or_else(|| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("missing bucket name in {url_str:?}"),
                ))
            })?;
            let key = parsed.path().trim_start_matches('/');
            if key.is_empty() {
                return Err(TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("missing object key in {url_str:?}"),
                )));
            }
            let store = GoogleCloudStorageBuilder::from_env()
                .with_bucket_name(bucket)
                .with_client_options(build_client_options(config, false)?)
                .with_retry(build_retry_config(config))
                .build()
                .map_err(map_os_err)?;
            let path = ObjectPath::from(key);
            Ok((Arc::new(store), path))
        }
        "http" | "https" => {
            let host = parsed.host_str().ok_or_else(|| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("missing host in {url_str:?}"),
                ))
            })?;
            let base_url = match parsed.port() {
                Some(port) => format!("{scheme}://{host}:{port}"),
                None => format!("{scheme}://{host}"),
            };
            let allow_http = scheme == "http";
            let store = HttpBuilder::new()
                .with_url(base_url)
                .with_client_options(build_client_options(config, allow_http)?)
                .with_retry(build_retry_config(config))
                .build()
                .map_err(map_os_err)?;
            let path = ObjectPath::from_url_path(parsed.path()).map_err(|e| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid HTTP object path in {url_str:?}: {e}"),
                ))
            })?;
            Ok((Arc::new(store), path))
        }
        "file" => {
            let fs_path = parsed.to_file_path().map_err(|()| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid file:// URL {url_str:?}"),
                ))
            })?;
            let store = LocalFileSystem::new();
            let path = ObjectPath::from_filesystem_path(fs_path).map_err(|e| {
                TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    e.to_string(),
                ))
            })?;
            Ok((Arc::new(store), path))
        }
        other => Err(TokpackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unsupported URI scheme {other:?} in {url_str:?}"),
        ))),
    }
}

fn verify_etag_match(
    expected: Option<&str>,
    actual: Option<&str>,
    verify_etag: bool,
) -> Result<(), TokpackError> {
    if !verify_etag {
        return Ok(());
    }
    if let Some(exp) = expected {
        match actual {
            None => {
                return Err(TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("remote object response omitted ETag (expected {exp:?})"),
                )));
            }
            Some(act) if act != exp => {
                return Err(TokpackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("remote object ETag changed mid-session ({exp:?} -> {act:?})"),
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

async fn fetch_range_checked(
    store: &dyn ObjectStore,
    path: &ObjectPath,
    start: u64,
    end_excl: u64,
    expected_etag: Option<&str>,
    verify_etag: bool,
    stats: &AtomicStats,
) -> Result<bytes::Bytes, TokpackError> {
    let start_usize = usize::try_from(start).map_err(|_| TokpackError::OutOfBounds {
        requested: start,
        total: usize::MAX as u64,
    })?;
    let end_usize = usize::try_from(end_excl).map_err(|_| TokpackError::OutOfBounds {
        requested: end_excl,
        total: usize::MAX as u64,
    })?;
    let expected_len = end_usize.saturating_sub(start_usize);

    let mut opts = GetOptions {
        range: Some(GetRange::Bounded(start..end_excl)),
        ..Default::default()
    };
    if verify_etag {
        if let Some(etag) = expected_etag {
            if !etag.starts_with("W/") {
                opts.if_match = Some(etag.to_string());
            }
        }
    }

    stats.requests.fetch_add(1, Ordering::Relaxed);
    let result = store.get_opts(path, opts).await.map_err(map_os_err)?;
    verify_etag_match(expected_etag, result.meta.e_tag.as_deref(), verify_etag)?;

    let payload = result.bytes().await.map_err(map_os_err)?;
    stats
        .bytes_fetched
        .fetch_add(payload.len() as u64, Ordering::Relaxed);

    if payload.len() != expected_len {
        return Err(TokpackError::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "short range response for bytes {start}..{end_excl}: expected {expected_len}, got {}",
                payload.len()
            ),
        )));
    }

    Ok(payload)
}

fn has_valid_tlv_chain(tlvs: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos < tlvs.len() {
        if tlvs.len() - pos < 12 {
            return false;
        }
        let payload_len = u32::from_le_bytes(tlvs[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let Some(payload_end) = (pos + 8).checked_add(payload_len) else {
            return false;
        };
        let Some(record_end) = payload_end.checked_add(4) else {
            return false;
        };
        if record_end > tlvs.len() {
            return false;
        }
        let stored_crc = u32::from_le_bytes(tlvs[payload_end..record_end].try_into().unwrap());
        let actual_crc = crc32_ieee(&tlvs[pos..payload_end]);
        if actual_crc != stored_crc {
            return false;
        }
        pos = record_end;
    }
    pos == tlvs.len()
}

/// Attempts to infer `payload_start` directly from a footer index slice, supporting
/// both legacy base footers and footers with trailing CRC-32-verified TLV extensions (e.g. `DOC1`).
fn infer_payload_start_from_footer(footer_index_bytes: &[u8], footer_offset: u64) -> Option<u64> {
    if footer_index_bytes.len() < MIN_BASE_FOOTER_BYTES {
        return None;
    }
    let max_payload_len = footer_offset.checked_sub(HEADER_SIZE as u64)?;
    let max_blocks = (footer_index_bytes.len() - MIN_BASE_FOOTER_BYTES) / 12;

    let first = u64::from_le_bytes(footer_index_bytes[0..8].try_into().ok()?);
    if first != 0 {
        return None;
    }

    // Precompute the longest strictly-increasing offset prefix once in O(n).
    let mut prev = 0u64;
    let mut max_valid_blocks = 0usize;
    for i in 1..=max_blocks {
        let cur = u64::from_le_bytes(footer_index_bytes[i * 8..(i + 1) * 8].try_into().ok()?);
        if cur <= prev || cur > max_payload_len {
            break;
        }
        prev = cur;
        max_valid_blocks = i;
    }

    for num_blocks in (0..=max_valid_blocks).rev() {
        let base_len = MIN_BASE_FOOTER_BYTES + num_blocks * 12;
        let offsets_end = (num_blocks + 1) * 8;
        let last = u64::from_le_bytes(
            footer_index_bytes[offsets_end - 8..offsets_end]
                .try_into()
                .ok()?,
        );
        let tlvs = &footer_index_bytes[base_len..];
        if tlvs.is_empty() || has_valid_tlv_chain(tlvs) {
            return footer_offset.checked_sub(last);
        }
    }
    None
}

fn contiguous_runs(sorted_unique: &[u64]) -> Vec<(u64, u64)> {
    if sorted_unique.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut run_start = sorted_unique[0];
    let mut run_end = sorted_unique[0];
    for &idx in &sorted_unique[1..] {
        if idx == run_end + 1 {
            run_end = idx;
        } else {
            runs.push((run_start, run_end));
            run_start = idx;
            run_end = idx;
        }
    }
    runs.push((run_start, run_end));
    runs
}

fn decode_block_to_arc(
    decoder: &TpkBlockDecoder,
    block_idx: u64,
    payload: &[u8],
) -> Result<Arc<DecodedBlock>, TokpackError> {
    match decoder.header().dtype {
        Dtype::U16 => {
            let mut out = Vec::new();
            decoder.decode_block_payload_u16(block_idx, payload, &mut out)?;
            Ok(Arc::new(DecodedBlock::U16(out)))
        }
        Dtype::U32 => {
            let mut out = Vec::new();
            decoder.decode_block_payload_u32(block_idx, payload, &mut out)?;
            Ok(Arc::new(DecodedBlock::U32(out)))
        }
    }
}

type RuntimeAndStore = (
    Arc<Runtime>,
    Arc<dyn ObjectStore>,
    Arc<Semaphore>,
    Arc<Semaphore>,
    ObjectPath,
);

fn io_other(msg: impl Into<String>) -> TokpackError {
    TokpackError::Io(std::io::Error::other(msg.into()))
}

impl RemoteTpkShard {
    /// Opens a remote `.tpk` shard using an exact 3-request sequence:
    /// 1. `HEAD` to capture `size` and `ETag`.
    /// 2. Tail range `GET` (`min(size, 256 KiB)`) to parse `footer_offset` + `BlockIndex` (including `DOC1`).
    /// 3. Header+model range `GET` (`0..payload_start`, or prefix doubling fallback for TLV footers / large models).
    pub fn open(url: &str, config: RemoteConfig) -> Result<Self, TokpackError> {
        let runtime = build_runtime()?;
        let (store, path) = build_store(url, &config)?;
        let stats = Arc::new(AtomicStats::default());

        let (decoder, etag, file_len) = runtime.block_on(async {
            // Request 1: HEAD
            stats.requests.fetch_add(1, Ordering::Relaxed);
            let meta = store.head(&path).await.map_err(map_os_err)?;
            let file_len = meta.size;
            let etag = meta.e_tag.clone();

            if file_len < (HEADER_SIZE + 8) as u64 {
                return Err(TokpackError::CorruptHeader(format!(
                    "remote container too short ({file_len} bytes, minimum {})",
                    HEADER_SIZE + 8
                )));
            }

            // Request 2: tail fetch (min(size, 262_144))
            let tail_len = file_len.min(INITIAL_TAIL_BYTES);
            let tail_start = file_len - tail_len;
            let tail_bytes = fetch_range_checked(
                store.as_ref(),
                &path,
                tail_start,
                file_len,
                etag.as_deref(),
                config.verify_etag,
                &stats,
            )
            .await?;

            let tail8: &[u8; 8] = tail_bytes[tail_bytes.len() - 8..tail_bytes.len()]
                .try_into()
                .map_err(|_| {
                    TokpackError::CorruptHeader("tail shorter than 8 bytes".to_string())
                })?;
            let footer_offset = TpkBlockDecoder::parse_footer_offset(tail8, file_len)?;

            let footer_index_bytes = if footer_offset >= tail_start {
                let rel = (footer_offset - tail_start) as usize;
                tail_bytes[rel..tail_bytes.len() - 8].to_vec()
            } else {
                // Footer exceeds 256 KiB; fetch the missing prefix of the footer.
                let prefix = fetch_range_checked(
                    store.as_ref(),
                    &path,
                    footer_offset,
                    tail_start,
                    etag.as_deref(),
                    config.verify_etag,
                    &stats,
                )
                .await?;
                let mut combined = Vec::with_capacity(prefix.len() + tail_bytes.len() - 8);
                combined.extend_from_slice(&prefix);
                combined.extend_from_slice(&tail_bytes[..tail_bytes.len() - 8]);
                combined
            };

            // Request 3: fetch 0..payload_start in a single GET when possible.
            if tail_start == 0 {
                // Entire file was already fetched in Request 2.
                let decoder = TpkBlockDecoder::from_metadata_slices(
                    &tail_bytes[..footer_offset as usize],
                    &footer_index_bytes,
                    footer_offset,
                    file_len,
                )?;
                return Ok::<_, TokpackError>((decoder, etag, file_len));
            }

            if let Some(payload_start) =
                infer_payload_start_from_footer(&footer_index_bytes, footer_offset)
            {
                let header_and_model = fetch_range_checked(
                    store.as_ref(),
                    &path,
                    0,
                    payload_start,
                    etag.as_deref(),
                    config.verify_etag,
                    &stats,
                )
                .await?;
                if let Ok(decoder) = TpkBlockDecoder::from_metadata_slices(
                    &header_and_model,
                    &footer_index_bytes,
                    footer_offset,
                    file_len,
                ) {
                    return Ok((decoder, etag, file_len));
                }
            }

            // Fallback (e.g., DOC1 TLV footer where num_blocks isn't uniquely determined by footer length).
            let initial_window = footer_offset.min(INITIAL_MODEL_WINDOW_BYTES);
            let mut header_and_model = fetch_range_checked(
                store.as_ref(),
                &path,
                0,
                initial_window,
                etag.as_deref(),
                config.verify_etag,
                &stats,
            )
            .await?
            .to_vec();

            loop {
                match TpkBlockDecoder::from_metadata_slices(
                    &header_and_model,
                    &footer_index_bytes,
                    footer_offset,
                    file_len,
                ) {
                    Ok(decoder) => return Ok((decoder, etag, file_len)),
                    Err(err) => {
                        let fetched = header_and_model.len() as u64;
                        if fetched >= footer_offset || fetched == 0 {
                            return Err(err);
                        }
                        let next_window = footer_offset.min(fetched.saturating_mul(2));
                        let more = fetch_range_checked(
                            store.as_ref(),
                            &path,
                            fetched,
                            next_window,
                            etag.as_deref(),
                            config.verify_etag,
                            &stats,
                        )
                        .await?;
                        header_and_model.extend_from_slice(&more);
                    }
                }
            }
        })?;

        let pid = std::process::id();
        let max_conc = config.max_concurrency.max(1);
        let semaphore = Arc::new(Semaphore::new(max_conc));
        let prefetch_semaphore = Arc::new(Semaphore::new(max_conc.saturating_sub(1).max(1)));
        Ok(Self {
            url: url.to_string(),
            config: config.clone(),
            decoder: Arc::new(decoder),
            etag,
            file_len,
            owner_pid: AtomicU32::new(pid),
            cache: Arc::new(Mutex::new(LruBlockCache::new(config.cache_blocks))),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            stats,
            state: Mutex::new(ForkSafeRuntime {
                pid,
                runtime: Some(runtime),
                store: Some(store),
                semaphore,
                prefetch_semaphore,
                path,
            }),
        })
    }

    fn lock_or_try_after_fork<'a, T>(
        &self,
        mutex: &'a Mutex<T>,
        name: &str,
    ) -> Result<MutexGuard<'a, T>, TokpackError> {
        let now = std::process::id();
        if self.owner_pid.load(Ordering::Acquire) != now {
            match mutex.try_lock() {
                Ok(guard) => Ok(guard),
                Err(TryLockError::WouldBlock) => Err(io_other(format!(
                    "remote shard {name} mutex locked across fork; reopen shard in child process"
                ))),
                Err(TryLockError::Poisoned(_)) => {
                    Err(io_other(format!("remote shard {name} mutex poisoned")))
                }
            }
        } else {
            mutex
                .lock()
                .map_err(|_| io_other(format!("remote shard {name} mutex poisoned")))
        }
    }

    fn runtime_and_store(&self) -> Result<RuntimeAndStore, TokpackError> {
        let now = std::process::id();
        let forked = self.owner_pid.load(Ordering::Acquire) != now;
        let mut guard = self.lock_or_try_after_fork(&self.state, "state")?;
        if forked || guard.pid != now {
            let mut cache = self.lock_or_try_after_fork(&self.cache, "cache")?;
            let mut in_flight = self.lock_or_try_after_fork(&self.in_flight, "in_flight")?;
            let runtime = build_runtime()?;
            let (store, path) = build_store(&self.url, &self.config)?;
            let max_conc = self.config.max_concurrency.max(1);
            let semaphore = Arc::new(Semaphore::new(max_conc));
            let prefetch_semaphore = Arc::new(Semaphore::new(max_conc.saturating_sub(1).max(1)));
            cache.clear();
            in_flight.clear();
            guard.pid = now;
            if let Some(old_rt) = guard.runtime.replace(runtime) {
                std::mem::forget(old_rt);
            }
            if let Some(old_st) = guard.store.replace(store) {
                std::mem::forget(old_st);
            }
            guard.semaphore = semaphore;
            guard.prefetch_semaphore = prefetch_semaphore;
            guard.path = path;
            self.owner_pid.store(now, Ordering::Release);
        }
        let runtime = guard
            .runtime
            .as_ref()
            .ok_or_else(|| io_other("remote shard runtime missing"))?
            .clone();
        let store = guard
            .store
            .as_ref()
            .ok_or_else(|| io_other("remote shard store missing"))?
            .clone();
        Ok((
            runtime,
            store,
            guard.semaphore.clone(),
            guard.prefetch_semaphore.clone(),
            guard.path.clone(),
        ))
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn etag(&self) -> Option<&str> {
        self.etag.as_deref()
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn header(&self) -> &Header {
        self.decoder.header()
    }

    pub fn tensor_shape(&self) -> Option<&[u64]> {
        self.decoder.tensor_shape()
    }

    pub fn doc_count(&self) -> Option<usize> {
        self.decoder.doc_count()
    }

    pub fn doc_index_sha256(&self) -> Option<String> {
        self.decoder.doc_index_sha256()
    }

    pub fn doc_range(&self, doc_idx: usize) -> Result<(u64, u64), TokpackError> {
        self.decoder.doc_range(doc_idx)
    }

    pub fn stats(&self) -> RemoteStats {
        self.stats.snapshot()
    }

    pub fn clear_cache(&self) {
        if let Ok(mut cache) = self.lock_or_try_after_fork(&self.cache, "cache") {
            cache.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_missing_blocks(
        &self,
        runtime: &Arc<Runtime>,
        store: &Arc<dyn ObjectStore>,
        semaphore: &Arc<Semaphore>,
        prefetch_semaphore: Option<&Arc<Semaphore>>,
        path: &ObjectPath,
        new_blocks: Vec<u64>,
        senders: HashMap<u64, InFlightSender>,
    ) -> Vec<PrefetchHandle> {
        struct InFlightGuard {
            in_flight: Arc<Mutex<HashMap<u64, InFlightReceiver>>>,
            senders: Arc<Mutex<HashMap<u64, InFlightSender>>>,
            run_start: u64,
            run_end: u64,
            active: bool,
        }

        impl Drop for InFlightGuard {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                if let Ok(mut inf) = self.in_flight.lock() {
                    for b in self.run_start..=self.run_end {
                        inf.remove(&b);
                    }
                }
                let mut block_senders = Vec::new();
                if let Ok(mut map) = self.senders.lock() {
                    for b in self.run_start..=self.run_end {
                        if let Some(tx) = map.remove(&b) {
                            block_senders.push(tx);
                        }
                    }
                }
                for tx in block_senders {
                    let _ = tx.send(Some(Err("prefetch task aborted".to_string())));
                }
            }
        }

        let runs = contiguous_runs(&new_blocks);
        let senders = Arc::new(Mutex::new(senders));
        let mut handles = Vec::with_capacity(runs.len());

        for (run_start, run_end) in runs {
            let sem = semaphore.clone();
            let prefetch_sem = prefetch_semaphore.cloned();
            let store = store.clone();
            let path = path.clone();
            let decoder = self.decoder.clone();
            let etag = self.etag.clone();
            let verify_etag = self.config.verify_etag;
            let stats = self.stats.clone();
            let cache = self.cache.clone();
            let in_flight = self.in_flight.clone();
            let senders = senders.clone();

            let handle = runtime.spawn(async move {
                let mut guard = InFlightGuard {
                    in_flight: in_flight.clone(),
                    senders: senders.clone(),
                    run_start,
                    run_end,
                    active: true,
                };
                let run_result: Result<Vec<(u64, Arc<DecodedBlock>)>, TokpackError> = async {
                    let _prefetch_permit = match prefetch_sem {
                        Some(psem) => Some(
                            psem.acquire_owned()
                                .await
                                .map_err(|e| io_other(e.to_string()))?,
                        ),
                        None => None,
                    };
                    let _permit = sem
                        .acquire_owned()
                        .await
                        .map_err(|e| io_other(e.to_string()))?;
                    let (byte_start, _) = decoder.block_byte_range(run_start)?;
                    let (_, byte_end_excl) = decoder.block_byte_range(run_end)?;
                    let payload = if byte_end_excl > byte_start {
                        fetch_range_checked(
                            store.as_ref(),
                            &path,
                            byte_start,
                            byte_end_excl,
                            etag.as_deref(),
                            verify_etag,
                            &stats,
                        )
                        .await?
                    } else {
                        bytes::Bytes::new()
                    };

                    let decoded = tokio::task::spawn_blocking(move || {
                        let mut out = Vec::with_capacity((run_end - run_start + 1) as usize);
                        for b in run_start..=run_end {
                            let (bs, be) = decoder.block_byte_range(b)?;
                            let rel_start = (bs - byte_start) as usize;
                            let rel_end = (be - byte_start) as usize;
                            let blk =
                                decode_block_to_arc(&decoder, b, &payload[rel_start..rel_end])?;
                            out.push((b, blk));
                        }
                        Ok::<_, TokpackError>(out)
                    })
                    .await
                    .map_err(|e| io_other(e.to_string()))??;

                    stats
                        .blocks_decoded
                        .fetch_add(decoded.len() as u64, Ordering::Relaxed);
                    Ok(decoded)
                }
                .await;

                match run_result {
                    Ok(decoded) => {
                        if let Ok(mut cache_guard) = cache.lock() {
                            for (b, blk) in &decoded {
                                cache_guard.insert(*b, blk.clone());
                            }
                        }
                        let mut block_senders = Vec::with_capacity(decoded.len());
                        {
                            if let Ok(mut inf) = in_flight.lock() {
                                for b in run_start..=run_end {
                                    inf.remove(&b);
                                }
                            }
                            if let Ok(mut map) = senders.lock() {
                                for (b, blk) in decoded {
                                    if let Some(tx) = map.remove(&b) {
                                        block_senders.push((tx, blk));
                                    }
                                }
                            }
                        }
                        guard.active = false;
                        for (tx, blk) in block_senders {
                            let _ = tx.send(Some(Ok(blk)));
                        }
                        Ok(())
                    }
                    Err(err) => {
                        let err_msg = err.to_string();
                        let mut block_senders = Vec::new();
                        {
                            if let Ok(mut inf) = in_flight.lock() {
                                for b in run_start..=run_end {
                                    inf.remove(&b);
                                }
                            }
                            if let Ok(mut map) = senders.lock() {
                                for b in run_start..=run_end {
                                    if let Some(tx) = map.remove(&b) {
                                        block_senders.push(tx);
                                    }
                                }
                            }
                        }
                        guard.active = false;
                        for tx in block_senders {
                            let _ = tx.send(Some(Err(err_msg.clone())));
                        }
                        Err(err)
                    }
                }
            });
            handles.push(handle);
        }

        handles
    }

    fn load_blocks(
        &self,
        b0: u64,
        b1: u64,
    ) -> Result<HashMap<u64, Arc<DecodedBlock>>, TokpackError> {
        let (runtime, store, semaphore, _prefetch_semaphore, path) = self.runtime_and_store()?;
        let mut blocks = HashMap::new();
        let mut waiters: Vec<(u64, InFlightReceiver)> = Vec::new();
        let mut new_blocks = Vec::new();
        let mut senders = HashMap::new();

        {
            let mut cache = self.lock_or_try_after_fork(&self.cache, "cache")?;
            let mut in_flight = self.lock_or_try_after_fork(&self.in_flight, "in_flight")?;
            let mut hits = 0u64;
            let mut misses = 0u64;
            for b in b0..=b1 {
                if let Some(cached) = cache.get(b) {
                    blocks.insert(b, cached);
                    hits += 1;
                } else {
                    misses += 1;
                    if let Some(rx) = in_flight.get(&b) {
                        waiters.push((b, rx.clone()));
                    } else {
                        let (tx, rx) = watch::channel(None);
                        in_flight.insert(b, rx.clone());
                        senders.insert(b, tx);
                        waiters.push((b, rx));
                        new_blocks.push(b);
                    }
                }
            }
            self.stats.cache_hits.fetch_add(hits, Ordering::Relaxed);
            self.stats.cache_misses.fetch_add(misses, Ordering::Relaxed);
        }

        if !new_blocks.is_empty() {
            let _handles = self.spawn_missing_blocks(
                &runtime, &store, &semaphore, None, &path, new_blocks, senders,
            );
        }

        if !waiters.is_empty() {
            let fetched = runtime.block_on(async move {
                let mut out = Vec::with_capacity(waiters.len());
                for (b, mut rx) in waiters {
                    loop {
                        if let Some(res) = rx.borrow_and_update().clone() {
                            match res {
                                Ok(blk) => {
                                    out.push((b, blk));
                                    break;
                                }
                                Err(msg) => {
                                    if let Some(rest) =
                                        msg.strip_prefix("corrupt compressed block ")
                                    {
                                        let idx = rest
                                            .split_whitespace()
                                            .next()
                                            .and_then(|s| s.parse::<usize>().ok())
                                            .unwrap_or(b as usize);
                                        return Err(TokpackError::CorruptBlock(idx));
                                    }
                                    return Err(io_other(msg));
                                }
                            }
                        }
                        if rx.changed().await.is_err() {
                            return Err(io_other(format!(
                                "in-flight fetch channel closed for block {b}"
                            )));
                        }
                    }
                }
                Ok::<_, TokpackError>(out)
            })?;
            for (b, blk) in fetched {
                blocks.insert(b, blk);
            }
        }

        Ok(blocks)
    }

    fn collect_prefetch_handles(
        &self,
        ranges: &[(u64, u64)],
        reserve_demand_permit: bool,
    ) -> Result<(Arc<Runtime>, Vec<PrefetchHandle>), TokpackError> {
        let (runtime, store, semaphore, prefetch_semaphore, path) = self.runtime_and_store()?;
        if self.config.cache_blocks == 0 || ranges.is_empty() {
            return Ok((runtime, Vec::new()));
        }
        let header = self.decoder.header();
        let bt = u64::from(header.block_tokens);
        let mut needed: HashSet<u64> = HashSet::new();

        for &(start, end) in ranges {
            if start >= end || start >= header.total_tokens {
                continue;
            }
            let clamped_end = end.min(header.total_tokens);
            let b0 = start / bt;
            let b1 = (clamped_end - 1) / bt;
            for b in b0..=b1 {
                needed.insert(b);
            }
        }
        if needed.is_empty() {
            return Ok((runtime, Vec::new()));
        }

        let mut new_blocks = Vec::new();
        let mut senders = HashMap::new();
        {
            let mut cache = self.lock_or_try_after_fork(&self.cache, "cache")?;
            cache.reset_if_forked();
            let mut in_flight = self.lock_or_try_after_fork(&self.in_flight, "in_flight")?;
            let budget = self.config.cache_blocks.saturating_sub(in_flight.len());
            if budget == 0 {
                return Ok((runtime, Vec::new()));
            }
            let mut candidates: Vec<u64> = needed
                .into_iter()
                .filter(|b| !cache.entries.contains_key(b) && !in_flight.contains_key(b))
                .collect();
            candidates.sort_unstable();
            candidates.truncate(budget);
            for b in candidates {
                let (tx, rx) = watch::channel(None);
                in_flight.insert(b, rx);
                senders.insert(b, tx);
                new_blocks.push(b);
            }
        }
        if new_blocks.is_empty() {
            return Ok((runtime, Vec::new()));
        }
        let prefetch_sem = if reserve_demand_permit {
            Some(&prefetch_semaphore)
        } else {
            None
        };
        let handles = self.spawn_missing_blocks(
            &runtime,
            &store,
            &semaphore,
            prefetch_sem,
            &path,
            new_blocks,
            senders,
        );
        Ok((runtime, handles))
    }

    /// Schedules non-blocking background prefetch+decode tasks for missing blocks
    /// covering the given half-open `[start_tok, end_tok)` ranges and returns immediately.
    /// The number of newly scheduled blocks is capped to keep transient memory bounded
    /// by `cache_blocks`.
    pub fn prefetch_ranges_async(&self, ranges: &[(u64, u64)]) -> Result<(), TokpackError> {
        let (_runtime, _handles) = self.collect_prefetch_handles(ranges, true)?;
        Ok(())
    }

    /// Concurrently prefetches and decodes missing blocks covering the given
    /// half-open `[start_tok, end_tok)` token ranges into the bounded LRU cache,
    /// waiting for the scheduled tasks to finish.
    pub fn prefetch_ranges(&self, ranges: &[(u64, u64)]) -> Result<(), TokpackError> {
        let (runtime, handles) = self.collect_prefetch_handles(ranges, false)?;
        if handles.is_empty() {
            return Ok(());
        }
        runtime.block_on(async move {
            for handle in handles {
                handle.await.map_err(|e| io_other(e.to_string()))??;
            }
            Ok::<_, TokpackError>(())
        })
    }

    pub fn read_range_u16(
        &self,
        start: u64,
        len: usize,
        out: &mut Vec<u16>,
    ) -> Result<(), TokpackError> {
        let header = self.decoder.header();
        if header.dtype != Dtype::U16 {
            return Err(TokpackError::CorruptHeader(format!(
                "dtype mismatch: shard has {:?}, requested U16",
                header.dtype
            )));
        }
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
        let bt = u64::from(header.block_tokens);
        let b0 = start / bt;
        let b1 = (end - 1) / bt;
        let blocks = self.load_blocks(b0, b1)?;
        out.reserve(len);
        for b in b0..=b1 {
            let blk = blocks
                .get(&b)
                .ok_or(TokpackError::CorruptBlock(b as usize))?;
            let DecodedBlock::U16(vals) = blk.as_ref() else {
                return Err(TokpackError::CorruptBlock(b as usize));
            };
            let blk_start = b * bt;
            let s = if b == b0 {
                (start - blk_start) as usize
            } else {
                0
            };
            let e = if b == b1 {
                (end - blk_start) as usize
            } else {
                blk.len()
            };
            out.extend_from_slice(&vals[s..e]);
        }
        Ok(())
    }

    pub fn read_range_u32(
        &self,
        start: u64,
        len: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), TokpackError> {
        let header = self.decoder.header();
        if header.dtype != Dtype::U32 {
            return Err(TokpackError::CorruptHeader(format!(
                "dtype mismatch: shard has {:?}, requested U32",
                header.dtype
            )));
        }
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
        let bt = u64::from(header.block_tokens);
        let b0 = start / bt;
        let b1 = (end - 1) / bt;
        let blocks = self.load_blocks(b0, b1)?;
        out.reserve(len);
        for b in b0..=b1 {
            let blk = blocks
                .get(&b)
                .ok_or(TokpackError::CorruptBlock(b as usize))?;
            let DecodedBlock::U32(vals) = blk.as_ref() else {
                return Err(TokpackError::CorruptBlock(b as usize));
            };
            let blk_start = b * bt;
            let s = if b == b0 {
                (start - blk_start) as usize
            } else {
                0
            };
            let e = if b == b1 {
                (end - blk_start) as usize
            } else {
                blk.len()
            };
            out.extend_from_slice(&vals[s..e]);
        }
        Ok(())
    }

    pub fn read_range_bytes(&self, start: u64, len: usize) -> Result<Vec<u8>, TokpackError> {
        match self.decoder.header().dtype {
            Dtype::U16 => {
                let mut toks = Vec::new();
                self.read_range_u16(start, len, &mut toks)?;
                let mut bytes = Vec::with_capacity(toks.len() * 2);
                for t in toks {
                    bytes.extend_from_slice(&t.to_le_bytes());
                }
                Ok(bytes)
            }
            Dtype::U32 => {
                let mut toks = Vec::new();
                self.read_range_u32(start, len, &mut toks)?;
                let mut bytes = Vec::with_capacity(toks.len() * 4);
                for t in toks {
                    bytes.extend_from_slice(&t.to_le_bytes());
                }
                Ok(bytes)
            }
        }
    }

    pub fn read_doc_u16(&self, doc_idx: usize, out: &mut Vec<u16>) -> Result<(), TokpackError> {
        let (start, end) = self.decoder.doc_range(doc_idx)?;
        let len = usize::try_from(end - start).map_err(|_| TokpackError::OutOfBounds {
            requested: end - start,
            total: usize::MAX as u64,
        })?;
        self.read_range_u16(start, len, out)
    }

    pub fn read_doc_u32(&self, doc_idx: usize, out: &mut Vec<u32>) -> Result<(), TokpackError> {
        let (start, end) = self.decoder.doc_range(doc_idx)?;
        let len = usize::try_from(end - start).map_err(|_| TokpackError::OutOfBounds {
            requested: end - start,
            total: usize::MAX as u64,
        })?;
        self.read_range_u32(start, len, out)
    }

    pub fn read_doc_bytes(&self, doc_idx: usize) -> Result<Vec<u8>, TokpackError> {
        let (start, end) = self.decoder.doc_range(doc_idx)?;
        let len = usize::try_from(end - start).map_err(|_| TokpackError::OutOfBounds {
            requested: end - start,
            total: usize::MAX as u64,
        })?;
        self.read_range_bytes(start, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{write_u32_file_with_codec, write_u32_file_with_codec_and_docs};
    use crate::CodecId;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::thread;

    type RequestLog = Arc<Mutex<Vec<(String, Option<String>)>>>;

    struct TestHttpServer {
        addr: String,
        requests: RequestLog,
        etag: Arc<Mutex<Option<String>>>,
        get_delay: Arc<Mutex<Duration>>,
        max_active_gets: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl TestHttpServer {
        fn start(data: Arc<Mutex<Vec<u8>>>, initial_etag: &str) -> Self {
            Self::start_with_options(data, Some(initial_etag.to_string()), Duration::ZERO)
        }

        fn start_with_options(
            data: Arc<Mutex<Vec<u8>>>,
            initial_etag: Option<String>,
            delay: Duration,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
            listener
                .set_nonblocking(true)
                .expect("set nonblocking listener");
            let port = listener.local_addr().expect("local_addr").port();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let etag = Arc::new(Mutex::new(initial_etag));
            let get_delay = Arc::new(Mutex::new(delay));
            let active_gets = Arc::new(AtomicUsize::new(0));
            let max_active_gets = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));

            let req_clone = requests.clone();
            let etag_clone = etag.clone();
            let delay_clone = get_delay.clone();
            let active_clone = active_gets.clone();
            let max_active_clone = max_active_gets.clone();
            let shut_clone = shutdown.clone();

            let handle = thread::spawn(move || {
                while !shut_clone.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let req_c = req_clone.clone();
                            let etag_c = etag_clone.clone();
                            let delay_c = delay_clone.clone();
                            let active_c = active_clone.clone();
                            let max_active_c = max_active_clone.clone();
                            let data_c = data.clone();
                            thread::spawn(move || {
                                let mut reader = BufReader::new(stream.try_clone().unwrap());
                                loop {
                                    let mut req_line = String::new();
                                    match reader.read_line(&mut req_line) {
                                        Ok(0) | Err(_) => break,
                                        Ok(_) => {}
                                    }
                                    let mut parts = req_line.split_whitespace();
                                    let method = parts.next().unwrap_or("").to_string();
                                    if method.is_empty() {
                                        break;
                                    }
                                    let mut range_hdr: Option<String> = None;
                                    let mut if_match: Option<String> = None;
                                    loop {
                                        let mut line = String::new();
                                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                            break;
                                        }
                                        let trimmed = line.trim();
                                        if trimmed.is_empty() {
                                            break;
                                        }
                                        if let Some((k, v)) = trimmed.split_once(':') {
                                            let kl = k.trim().to_ascii_lowercase();
                                            let vv = v.trim().to_string();
                                            if kl == "range" {
                                                range_hdr = Some(vv);
                                            } else if kl == "if-match" {
                                                if_match = Some(vv);
                                            }
                                        }
                                    }
                                    req_c
                                        .lock()
                                        .unwrap()
                                        .push((method.clone(), range_hdr.clone()));
                                    let cur_etag = etag_c.lock().unwrap().clone();
                                    let payload = data_c.lock().unwrap().clone();
                                    let total = payload.len();

                                    if let Some(im) = if_match {
                                        if cur_etag.as_deref() != Some(im.as_str()) {
                                            let resp = "HTTP/1.1 412 Precondition Failed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                                            let _ = stream.write_all(resp.as_bytes());
                                            break;
                                        }
                                    }

                                    let etag_line = cur_etag
                                        .as_deref()
                                        .map(|e| format!("ETag: {e}\r\n"))
                                        .unwrap_or_default();

                                    if method == "HEAD" {
                                        let resp = format!(
                                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\n{etag_line}Accept-Ranges: bytes\r\n\r\n"
                                        );
                                        if stream.write_all(resp.as_bytes()).is_err() {
                                            break;
                                        }
                                        continue;
                                    }

                                    let cur = active_c.fetch_add(1, Ordering::SeqCst) + 1;
                                    max_active_c.fetch_max(cur, Ordering::SeqCst);
                                    let delay = *delay_c.lock().unwrap();
                                    if !delay.is_zero() {
                                        thread::sleep(delay);
                                    }
                                    active_c.fetch_sub(1, Ordering::SeqCst);

                                    let res = (|| -> bool {
                                        if let Some(rh) = range_hdr {
                                            if let Some(spec) = rh.strip_prefix("bytes=") {
                                                let (s, e) = spec.split_once('-').unwrap();
                                                let start: usize = s.parse().unwrap();
                                                let end_incl: usize = if e.is_empty() {
                                                    total - 1
                                                } else {
                                                    e.parse::<usize>().unwrap().min(total - 1)
                                                };
                                                let slice = &payload[start..=end_incl];
                                                let hdr = format!(
                                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end_incl}/{total}\r\nContent-Length: {}\r\n{etag_line}Accept-Ranges: bytes\r\n\r\n",
                                                    slice.len()
                                                );
                                                return stream.write_all(hdr.as_bytes()).is_ok()
                                                    && stream.write_all(slice).is_ok();
                                            }
                                        }

                                        let hdr = format!(
                                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\n{etag_line}\r\n"
                                        );
                                        stream.write_all(hdr.as_bytes()).is_ok()
                                            && stream.write_all(&payload).is_ok()
                                    })();
                                    if !res {
                                        break;
                                    }
                                }
                            });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr: format!("http://127.0.0.1:{port}"),
                requests,
                etag,
                get_delay,
                max_active_gets,
                shutdown,
                handle: Some(handle),
            }
        }

        fn max_active_gets(&self) -> usize {
            self.max_active_gets.load(Ordering::SeqCst)
        }

        fn reset_max_active_gets(&self) {
            self.max_active_gets.store(0, Ordering::SeqCst);
        }

        fn request_count(&self) -> usize {
            self.requests.lock().unwrap().len()
        }

        fn set_etag(&self, new_etag: &str) {
            *self.etag.lock().unwrap() = Some(new_etag.to_string());
        }

        fn clear_etag(&self) {
            *self.etag.lock().unwrap() = None;
        }

        fn set_get_delay(&self, delay: Duration) {
            *self.get_delay.lock().unwrap() = delay;
        }
    }

    impl Drop for TestHttpServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn make_u32_tokens(n: usize) -> Vec<u32> {
        let mut state = 0x1234_5678_9abc_def0u64;
        (0..n)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let val = ((state >> 33) % 100_000) as u32;
                if i < 64 {
                    70_000 + (i as u32)
                } else {
                    val
                }
            })
            .collect()
    }

    fn write_temp_tpk(
        tokens: &[u32],
        block_tokens: u32,
        docs: Option<&[u32]>,
    ) -> (std::path::PathBuf, Vec<u8>) {
        let mut path = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!("tokpack_remote_test_{pid}_{nanos}.tpk"));
        match docs {
            Some(d) => write_u32_file_with_codec_and_docs(
                &path,
                tokens,
                131_072,
                block_tokens,
                CodecId::RansOrder0,
                d,
            )
            .expect("write tpk with docs"),
            None => {
                write_u32_file_with_codec(&path, tokens, 131_072, block_tokens, CodecId::RansOrder0)
                    .expect("write tpk")
            }
        };
        let mut bytes = Vec::new();
        std::fs::File::open(&path)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        (path, bytes)
    }

    #[test]
    fn test_remote_three_request_open_coalesce_and_cache() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(200_000);
        let (path, bytes) = write_temp_tpk(&tokens, 1024, None);
        assert!(bytes.len() as u64 > INITIAL_TAIL_BYTES);

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"v1\"");
        let url = format!("{}/shard.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 16,
                max_retries: 1,
                ..Default::default()
            },
        )
        .expect("open remote shard");

        assert_eq!(srv.request_count(), 3, "expected exact 3-request open");
        assert_eq!(shard.stats().requests, 3);
        assert_eq!(shard.etag(), Some("\"v1\""));

        // Coalesced read across 4 contiguous blocks: 1 request.
        let s0 = shard.stats();
        let mut out = Vec::new();
        shard.read_range_u32(2500, 3200, &mut out).unwrap();
        let s1 = shard.stats();
        assert_eq!(out, tokens[2500..5700]);
        assert_eq!(s1.requests - s0.requests, 1);
        assert_eq!(s1.blocks_decoded - s0.blocks_decoded, 4);
        assert_eq!(s1.cache_misses - s0.cache_misses, 4);

        // Repeat read hits LRU cache with 0 requests.
        shard.read_range_u32(2600, 2000, &mut out).unwrap();
        let s2 = shard.stats();
        assert_eq!(out, tokens[2600..4600]);
        assert_eq!(s2.requests - s1.requests, 0);
        assert_eq!(s2.cache_hits - s1.cache_hits, 3);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_etag_mismatch_rejected() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(20_000);
        let (path, bytes) = write_temp_tpk(&tokens, 1024, None);

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"v1\"");
        let url = format!("{}/etag.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 0,
                max_retries: 0,
                ..Default::default()
            },
        )
        .expect("open");
        srv.set_etag("\"v2\"");

        let mut out = Vec::new();
        let err = shard.read_range_u32(0, 1024, &mut out).unwrap_err();
        assert!(
            err.to_string().contains("Precondition") || err.to_string().contains("ETag"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_corrupt_block_crc_rejected() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(200_000);
        let (path, mut bytes) = write_temp_tpk(&tokens, 1024, None);
        let reader = crate::reader::TpkReader::open(&path).unwrap();
        let footer_start = bytes.len() - 8;
        let _ = reader;
        // Corrupt a byte well inside the compressed block payload (after header+model, before footer).
        let mid = bytes.len() / 2;
        assert!(mid < footer_start);
        bytes[mid] ^= 0xFF;

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"v1\"");
        let url = format!("{}/corrupt.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 0,
                max_retries: 0,
                ..Default::default()
            },
        )
        .expect("open still succeeds before reading corrupted block");

        let mut out = Vec::new();
        let err = shard.read_range_u32(0, 200_000, &mut out).unwrap_err();
        assert!(
            matches!(err, TokpackError::CorruptBlock(_)),
            "expected CorruptBlock, got {err:?}"
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_doc1_and_concurrent_prefetch() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(30_000);
        let docs = [5000u32, 7500, 10_000, 7500];
        let (path, bytes) = write_temp_tpk(&tokens, 1024, Some(&docs));

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"v1\"");
        let url = format!("{}/docs.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 64,
                max_concurrency: 4,
                ..Default::default()
            },
        )
        .expect("open docs shard");

        assert_eq!(shard.doc_count(), Some(4));
        assert_eq!(shard.doc_range(1).unwrap(), (5000, 12_500));

        // Prefetch non-contiguous ranges concurrently.
        let s0 = shard.stats();
        shard
            .prefetch_ranges(&[(0, 2048), (10_000, 12_500), (25_000, 28_000)])
            .unwrap();
        let s1 = shard.stats();
        assert!(s1.requests > s0.requests);
        assert!(s1.blocks_decoded > s0.blocks_decoded);

        // Reading doc 0 (if fully prefetched) or prefetched range hits cache with 0 requests.
        let mut out = Vec::new();
        shard.read_range_u32(10_000, 2500, &mut out).unwrap();
        let s2 = shard.stats();
        assert_eq!(out, tokens[10_000..12_500]);
        assert_eq!(s2.requests, s1.requests);

        // Full DOC1 read matches exact tokens.
        shard.read_doc_u32(2, &mut out).unwrap();
        assert_eq!(out, tokens[12_500..22_500]);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_file_scheme() {
        let tokens = make_u32_tokens(8192);
        let docs = [4096u32, 4096];
        let (path, _) = write_temp_tpk(&tokens, 1024, Some(&docs));
        let url = Url::from_file_path(&path).unwrap().to_string();
        let shard = RemoteTpkShard::open(&url, RemoteConfig::default()).expect("open file://");
        assert_eq!(shard.doc_count(), Some(2));
        let mut out = Vec::new();
        shard.read_doc_u32(1, &mut out).unwrap();
        assert_eq!(out, tokens[4096..8192]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_doc1_three_request_open() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(200_000);
        let docs = [50_000u32, 50_000, 50_000, 50_000];
        let (path, bytes) = write_temp_tpk(&tokens, 1024, Some(&docs));
        assert!(bytes.len() as u64 > INITIAL_TAIL_BYTES);

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"doc1-v1\"");
        let url = format!("{}/doc1_3req.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 16,
                max_retries: 0,
                ..Default::default()
            },
        )
        .expect("open DOC1 shard");

        assert_eq!(
            srv.request_count(),
            3,
            "expected exact 3-request open for DOC1"
        );
        assert_eq!(shard.stats().requests, 3);
        assert_eq!(shard.doc_count(), Some(4));

        let mut out = Vec::new();
        shard.read_doc_u32(1, &mut out).unwrap();
        assert_eq!(out, tokens[50_000..100_000]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_missing_etag_fails_closed() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(20_000);
        let (path, bytes) = write_temp_tpk(&tokens, 1024, None);

        let srv = TestHttpServer::start_with_options(
            Arc::new(Mutex::new(bytes)),
            Some("W/\"weak-v1\"".to_string()),
            Duration::ZERO,
        );
        let url = format!("{}/missing_etag.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 0,
                max_retries: 0,
                verify_etag: true,
                ..Default::default()
            },
        )
        .expect("open");

        // Remove ETag from subsequent responses; weak ETag skips If-Match,
        // so server returns 206 without ETag and client must fail closed.
        srv.clear_etag();
        let mut out = Vec::new();
        let err = shard.read_range_u32(0, 1024, &mut out).unwrap_err();
        assert!(
            err.to_string().contains("omitted ETag"),
            "expected omitted ETag error, got: {err}"
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_prefetch_async_dedup_and_bounded_cache() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(40_000);
        let (path, bytes) = write_temp_tpk(&tokens, 1024, None);

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"pf-v1\"");
        let url = format!("{}/prefetch_async.tpk", srv.addr);
        let cache_cap = 4usize;
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: cache_cap,
                max_concurrency: 4,
                max_retries: 0,
                ..Default::default()
            },
        )
        .expect("open");

        // Add latency on GETs so prefetch_ranges_async provably returns before fetch completes.
        srv.set_get_delay(Duration::from_millis(80));
        let reqs_before = shard.stats().requests;
        let t0 = std::time::Instant::now();
        shard
            .prefetch_ranges_async(&[(0, 2048)])
            .expect("prefetch_ranges_async");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "prefetch_ranges_async blocked for {elapsed:?}"
        );

        // Immediately reading the same range must await the in-flight task (no duplicate GET).
        let mut out = Vec::new();
        shard.read_range_u32(0, 2048, &mut out).unwrap();
        assert_eq!(out, tokens[0..2048]);
        assert_eq!(
            shard.stats().requests - reqs_before,
            1,
            "expected in-flight deduplication to issue only 1 GET"
        );

        // Prefetching more blocks than cache_blocks must strictly cap scheduled blocks to cache_blocks.
        srv.set_get_delay(Duration::ZERO);
        let decoded_before = shard.stats().blocks_decoded;
        shard
            .prefetch_ranges(&[(4096, 20_480)]) // 16 blocks > cache_cap (4)
            .expect("bounded prefetch");
        let newly_decoded = shard.stats().blocks_decoded - decoded_before;
        assert!(
            newly_decoded <= cache_cap as u64,
            "expected <= {cache_cap} decoded blocks, got {newly_decoded}"
        );
        let cache_len = shard.cache.lock().unwrap().entries.len();
        assert!(
            cache_len <= cache_cap,
            "expected cache len <= {cache_cap}, got {cache_len}"
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_remote_shard_wide_max_concurrency() {
        std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
        let tokens = make_u32_tokens(40_000);
        let (path, bytes) = write_temp_tpk(&tokens, 1024, None);

        let srv = TestHttpServer::start(Arc::new(Mutex::new(bytes)), "\"conc-v1\"");
        let url = format!("{}/conc.tpk", srv.addr);
        let shard = RemoteTpkShard::open(
            &url,
            RemoteConfig {
                cache_blocks: 32,
                max_concurrency: 2,
                max_retries: 0,
                ..Default::default()
            },
        )
        .expect("open");

        srv.reset_max_active_gets();
        srv.set_get_delay(Duration::from_millis(60));
        // Two overlapping prefetch_ranges_async calls with 4 non-contiguous blocks each.
        // Without a shard-wide semaphore, up to 8 requests could run concurrently.
        let r1 = [(0, 1024), (2048, 3072), (4096, 5120), (6144, 7168)];
        let r2 = [(8192, 9216), (10240, 11264), (12288, 13312), (14336, 15360)];
        shard.prefetch_ranges_async(&r1).expect("prefetch r1");
        shard.prefetch_ranges_async(&r2).expect("prefetch r2");

        // Wait for all 8 blocks to finish by reading them.
        let mut out = Vec::new();
        for &(s, e) in r1.iter().chain(r2.iter()) {
            shard.read_range_u32(s, (e - s) as usize, &mut out).unwrap();
            assert_eq!(out, tokens[s as usize..e as usize]);
        }

        let max_seen = srv.max_active_gets();
        assert!(
            max_seen <= 2,
            "expected at most 2 concurrent HTTP requests across overlapping prefetches, saw {max_seen}"
        );
        assert!(max_seen >= 1);

        let _ = std::fs::remove_file(path);
    }
}
