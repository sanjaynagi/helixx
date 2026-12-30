//! Cloud-native read-only object store backend for HTTP/HTTPS, S3 (`s3://`), and GCS (`gs://`).
//!
//! Features:
//! - Consolidated Zarr v2 `.zmetadata` loading (single GET on open) + lazy metadata cache.
//! - Coalesced HTTP `Range` requests (`get_partial_many`) for Zarr v3 sharded stores.
//! - Pooled keep-alive connections across `rayon` workers via `ureq` (`native-tls`).
//! - Bounded retry with exponential backoff on HTTP 429/5xx and transient transport errors.
//! - Zero-dependency pure-Rust AWS SigV4 signing (SHA-256 + HMAC-SHA256) when AWS credentials
//!   are set; unsigned requests work for public buckets; `AWS_ENDPOINT_URL` supports R2/MinIO.
//! - Optional bearer auth for GCS (`GOOGLE_OAUTH_ACCESS_TOKEN` / `GCS_BEARER_TOKEN`).
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use ureq::{
    Agent,
    config::Config,
    tls::{TlsConfig, TlsProvider},
};
use zarrs::storage::{
    MaybeBytes, MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey,
    byte_range::{ByteRange, ByteRangeIterator},
};

const MAX_RETRIES: usize = 4;
const COALESCE_GAP: u64 = 64 * 1024;
const MAX_RETRY_AFTER_SECS: u64 = 5;

#[derive(Debug, Clone)]
enum Auth {
    None,
    Bearer(String),
    SigV4 {
        access_key: String,
        secret_key: String,
        session_token: Option<String>,
        region: String,
    },
}

#[derive(Debug, Clone)]
struct Endpoint {
    base_url: String,
    host_header: String,
    base_path: String,
    auth: Auth,
}

#[derive(Debug, Clone)]
struct DiskCache {
    dir: PathBuf,
    refresh: bool,
}

impl DiskCache {
    fn from_env() -> Option<Self> {
        let dir = std::env::var_os("HELIXX_CACHE_DIR")?;
        if dir.is_empty() {
            return None;
        }
        let refresh = std::env::var("HELIXX_CACHE_REFRESH")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        Some(Self {
            dir: PathBuf::from(dir),
            refresh,
        })
    }

    fn path_for(&self, key: &str) -> PathBuf {
        let hex = hex_lower(&sha256(key.as_bytes()));
        self.dir.join(&hex[..2]).join(hex)
    }

    fn read(&self, key: &str, dst: &mut Vec<u8>) -> bool {
        if self.refresh {
            return false;
        }
        let path = self.path_for(key);
        if let Ok(bytes) = fs::read(&path) {
            dst.clear();
            dst.extend_from_slice(&bytes);
            return true;
        }
        false
    }

    fn write(&self, key: &str, bytes: &[u8]) {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let path = self.path_for(key);
        let Some(parent) = path.parent() else {
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            return;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(
            ".tmp.{}.{}.{}",
            std::process::id(),
            seq,
            path.file_name().and_then(|s| s.to_str()).unwrap_or("chunk")
        ));
        if fs::write(&tmp, bytes).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        } else {
            let _ = fs::remove_file(&tmp);
        }
    }
}

#[derive(Debug)]
pub(super) struct CloudStore {
    agent: Agent,
    endpoint: Endpoint,
    meta_cache: Mutex<HashMap<String, Option<Vec<u8>>>>,
    disk_cache: Option<DiskCache>,
    consolidated: bool,
}

pub(super) fn is_cloud_uri(s: &str) -> bool {
    s.starts_with("https://")
        || s.starts_with("http://")
        || s.starts_with("s3://")
        || s.starts_with("gs://")
}

fn split_scheme_authority_path(rest: &str) -> (&str, &str) {
    match rest.find('/') {
        Some(i) => (&rest[..i], rest[i + 1..].trim_end_matches('/')),
        None => (rest, ""),
    }
}

fn encode_uri_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn parse_endpoint(uri: &str) -> Result<Endpoint, StorageError> {
    if let Some(rest) = uri.strip_prefix("s3://") {
        let (bucket, prefix) = split_scheme_authority_path(rest);
        if bucket.is_empty() {
            return Err(StorageError::from("invalid s3:// URI: missing bucket"));
        }
        let region = std::env::var("AWS_REGION")
            .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
            .unwrap_or_else(|_| "us-east-1".to_owned());
        let custom_endpoint = std::env::var("AWS_ENDPOINT_URL").ok();
        let (base_url, host_header, base_path) = if let Some(ep) = custom_endpoint {
            let ep = ep.trim_end_matches('/');
            let after_scheme = ep.split_once("://").map(|(_, r)| r).unwrap_or(ep);
            let (host, ep_path) = split_scheme_authority_path(after_scheme);
            let path = match (ep_path.is_empty(), prefix.is_empty()) {
                (true, true) => format!("/{bucket}"),
                (true, false) => format!("/{bucket}/{prefix}"),
                (false, true) => format!("/{ep_path}/{bucket}"),
                (false, false) => format!("/{ep_path}/{bucket}/{prefix}"),
            };
            let scheme = ep.split_once("://").map(|(s, _)| s).unwrap_or("https");
            (format!("{scheme}://{host}{path}"), host.to_owned(), path)
        } else if bucket.contains('.') {
            let host = format!("s3.{region}.amazonaws.com");
            let path = if prefix.is_empty() {
                format!("/{bucket}")
            } else {
                format!("/{bucket}/{prefix}")
            };
            (format!("https://{host}{path}"), host, path)
        } else {
            let host = format!("{bucket}.s3.{region}.amazonaws.com");
            let path = if prefix.is_empty() {
                String::new()
            } else {
                format!("/{prefix}")
            };
            (format!("https://{host}{path}"), host, path)
        };
        let auth = match (
            std::env::var("AWS_ACCESS_KEY_ID").ok(),
            std::env::var("AWS_SECRET_ACCESS_KEY").ok(),
        ) {
            (Some(access_key), Some(secret_key))
                if !access_key.is_empty() && !secret_key.is_empty() =>
            {
                Auth::SigV4 {
                    access_key,
                    secret_key,
                    session_token: std::env::var("AWS_SESSION_TOKEN")
                        .ok()
                        .filter(|s| !s.is_empty()),
                    region,
                }
            }
            _ => Auth::None,
        };
        Ok(Endpoint {
            base_url,
            host_header,
            base_path,
            auth,
        })
    } else if let Some(rest) = uri.strip_prefix("gs://") {
        let (bucket, prefix) = split_scheme_authority_path(rest);
        if bucket.is_empty() {
            return Err(StorageError::from("invalid gs:// URI: missing bucket"));
        }
        let host = "storage.googleapis.com".to_owned();
        let path = if prefix.is_empty() {
            format!("/{bucket}")
        } else {
            format!("/{bucket}/{prefix}")
        };
        let token = std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN")
            .or_else(|_| std::env::var("GCS_BEARER_TOKEN"))
            .ok()
            .filter(|s| !s.is_empty());
        let auth = token.map_or(Auth::None, Auth::Bearer);
        Ok(Endpoint {
            base_url: format!("https://{host}{path}"),
            host_header: host,
            base_path: path,
            auth,
        })
    } else if uri.starts_with("https://") || uri.starts_with("http://") {
        let trimmed = uri.trim_end_matches('/');
        let (scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| StorageError::from("invalid HTTP URI"))?;
        let (host, path) = split_scheme_authority_path(rest);
        if host.is_empty() {
            return Err(StorageError::from("invalid HTTP URI: missing host"));
        }
        let base_path = if path.is_empty() {
            String::new()
        } else {
            format!("/{path}")
        };
        Ok(Endpoint {
            base_url: format!("{scheme}://{host}{base_path}"),
            host_header: host.to_owned(),
            base_path,
            auth: Auth::None,
        })
    } else {
        Err(StorageError::from(format!("unsupported cloud URI: {uri}")))
    }
}

fn is_metadata_key(key: &str) -> bool {
    let k = key.trim_start_matches('/');
    matches!(
        k,
        ".zarray" | ".zgroup" | ".zattrs" | ".zmetadata" | "zarr.json"
    ) || k.ends_with("/.zarray")
        || k.ends_with("/.zgroup")
        || k.ends_with("/.zattrs")
        || k.ends_with("/zarr.json")
}

fn retry_delay(attempt: usize, retry_after: Option<&str>) -> Duration {
    if let Some(secs) = retry_after.and_then(|s| s.trim().parse::<u64>().ok()) {
        return Duration::from_secs(secs.min(MAX_RETRY_AFTER_SECS));
    }
    Duration::from_millis(100u64 << attempt.min(4))
}

impl CloudStore {
    pub(super) fn open(uri: &str) -> Result<Self, StorageError> {
        let endpoint = parse_endpoint(uri)?;
        let config = Config::builder()
            .http_status_as_error(false)
            .max_idle_connections(64)
            .max_idle_connections_per_host(32)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .tls_config(
                TlsConfig::builder()
                    .provider(TlsProvider::NativeTls)
                    .build(),
            )
            .build();
        let agent = config.new_agent();
        let mut store = Self {
            agent,
            endpoint,
            meta_cache: Mutex::new(HashMap::new()),
            disk_cache: DiskCache::from_env(),
            consolidated: false,
        };
        // Load Zarr v2 consolidated metadata in a single round-trip when available.
        if let Some(bytes) = store.fetch_key(".zmetadata", None)?
            && let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes)
            && let Some(meta_map) = json.get("metadata").and_then(|m| m.as_object())
        {
            let mut cache = store.meta_cache.lock().unwrap();
            for (k, v) in meta_map {
                if let Ok(encoded) = serde_json::to_vec(v) {
                    cache.insert(k.trim_start_matches('/').to_owned(), Some(encoded));
                }
            }
            cache.insert(".zmetadata".to_owned(), Some(bytes));
            store.consolidated = true;
        }
        Ok(store)
    }

    pub(super) fn has_consolidated_metadata(&self) -> bool {
        self.consolidated
    }

    pub(super) fn exists(&self, name: &str) -> Result<bool, StorageError> {
        for meta in [".zarray", "zarr.json"] {
            let rel = format!("{name}/{meta}");
            if let Some(cached) = self.meta_cache.lock().unwrap().get(&rel) {
                if cached.is_some() {
                    return Ok(true);
                }
                continue;
            }
            // If consolidated metadata is loaded, absent keys definitely don't exist.
            if self.consolidated && meta == ".zarray" {
                continue;
            }
            if self.head_exists(&rel)? {
                return Ok(true);
            }
            self.meta_cache.lock().unwrap().insert(rel, None);
        }
        Ok(false)
    }

    fn url_and_canonical_path(&self, rel_key: &str) -> (String, String) {
        let clean = rel_key.trim_start_matches('/');
        let encoded = encode_uri_path(clean);
        let url = format!("{}/{}", self.endpoint.base_url, encoded);
        let canonical = format!("{}/{}", encode_uri_path(&self.endpoint.base_path), encoded);
        (url, canonical)
    }

    fn apply_auth(
        &self,
        method: &str,
        canonical_path: &str,
        mut headers: Vec<(&'static str, String)>,
    ) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> =
            headers.drain(..).map(|(k, v)| (k.to_owned(), v)).collect();
        match &self.endpoint.auth {
            Auth::None => {}
            Auth::Bearer(tok) => {
                out.push(("Authorization".to_owned(), format!("Bearer {tok}")));
            }
            Auth::SigV4 {
                access_key,
                secret_key,
                session_token,
                region,
            } => {
                let signed = sign_sigv4(
                    method,
                    &self.endpoint.host_header,
                    canonical_path,
                    region,
                    access_key,
                    secret_key,
                    session_token.as_deref(),
                    SystemTime::now(),
                );
                out.extend(signed);
            }
        }
        out
    }

    fn send_with_retry(
        &self,
        method: &str,
        rel_key: &str,
        range_header: Option<String>,
    ) -> Result<ureq::http::Response<ureq::Body>, StorageError> {
        let (url, canonical) = self.url_and_canonical_path(rel_key);
        let mut last_err = String::new();
        for attempt in 0..MAX_RETRIES {
            let mut extra = Vec::new();
            if let Some(ref r) = range_header {
                extra.push(("Range", r.clone()));
            }
            let headers = self.apply_auth(method, &canonical, extra);
            let res = match method {
                "HEAD" => {
                    let mut req = self.agent.head(&url);
                    for (k, v) in &headers {
                        req = req.header(k.as_str(), v.as_str());
                    }
                    req.call()
                }
                _ => {
                    let mut req = self.agent.get(&url);
                    for (k, v) in &headers {
                        req = req.header(k.as_str(), v.as_str());
                    }
                    req.call()
                }
            };
            match res {
                Ok(resp) => {
                    let code = resp.status().as_u16();
                    if matches!(code, 429 | 500 | 502 | 503 | 504) && attempt + 1 < MAX_RETRIES {
                        let ra = resp
                            .headers()
                            .get("retry-after")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_owned);
                        thread::sleep(retry_delay(attempt, ra.as_deref()));
                        continue;
                    }
                    return Ok(resp);
                }
                Err(e) => {
                    last_err = e.to_string();
                    if attempt + 1 < MAX_RETRIES {
                        thread::sleep(retry_delay(attempt, None));
                        continue;
                    }
                }
            }
        }
        Err(StorageError::from(format!(
            "cloud request failed for {url}: {last_err}"
        )))
    }

    fn head_exists(&self, rel_key: &str) -> Result<bool, StorageError> {
        Ok(self.head_size(rel_key)?.is_some())
    }

    fn head_size(&self, rel_key: &str) -> Result<Option<Option<u64>>, StorageError> {
        let resp = self.send_with_retry("HEAD", rel_key, None)?;
        let code = resp.status().as_u16();
        if code == 404 {
            return Ok(None);
        }
        if !(200..300).contains(&code) {
            return Err(StorageError::from(format!(
                "cloud HEAD {rel_key} returned HTTP {code}"
            )));
        }
        let len = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());
        Ok(Some(len))
    }

    fn fetch_into(
        &self,
        rel_key: &str,
        range_header: Option<String>,
        dst: &mut Vec<u8>,
    ) -> Result<Option<u16>, StorageError> {
        let resp = self.send_with_retry("GET", rel_key, range_header)?;
        let code = resp.status().as_u16();
        if code == 404 {
            return Ok(None);
        }
        if !matches!(code, 200 | 206) {
            return Err(StorageError::from(format!(
                "cloud GET {rel_key} returned HTTP {code}"
            )));
        }
        dst.clear();
        let mut reader = resp.into_body().into_reader();
        reader
            .read_to_end(dst)
            .map_err(|e| StorageError::from(e.to_string()))?;
        super::local::record(dst.len());
        Ok(Some(code))
    }

    fn fetch_key(
        &self,
        rel_key: &str,
        range_header: Option<String>,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        let mut buf = Vec::new();
        Ok(self
            .fetch_into(rel_key, range_header, &mut buf)?
            .map(|_| buf))
    }

    fn cache_key(&self, rel: &str, range_header: Option<&str>) -> String {
        match range_header {
            Some(r) => format!(
                "{}/{}|{}|{}",
                self.endpoint.base_url, self.endpoint.base_path, rel, r
            ),
            None => format!(
                "{}/{}|{}",
                self.endpoint.base_url, self.endpoint.base_path, rel
            ),
        }
    }

    pub(super) fn read_into(
        &self,
        key: &StoreKey,
        dst: &mut Vec<u8>,
    ) -> Result<bool, StorageError> {
        let rel = key.as_str().trim_start_matches('/');
        if is_metadata_key(rel) {
            if let Some(cached) = self.meta_cache.lock().unwrap().get(rel) {
                return match cached {
                    Some(bytes) => {
                        dst.clear();
                        dst.extend_from_slice(bytes);
                        Ok(true)
                    }
                    None => Ok(false),
                };
            }
            let found = self.fetch_into(rel, None, dst)?.is_some();
            self.meta_cache
                .lock()
                .unwrap()
                .insert(rel.to_owned(), found.then(|| dst.clone()));
            return Ok(found);
        }
        if let Some(dc) = &self.disk_cache {
            let ck = self.cache_key(rel, None);
            if dc.read(&ck, dst) {
                return Ok(true);
            }
            let found = self.fetch_into(rel, None, dst)?.is_some();
            if found {
                dc.write(&ck, dst);
            }
            return Ok(found);
        }
        Ok(self.fetch_into(rel, None, dst)?.is_some())
    }
}

impl ReadableStorageTraits for CloudStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let mut buf = Vec::new();
        if self.read_into(key, &mut buf)? {
            Ok(Some(buf.into()))
        } else {
            Ok(None)
        }
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let rel = key.as_str().trim_start_matches('/');
        let requested: Vec<ByteRange> = ranges.collect();
        if requested.is_empty() {
            return Ok(Some(Box::new(std::iter::empty())));
        }
        // Resolve Suffix ranges (used by Zarr v3 shard index footers) via HEAD.
        let need_size = requested.iter().any(|r| matches!(r, ByteRange::Suffix(_)));
        let total_size = if need_size {
            match self.head_size(rel)? {
                Some(Some(s)) => Some(s),
                Some(None) => {
                    return Err(StorageError::from(format!(
                        "cloud HEAD {rel} missing Content-Length required for suffix range"
                    )));
                }
                None => return Ok(None),
            }
        } else {
            None
        };

        #[derive(Clone, Copy)]
        struct Span {
            idx: usize,
            start: u64,
            end: Option<u64>,
        }
        impl Span {
            fn header(self) -> Option<String> {
                match self.end {
                    Some(e) if e > self.start => Some(format!("bytes={}-{}", self.start, e - 1)),
                    Some(_) => None,
                    None => Some(format!("bytes={}-", self.start)),
                }
            }
            fn expected_len(self) -> Option<u64> {
                self.end.map(|e| e.saturating_sub(self.start))
            }
            fn slice_from<'a>(
                self,
                buf: &'a [u8],
                base: u64,
                err: &'static str,
            ) -> Result<&'a [u8], StorageError> {
                let s = self.start.saturating_sub(base) as usize;
                let e = match self.end {
                    Some(end) => end.saturating_sub(base) as usize,
                    None => buf.len(),
                };
                if s > buf.len() || e > buf.len() || e < s {
                    return Err(StorageError::from(err));
                }
                Ok(&buf[s..e])
            }
        }

        let mut resolved: Vec<Span> = Vec::with_capacity(requested.len());
        for (idx, r) in requested.iter().enumerate() {
            let (start, end) = match *r {
                ByteRange::FromStart(start, Some(len)) => (start, Some(start.saturating_add(len))),
                ByteRange::FromStart(start, None) => (start, None),
                ByteRange::Suffix(len) => {
                    let size = total_size.unwrap_or(0);
                    (size.saturating_sub(len), Some(size))
                }
            };
            resolved.push(Span { idx, start, end });
        }

        let fetch_cached_range = |rel: &str,
                                  header: String,
                                  expected_len: Option<u64>,
                                  is_coalesced: bool,
                                  buf: &mut Vec<u8>|
         -> Result<Option<u16>, StorageError> {
            if let Some(dc) = &self.disk_cache {
                let ck = self.cache_key(rel, Some(&header));
                if dc.read(&ck, buf) {
                    if !is_coalesced
                        && let Some(want) = expected_len
                        && (buf.len() as u64) != want
                    {
                        return Err(StorageError::from(
                            "cached cloud partial range length mismatch",
                        ));
                    }
                    return Ok(Some(206));
                }
                let Some(c) = self.fetch_into(rel, Some(header), buf)? else {
                    return Ok(None);
                };
                if c == 206 {
                    if !is_coalesced
                        && let Some(want) = expected_len
                        && (buf.len() as u64) != want
                    {
                        return Err(StorageError::from("cloud partial range length mismatch"));
                    }
                    dc.write(&ck, buf);
                }
                Ok(Some(c))
            } else {
                let Some(c) = self.fetch_into(rel, Some(header), buf)? else {
                    return Ok(None);
                };
                if c == 206
                    && !is_coalesced
                    && let Some(want) = expected_len
                    && (buf.len() as u64) != want
                {
                    return Err(StorageError::from("cloud partial range length mismatch"));
                }
                Ok(Some(c))
            }
        };

        // Fast path for a single bounded/unbounded range.
        if resolved.len() == 1 {
            let span = resolved[0];
            let Some(header) = span.header() else {
                return Ok(Some(Box::new(std::iter::once(Ok(Vec::new().into())))));
            };
            let mut buf = Vec::new();
            let Some(code) = fetch_cached_range(rel, header, span.expected_len(), false, &mut buf)?
            else {
                return Ok(None);
            };
            let slice = if code == 200 {
                span.slice_from(&buf, 0, "cloud range out of bounds")?
                    .to_vec()
            } else {
                buf
            };
            return Ok(Some(Box::new(std::iter::once(Ok(slice.into())))));
        }

        // Zero-length bounded ranges are already empty — never coalesce them into a cluster
        // where a past-EOF offset could extend `c_end` past the object size.
        type Cluster = (Span, Vec<Span>);
        let mut ordered: Vec<Span> = resolved
            .into_iter()
            .filter(|s| s.end != Some(s.start))
            .collect();
        if ordered.is_empty() {
            return Ok(Some(Box::new(
                (0..requested.len()).map(|_| Ok(Vec::new().into())),
            )));
        }
        ordered.sort_by_key(|s| s.start);
        let mut clusters: Vec<Cluster> = Vec::new();
        for item in ordered {
            if let Some(last) = clusters.last_mut()
                && let Some(prev_end) = last.0.end
                && item.start <= prev_end.saturating_add(COALESCE_GAP)
            {
                last.0.end = item.end.map(|end| prev_end.max(end));
                last.1.push(item);
            } else {
                clusters.push((item, vec![item]));
            }
        }

        type Extracted = Vec<(usize, Vec<u8>)>;
        type ClusterResult = Result<Option<Extracted>, StorageError>;
        const MAX_RANGE_CONCURRENCY: usize = 8;
        let fetch_cluster = |cluster: Span, items: Vec<Span>| -> ClusterResult {
            let Some(header) = cluster.header() else {
                return Ok(Some(Vec::new()));
            };
            let mut buf = Vec::new();
            let Some(code) =
                fetch_cached_range(rel, header, cluster.expected_len(), true, &mut buf)?
            else {
                return Ok(None);
            };
            let base = if code == 200 { 0u64 } else { cluster.start };
            let mut extracted = Vec::with_capacity(items.len());
            for item in items {
                let bytes = item
                    .slice_from(&buf, base, "cloud coalesced range out of bounds")?
                    .to_vec();
                extracted.push((item.idx, bytes));
            }
            Ok(Some(extracted))
        };

        let mut parts: Vec<Vec<u8>> = vec![Vec::new(); requested.len()];
        if clusters.len() == 1 {
            let (cluster, items) = clusters.pop().unwrap();
            let Some(extracted) = fetch_cluster(cluster, items)? else {
                return Ok(None);
            };
            for (orig_idx, bytes) in extracted {
                parts[orig_idx] = bytes;
            }
        } else {
            // Fetch disjoint range clusters concurrently in bounded waves so a single
            // shard with multiple distant sub-chunks takes ~1 RTT instead of N RTTs.
            let mut iter = clusters.into_iter();
            loop {
                let wave: Vec<Cluster> = iter.by_ref().take(MAX_RANGE_CONCURRENCY).collect();
                if wave.is_empty() {
                    break;
                }
                let results: Vec<ClusterResult> = thread::scope(|scope| {
                    let handles: Vec<_> = wave
                        .into_iter()
                        .map(|(cluster, items)| scope.spawn(move || fetch_cluster(cluster, items)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("cloud range fetch thread panicked"))
                        .collect()
                });
                for res in results {
                    let Some(extracted) = res? else {
                        return Ok(None);
                    };
                    for (orig_idx, bytes) in extracted {
                        parts[orig_idx] = bytes;
                    }
                }
            }
        }
        Ok(Some(Box::new(parts.into_iter().map(|v| Ok(v.into())))))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let rel = key.as_str().trim_start_matches('/');
        if is_metadata_key(rel)
            && let Some(cached) = self.meta_cache.lock().unwrap().get(rel)
        {
            return Ok(cached.as_ref().map(|v| v.len() as u64));
        }
        Ok(self.head_size(rel)?.flatten())
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

// === Pure-Rust SHA-256 (FIPS 180-4), HMAC-SHA256 (RFC 2104), and AWS SigV4 ===

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline(always)]
fn sha256_compress_portable(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 16];
    for (i, slot) in w.iter_mut().enumerate() {
        let j = i * 4;
        *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for (i, &k) in SHA256_K.iter().enumerate() {
        let wi = if i < 16 {
            w[i]
        } else {
            let x = w[(i - 15) & 15];
            let y = w[(i - 2) & 15];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            let next = w[i & 15]
                .wrapping_add(s0)
                .wrapping_add(w[(i - 7) & 15])
                .wrapping_add(s1);
            w[i & 15] = next;
            next
        };
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
        *slot = slot.wrapping_add(delta);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn sha256_compress_aarch64(h: &mut [u32; 8], block: &[u8; 64]) {
    use core::arch::aarch64::*;
    // SAFETY: Caller verified `is_aarch64_feature_detected!("sha2")`; `h` has 8 u32s and `block` has 64 bytes.
    unsafe {
        let mut abcd = vld1q_u32(h.as_ptr());
        let mut efgh = vld1q_u32(h.as_ptr().add(4));
        let mut w0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr())));
        let mut w1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16))));
        let mut w2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32))));
        let mut w3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48))));
        let orig_abcd = abcd;
        let orig_efgh = efgh;
        macro_rules! four_rounds {
            ($words:expr, $offset:expr) => {{
                let k = vld1q_u32(SHA256_K.as_ptr().add($offset));
                let wk = vaddq_u32($words, k);
                let old_abcd = abcd;
                abcd = vsha256hq_u32(abcd, efgh, wk);
                efgh = vsha256h2q_u32(efgh, old_abcd, wk);
            }};
        }
        for group in 0..4 {
            let offset = group * 16;
            four_rounds!(w0, offset);
            four_rounds!(w1, offset + 4);
            four_rounds!(w2, offset + 8);
            four_rounds!(w3, offset + 12);
            if group != 3 {
                w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
                w1 = vsha256su1q_u32(vsha256su0q_u32(w1, w2), w3, w0);
                w2 = vsha256su1q_u32(vsha256su0q_u32(w2, w3), w0, w1);
                w3 = vsha256su1q_u32(vsha256su0q_u32(w3, w0), w1, w2);
            }
        }
        vst1q_u32(h.as_mut_ptr(), vaddq_u32(abcd, orig_abcd));
        vst1q_u32(h.as_mut_ptr().add(4), vaddq_u32(efgh, orig_efgh));
    }
}

/// Streaming zero-allocation SHA-256 with runtime-detected ARMv8 SHA2 intrinsics.
///
/// Optimized from `ideavolve` task `cloud_sha256` (7.06× overall, 8.48× on 256B SigV4 requests).
fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    #[cfg(target_arch = "aarch64")]
    let use_sha2 = std::arch::is_aarch64_feature_detected!("sha2");
    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        #[cfg(target_arch = "aarch64")]
        if use_sha2 {
            // SAFETY: Guarded by `is_aarch64_feature_detected!("sha2")`.
            unsafe { sha256_compress_aarch64(h, block) };
            return;
        }
        sha256_compress_portable(h, block);
    };

    let full_len = data.len() & !63;
    for block in data[..full_len].as_chunks::<64>().0 {
        compress(&mut h, block);
    }
    let remainder = &data[full_len..];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..remainder.len()].copy_from_slice(remainder);
    tail[remainder.len()] = 0x80;
    let final_len = if remainder.len() < 56 { 64 } else { 128 };
    tail[final_len - 8..final_len].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, tail[..64].try_into().unwrap());
    if final_len == 128 {
        compress(&mut h, tail[64..128].try_into().unwrap());
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&sha256(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    let mut outer = Vec::with_capacity(64 + 32);
    for b in k {
        inner.push(b ^ 0x36);
        outer.push(b ^ 0x5c);
    }
    inner.extend_from_slice(msg);
    let inner_hash = sha256(&inner);
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Howard Hinnant's civil-from-days conversion: returns `(year, month, day)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (y + i64::from(m <= 2), m, d)
}

fn amz_datetime(now: SystemTime) -> (String, String) {
    let secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;
    (
        format!("{y:04}{m:02}{d:02}"),
        format!("{y:04}{m:02}{d:02}T{hh:02}{mm:02}{ss:02}Z"),
    )
}

#[allow(clippy::too_many_arguments)]
fn sign_sigv4(
    method: &str,
    host: &str,
    canonical_path: &str,
    region: &str,
    access_key: &str,
    secret_key: &str,
    session_token: Option<&str>,
    now: SystemTime,
) -> Vec<(String, String)> {
    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let (date_stamp, amz_date) = amz_datetime(now);
    let mut canonical_headers =
        format!("host:{host}\nx-amz-content-sha256:{EMPTY_SHA256}\nx-amz-date:{amz_date}\n");
    let mut signed_headers = String::from("host;x-amz-content-sha256;x-amz-date");
    if let Some(tok) = session_token {
        canonical_headers.push_str(&format!("x-amz-security-token:{tok}\n"));
        signed_headers.push_str(";x-amz-security-token");
    }
    let canonical_req = format!(
        "{method}\n{canonical_path}\n\n{canonical_headers}\n{signed_headers}\n{EMPTY_SHA256}"
    );
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        hex_lower(&sha256(canonical_req.as_bytes()))
    );
    let k_date = hmac_sha256(
        format!("AWS4{secret_key}").as_bytes(),
        date_stamp.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let sig = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let mut headers = vec![
        ("x-amz-date".to_owned(), amz_date),
        ("x-amz-content-sha256".to_owned(), EMPTY_SHA256.to_owned()),
        (
            "Authorization".to_owned(),
            format!(
                "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
            ),
        ),
    ];
    if let Some(tok) = session_token {
        headers.push(("x-amz-security-token".to_owned(), tok.to_owned()));
    }
    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_hmac_match_nist_rfc_vectors() {
        assert_eq!(
            hex_lower(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_lower(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 4231 test case 2.
        assert_eq!(
            hex_lower(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Padding boundary lengths (55/56/63/64/65/119/120/128/1000) vs reference portable impl.
        for len in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 1000] {
            let msg: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let got = sha256(&msg);
            let mut h: [u32; 8] = [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ];
            let mut padded = msg.clone();
            padded.push(0x80);
            while padded.len() % 64 != 56 {
                padded.push(0);
            }
            padded.extend_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
            for blk in padded.as_chunks::<64>().0 {
                sha256_compress_portable(&mut h, blk);
            }
            let mut exp = [0u8; 32];
            for (i, w) in h.iter().enumerate() {
                exp[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
            assert_eq!(got, exp, "sha256 mismatch at len={len}");
        }
    }

    #[test]
    fn parses_cloud_uris_correctly() {
        let http = parse_endpoint("https://example.org/data/cohort.vcz/").unwrap();
        assert_eq!(http.base_url, "https://example.org/data/cohort.vcz");
        assert_eq!(http.base_path, "/data/cohort.vcz");

        let gs = parse_endpoint("gs://my-bucket/path/to.vcz").unwrap();
        assert_eq!(
            gs.base_url,
            "https://storage.googleapis.com/my-bucket/path/to.vcz"
        );

        let (date, full) = amz_datetime(UNIX_EPOCH);
        assert_eq!(date, "19700101");
        assert_eq!(full, "19700101T000000Z");
    }

    #[test]
    fn disk_cache_roundtrip_and_refresh() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = DiskCache {
            dir: tmp.path().to_path_buf(),
            refresh: false,
        };
        let mut buf = Vec::new();
        assert!(!cache.read("https://example.org/a|0.0.0", &mut buf));
        cache.write("https://example.org/a|0.0.0", b"compressed-bytes");
        assert!(cache.read("https://example.org/a|0.0.0", &mut buf));
        assert_eq!(buf, b"compressed-bytes");
        // Different range header produces distinct cache entry.
        assert!(!cache.read("https://example.org/a|0.0.0|bytes=0-15", &mut buf));
        // Refresh mode bypasses cached read.
        let refreshing = DiskCache {
            dir: tmp.path().to_path_buf(),
            refresh: true,
        };
        assert!(!refreshing.read("https://example.org/a|0.0.0", &mut buf));
    }

    #[test]
    fn parallel_disjoint_ranges_overlap_rtt() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const N_CLUSTERS: usize = 8;
        const STRIDE: u64 = 128 * 1024; // > COALESCE_GAP (64 KiB)
        const CHUNK_LEN: u64 = 1024;
        const RTT_MS: u64 = 25;

        let payload: Vec<u8> = (0..(N_CLUSTERS as u64 * STRIDE))
            .map(|i| (i.wrapping_mul(31).wrapping_add(7) & 0xff) as u8)
            .collect();
        let payload = Arc::new(payload);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let data_srv = Arc::clone(&payload);

        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                let Ok((stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let data = Arc::clone(&data_srv);
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut range_hdr = None;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some(rest) = line
                            .strip_prefix("Range:")
                            .or_else(|| line.strip_prefix("range:"))
                        {
                            range_hdr = Some(rest.trim().to_owned());
                        }
                    }
                    thread::sleep(Duration::from_millis(RTT_MS));
                    let mut out = stream;
                    if let Some(r) =
                        range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_owned))
                    {
                        let (a, b) = r.split_once('-').unwrap();
                        let start: usize = a.parse().unwrap();
                        let end: usize = b.parse().unwrap();
                        let body = &data[start..=end];
                        let total = data.len();
                        let _ = write!(
                            out,
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = out.write_all(body);
                    } else {
                        let _ = write!(
                            out,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    }
                });
            }
        });

        let store = CloudStore::open(&format!("http://{addr}")).unwrap();
        let key = StoreKey::new("c/0").unwrap();
        let ranges: Vec<ByteRange> = (0..N_CLUSTERS)
            .map(|i| ByteRange::FromStart(i as u64 * STRIDE, Some(CHUNK_LEN)))
            .collect();

        let t0 = std::time::Instant::now();
        let got: Vec<Vec<u8>> = store
            .get_partial_many(&key, Box::new(ranges.into_iter()))
            .unwrap()
            .unwrap()
            .map(|r| r.unwrap().to_vec())
            .collect();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();

        assert_eq!(got.len(), N_CLUSTERS);
        for (i, part) in got.iter().enumerate() {
            let s = i * STRIDE as usize;
            let e = s + CHUNK_LEN as usize;
            assert_eq!(part.as_slice(), &payload[s..e]);
        }
        eprintln!(
            "parallel_disjoint_ranges_overlap_rtt: {N_CLUSTERS} x {RTT_MS}ms disjoint ranges finished in {elapsed_ms:.1} ms (serial floor: {} ms, {:.2}x speedup)",
            N_CLUSTERS as u64 * RTT_MS,
            (N_CLUSTERS as f64 * RTT_MS as f64) / elapsed_ms
        );
        // Must beat sequential floor (8 * 25 ms = 200 ms) by a wide margin.
        assert!(elapsed_ms < (N_CLUSTERS as f64 * RTT_MS as f64) * 0.6);
    }

    #[test]
    fn cloud_edge_cases_head_200_cache_and_zero_len_range() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let body: Arc<Vec<u8>> = Arc::new((0u32..200).map(|i| (i & 0xff) as u8).collect());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let data_srv = Arc::clone(&body);

        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut range_hdr = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(rest) = line
                        .strip_prefix("Range:")
                        .or_else(|| line.strip_prefix("range:"))
                    {
                        range_hdr = Some(rest.trim().to_owned());
                    }
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                match (method, path) {
                    ("HEAD", "/no-cl") => {
                        let _ = write!(stream, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                    }
                    ("HEAD", "/missing") => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    }
                    ("HEAD", "/ok") => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data_srv.len()
                        );
                    }
                    // Always ignore Range and respond 200 with full body.
                    ("GET", "/ignore-range") => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data_srv.len()
                        );
                        let _ = stream.write_all(&data_srv);
                    }
                    // Proper 206 clamped to EOF.
                    ("GET", "/partial") => {
                        if let Some(r) =
                            range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_owned))
                        {
                            let (a, b) = r.split_once('-').unwrap();
                            let start: usize = a.parse().unwrap();
                            let req_end: usize = b.parse().unwrap();
                            let end = req_end.min(data_srv.len() - 1);
                            let slice = &data_srv[start..=end];
                            let _ = write!(
                                stream,
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                data_srv.len(),
                                slice.len()
                            );
                            let _ = stream.write_all(slice);
                        }
                    }
                    _ => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    }
                }
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let mut store = CloudStore::open(&format!("http://{addr}")).unwrap();
        store.disk_cache = Some(DiskCache {
            dir: tmp.path().to_path_buf(),
            refresh: false,
        });

        // 1. head_size distinguishes 404, 200 without Content-Length, and 200 with Content-Length.
        assert_eq!(store.head_size("missing").unwrap(), None);
        assert!(!store.head_exists("missing").unwrap());
        assert_eq!(store.head_size("no-cl").unwrap(), Some(None));
        assert!(store.head_exists("no-cl").unwrap());
        assert_eq!(store.head_size("ok").unwrap(), Some(Some(200)));
        assert!(
            store
                .get_partial_many(
                    &StoreKey::new("no-cl").unwrap(),
                    Box::new(std::iter::once(ByteRange::Suffix(10))),
                )
                .is_err()
        );

        // 2. HTTP 200 full-object response to a range GET must NOT be cached under the range key.
        let k_ign = StoreKey::new("ignore-range").unwrap();
        for _ in 0..2 {
            let got: Vec<Vec<u8>> = store
                .get_partial_many(
                    &k_ign,
                    Box::new(std::iter::once(ByteRange::FromStart(50, Some(10)))),
                )
                .unwrap()
                .unwrap()
                .map(|r| r.unwrap().to_vec())
                .collect();
            assert_eq!(got, vec![body[50..60].to_vec()]);
        }
        let ck = store.cache_key("ignore-range", Some("bytes=50-59"));
        let mut cached = Vec::new();
        assert!(!store.disk_cache.as_ref().unwrap().read(&ck, &mut cached));

        // 3. Zero-length bounded range past EOF coalesced near a valid range returns empty slice.
        let k_par = StoreKey::new("partial").unwrap();
        let got: Vec<Vec<u8>> = store
            .get_partial_many(
                &k_par,
                Box::new(
                    [
                        ByteRange::FromStart(0, Some(10)),
                        ByteRange::FromStart(500, Some(0)),
                    ]
                    .into_iter(),
                ),
            )
            .unwrap()
            .unwrap()
            .map(|r| r.unwrap().to_vec())
            .collect();
        assert_eq!(got, vec![body[0..10].to_vec(), Vec::new()]);

        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();
    }
}
