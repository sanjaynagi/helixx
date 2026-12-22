//! Storage backend wrapping immutable local filesystems and optional cloud object stores.
use std::{fs, io::ErrorKind, io::Read, path::Path};
use zarrs::{
    filesystem::FilesystemStore,
    storage::{
        MaybeBytes, MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey,
        byte_range::{ByteRangeIterator, extract_byte_ranges_read_seek},
    },
};

// Scan reads are synchronous on the calling worker. Measure deltas around
// individual reads so callbacks and concurrent scans cannot affect totals.
thread_local! {static BYTES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
pub(super) fn bytes() -> usize {
    BYTES.get()
}
pub(super) fn record(n: usize) {
    BYTES.set(bytes().wrapping_add(n))
}

#[derive(Debug)]
pub(super) struct Local(pub FilesystemStore);

impl Local {
    pub(super) fn read_into(
        &self,
        key: &StoreKey,
        dst: &mut Vec<u8>,
    ) -> Result<bool, StorageError> {
        let mut file = match fs::File::open(self.0.key_to_fspath(key)) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        dst.clear();
        file.read_to_end(dst)?;
        record(dst.len());
        Ok(true)
    }

    pub(super) fn exists(&self, name: &str) -> Result<bool, StorageError> {
        let a = StoreKey::new(format!("{name}/.zarray"))?;
        let b = StoreKey::new(format!("{name}/zarr.json"))?;
        Ok(self.0.key_to_fspath(&a).try_exists()? || self.0.key_to_fspath(&b).try_exists()?)
    }
}

impl ReadableStorageTraits for Local {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match fs::read(self.0.key_to_fspath(key)) {
            Ok(bytes) => {
                record(bytes.len());
                Ok(Some(bytes.into()))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let file = match fs::File::open(self.0.key_to_fspath(key)) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let parts = extract_byte_ranges_read_seek(file, ranges)?;
        record(parts.iter().map(Vec::len).sum());
        Ok(Some(Box::new(parts.into_iter().map(|v| Ok(v.into())))))
    }
    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.0.size_key(key)
    }
    fn supports_get_partial(&self) -> bool {
        true
    }
}

/// Unified store backend avoiding dynamic dispatch on local hot paths.
#[derive(Debug)]
pub(super) enum Store {
    Local(Local),
    #[cfg(feature = "cloud")]
    Cloud(super::cloud::CloudStore),
}

impl Store {
    pub(super) fn open(path: &Path) -> crate::Result<Self> {
        if let Some(s) = path.to_str() {
            #[cfg(feature = "cloud")]
            if super::cloud::is_cloud_uri(s) {
                return Ok(Self::Cloud(super::cloud::CloudStore::open(s)?));
            }
            #[cfg(not(feature = "cloud"))]
            if s.starts_with("https://")
                || s.starts_with("http://")
                || s.starts_with("s3://")
                || s.starts_with("gs://")
            {
                return Err("cloud URI support requires compiling with the `cloud` feature".into());
            }
        }
        Ok(Self::Local(Local(FilesystemStore::new(path)?)))
    }

    pub(super) fn is_remote(&self) -> bool {
        match self {
            Self::Local(_) => false,
            #[cfg(feature = "cloud")]
            Self::Cloud(_) => true,
        }
    }

    pub(super) fn has_consolidated_metadata(&self) -> bool {
        match self {
            Self::Local(_) => false,
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.has_consolidated_metadata(),
        }
    }

    pub(super) fn exists(&self, name: &str) -> Result<bool, StorageError> {
        match self {
            Self::Local(l) => l.exists(name),
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.exists(name),
        }
    }

    pub(super) fn read_into(
        &self,
        key: &StoreKey,
        dst: &mut Vec<u8>,
    ) -> Result<bool, StorageError> {
        match self {
            Self::Local(l) => l.read_into(key, dst),
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.read_into(key, dst),
        }
    }
}

impl ReadableStorageTraits for Store {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match self {
            Self::Local(l) => l.get(key),
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.get(key),
        }
    }
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        match self {
            Self::Local(l) => l.get_partial_many(key, ranges),
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.get_partial_many(key, ranges),
        }
    }
    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self {
            Self::Local(l) => l.size_key(key),
            #[cfg(feature = "cloud")]
            Self::Cloud(c) => c.size_key(key),
        }
    }
    fn supports_get_partial(&self) -> bool {
        true
    }
}
