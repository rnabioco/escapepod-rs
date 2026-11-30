//! Error type for the SLOW5/BLOW5 crate. Every file-related variant carries the
//! path and prints it.

use std::io;
use std::path::{Path, PathBuf};

use crate::header::Version;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}: not a BLOW5 file (bad magic)", path.display())]
    BadMagic { path: PathBuf },
    #[error("{}: unsupported SLOW5 version {found}", path.display())]
    UnsupportedVersion { path: PathBuf, found: Version },
    #[error("{}: unsupported {what} compression code {code}", path.display())]
    UnsupportedCompression {
        path: PathBuf,
        what: &'static str,
        code: u8,
    },
    #[error("{}: truncated file: {detail}", path.display())]
    Truncated { path: PathBuf, detail: String },
    #[error("{}: bad header: {detail}", path.display())]
    Header { path: PathBuf, detail: String },
    #[error("{}: bad record at byte {offset}{}: {detail}", path.display(), read_id_suffix(read_id))]
    Record {
        path: PathBuf,
        offset: u64,
        read_id: Option<String>,
        detail: String,
    },
    #[error("{}: read id {read_id:?} is not a UUID", path.display())]
    NotUuid { path: PathBuf, read_id: String },
    #[error("codec error: {0}")]
    Codec(String),
    #[error("{0}")]
    Invalid(String),
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Pod5(#[from] escapepod_pod5::Error),
}

impl Error {
    /// Fill in the path of a file-related error that was raised below the
    /// level that knows it (record decoding works on bytes, not files).
    /// Variants that already carry a non-empty path are left alone.
    #[must_use]
    pub fn with_path(mut self, file: &Path) -> Self {
        match &mut self {
            Error::BadMagic { path }
            | Error::UnsupportedVersion { path, .. }
            | Error::UnsupportedCompression { path, .. }
            | Error::Truncated { path, .. }
            | Error::Header { path, .. }
            | Error::Record { path, .. }
            | Error::NotUuid { path, .. }
            | Error::Io { path, .. } => {
                if path.as_os_str().is_empty() {
                    *path = file.to_path_buf();
                }
            }
            Error::Codec(_) | Error::Invalid(_) | Error::Pod5(_) => {}
        }
        self
    }
}

fn read_id_suffix(id: &Option<String>) -> String {
    id.as_ref()
        .map(|i| format!(" (read {i})"))
        .unwrap_or_default()
}

pub type Result<T> = std::result::Result<T, Error>;
