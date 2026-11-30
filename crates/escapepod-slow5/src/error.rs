//! Error type for the SLOW5/BLOW5 crate. Every file-related variant carries the
//! path and prints it.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// A SLOW5 file-format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u8,
    pub minor: u8,
    pub patch: u8,
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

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

fn read_id_suffix(id: &Option<String>) -> String {
    id.as_ref()
        .map(|i| format!(" (read {i})"))
        .unwrap_or_default()
}

pub type Result<T> = std::result::Result<T, Error>;
