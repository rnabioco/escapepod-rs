//! The slow5lib `.idx` index (`<file>.idx`), pinned to `slow5_idx.h:20-30` and
//! `slow5_idx.c:57-64,186-498`.
//!
//! Layout: `SLOW5IDX\1`, the data file's version (3 bytes), zero padding to
//! offset 64, then `[u16 id_len][id][u64 offset][u64 size]` per record in file
//! order, then `XDI5WOLS`.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use escapepod_pod5::{AtomicFile, Durability};

use crate::error::{Error, Result};
use crate::header::Version;

const MAGIC: &[u8; 9] = b"SLOW5IDX\x01";
const EOF_MAGIC: &[u8; 8] = b"XDI5WOLS";
const HEADER_LEN: usize = 64;

/// One index entry. For BLOW5, `offset` is that of the record's u64 size
/// prefix and `size` is `8 + record_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdxEntry {
    pub read_id: String,
    pub offset: u64,
    pub size: u64,
}

/// The index path for a data file: `<file>.idx`.
pub fn idx_path(data: &Path) -> PathBuf {
    let mut s = data.as_os_str().to_owned();
    s.push(".idx");
    PathBuf::from(s)
}

/// Serialise an index. Duplicate read ids are refused (slow5lib does too).
pub fn encode_idx(version: Version, entries: &[IdxEntry]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(HEADER_LEN + 8 + entries.len() * 40);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[version.major, version.minor, version.patch]);
    out.resize(HEADER_LEN, 0);
    let mut seen = HashSet::with_capacity(entries.len());
    for e in entries {
        if !seen.insert(e.read_id.as_str()) {
            return Err(Error::Invalid(format!(
                "duplicate read id {} cannot be indexed",
                e.read_id
            )));
        }
        let id_len = u16::try_from(e.read_id.len())
            .map_err(|_| Error::Invalid(format!("read id {} is too long", e.read_id)))?;
        out.extend_from_slice(&id_len.to_le_bytes());
        out.extend_from_slice(e.read_id.as_bytes());
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.size.to_le_bytes());
    }
    out.extend_from_slice(EOF_MAGIC);
    Ok(out)
}

/// Write an index atomically.
pub fn write_idx(
    path: &Path,
    version: Version,
    entries: &[IdxEntry],
    durability: Durability,
) -> Result<()> {
    let bytes = encode_idx(version, entries)?;
    let io = |source| Error::Io {
        path: path.to_path_buf(),
        source,
    };
    let atomic = AtomicFile::with_durability(path, durability)?;
    let mut f = atomic.reopen()?;
    f.write_all(&bytes).map_err(io)?;
    f.flush().map_err(io)?;
    drop(f);
    atomic.commit()?;
    Ok(())
}

/// Read and validate an index.
pub fn read_idx(path: &Path) -> Result<(Version, Vec<IdxEntry>)> {
    let bytes = std::fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_idx(&bytes, path)
}

fn parse_idx(bytes: &[u8], path: &Path) -> Result<(Version, Vec<IdxEntry>)> {
    let trunc = |detail: &str| Error::Truncated {
        path: path.to_path_buf(),
        detail: detail.to_string(),
    };
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err(Error::BadMagic {
            path: path.to_path_buf(),
        });
    }
    if bytes.len() < HEADER_LEN + EOF_MAGIC.len() {
        return Err(trunc("index shorter than its header"));
    }
    if &bytes[bytes.len() - EOF_MAGIC.len()..] != EOF_MAGIC {
        return Err(trunc("index does not end with its EOF marker"));
    }
    let version = Version::new(bytes[9], bytes[10], bytes[11]);
    let end = bytes.len() - EOF_MAGIC.len();
    let mut pos = HEADER_LEN;
    let mut entries = Vec::new();
    while pos < end {
        let need = |n: usize, pos: usize| {
            if pos + n > end {
                Err(trunc("index entry runs past the EOF marker"))
            } else {
                Ok(())
            }
        };
        need(2, pos)?;
        let id_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        need(id_len + 16, pos)?;
        let read_id = std::str::from_utf8(&bytes[pos..pos + id_len])
            .map_err(|_| Error::Header {
                path: path.to_path_buf(),
                detail: "index read id is not valid UTF-8".into(),
            })?
            .to_string();
        pos += id_len;
        let offset = u64::from_le_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let size = u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().expect("8 bytes"));
        pos += 16;
        entries.push(IdxEntry {
            read_id,
            offset,
            size,
        });
    }
    Ok((version, entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries() -> Vec<IdxEntry> {
        vec![
            IdxEntry {
                read_id: "r1".into(),
                offset: 228,
                size: 60,
            },
            IdxEntry {
                read_id: "another-read".into(),
                offset: 288,
                size: 1234,
            },
        ]
    }

    #[test]
    fn roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.blow5.idx");
        write_idx(&p, Version::WRITE, &entries(), Durability::None).unwrap();
        let (v, back) = read_idx(&p).unwrap();
        assert_eq!(v, Version::WRITE);
        assert_eq!(back, entries());
        assert_eq!(idx_path(Path::new("a/b.blow5")), Path::new("a/b.blow5.idx"));
    }

    #[test]
    fn pinned_entry() {
        let bytes = encode_idx(Version::WRITE, &entries()[..1]).unwrap();
        assert_eq!(&bytes[..9], b"SLOW5IDX\x01");
        assert_eq!(&bytes[9..12], &[0, 2, 0]);
        assert!(bytes[12..64].iter().all(|&b| b == 0));
        let expect = [
            0x02u8, 0x00, 0x72, 0x31, 0xe4, 0, 0, 0, 0, 0, 0, 0, 0x3c, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(&bytes[64..84], &expect);
        assert_eq!(&bytes[84..], b"XDI5WOLS");
    }

    #[test]
    fn rejects_missing_eof() {
        let bytes = encode_idx(Version::WRITE, &entries()).unwrap();
        let p = Path::new("t.idx");
        assert!(parse_idx(&bytes, p).is_ok());
        assert!(matches!(
            parse_idx(&bytes[..bytes.len() - 1], p),
            Err(Error::Truncated { .. })
        ));
        assert!(matches!(
            parse_idx(&bytes[..bytes.len() - 8], p),
            Err(Error::Truncated { .. })
        ));
        // An entry cut short but re-suffixed with the marker.
        let mut cut = bytes[..70].to_vec();
        cut.extend_from_slice(EOF_MAGIC);
        assert!(matches!(parse_idx(&cut, p), Err(Error::Truncated { .. })));
        assert!(matches!(parse_idx(b"nope", p), Err(Error::BadMagic { .. })));
    }

    #[test]
    fn duplicate_ids_refused() {
        let mut e = entries();
        e[1].read_id = "r1".into();
        assert!(encode_idx(Version::WRITE, &e).is_err());
    }
}
