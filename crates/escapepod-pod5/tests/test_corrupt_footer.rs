//! A damaged POD5 footer must be an error from [`Reader::open`], never a panic
//! (release builds are `panic = "abort"`) or a runaway allocation.

mod common;

use std::path::Path;

use escapepod_pod5::Reader;
use tempfile::TempDir;

use common::write_fixture;

/// Section marker (16) plus trailing signature (8).
const TRAILER: usize = 24;

fn fixture(dir: &Path) -> Vec<u8> {
    let path = dir.join("good.pod5");
    write_fixture(&path, "acq", 4, 200);
    std::fs::read(&path).unwrap()
}

/// Offsets of the 8-byte footer length and of the FlatBuffer it describes.
fn footer_span(bytes: &[u8]) -> (usize, usize) {
    let len_at = bytes.len() - TRAILER - 8;
    let len = i64::from_le_bytes(bytes[len_at..len_at + 8].try_into().unwrap());
    (len_at - len as usize, len_at)
}

fn open(dir: &Path, bytes: &[u8]) -> escapepod_pod5::Result<Reader> {
    let path = dir.join("bad.pod5");
    std::fs::write(&path, bytes).unwrap();
    Reader::open(&path)
}

#[test]
fn an_impossible_footer_length_is_an_error() {
    let tmp = TempDir::new().unwrap();
    let good = fixture(tmp.path());
    let (_, len_at) = footer_span(&good);
    for len in [i64::MIN, -1, i64::MAX, good.len() as i64, len_at as i64 - 1] {
        let mut bad = good.clone();
        bad[len_at..len_at + 8].copy_from_slice(&len.to_le_bytes());
        assert!(open(tmp.path(), &bad).is_err(), "footer length {len}");
    }
}

/// Overwrite every 4-byte window of the FlatBuffer footer with extreme values.
/// Some of these still parse; none may panic.
#[test]
fn damaged_footer_bytes_never_panic() {
    let tmp = TempDir::new().unwrap();
    let good = fixture(tmp.path());
    let (start, end) = footer_span(&good);
    for value in [u32::MAX, i32::MAX as u32, i32::MIN as u32, 0xffff, 1 << 20] {
        for at in start..end.saturating_sub(3) {
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
            if let Ok(reader) = open(tmp.path(), &bad) {
                let _ = reader.read_count();
                let _ = reader.signal_extractor();
            }
        }
    }
}
