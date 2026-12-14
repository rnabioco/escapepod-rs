//! `Reader::release_signal_rows`: a front-to-back pass over a file that
//! releases each read's pages keeps only a sliver of the file resident, and
//! releasing never changes a sample.
//!
//! Its own test binary, with one RSS-measuring test, because `RssFile` is a
//! whole-process figure that another test's file reads would disturb.

mod common;

use escapepod_pod5::{Reader, Writer, WriterOptions};
use tempfile::TempDir;

use common::{make_read, make_run_info};

const READS: usize = 24;
const SAMPLES: usize = 400_000;

/// Incompressible 16-bit noise, so the file is about as large as its samples
/// and a resident-set measurement has something to measure.
fn noise(n: usize, seed: u64) -> Vec<i16> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as i16
        })
        .collect()
}

fn fixture() -> (TempDir, std::path::PathBuf) {
    let tmp = TempDir::new().expect("tempdir");
    let path = tmp.path().join("noise.pod5");
    let mut writer = Writer::create(&path, WriterOptions::default()).expect("writer::create");
    let run = writer
        .add_run_info(make_run_info("release_acq"))
        .expect("add_run_info");
    for i in 0..READS {
        let read = make_read(run, i as u32 + 1, SAMPLES as u64);
        writer
            .add_read(read, &noise(SAMPLES, 0xC0FFEE + i as u64))
            .expect("add_read");
    }
    writer.finish().expect("finish");
    (tmp, path)
}

/// `RssFile` of this process in KiB: file-backed resident pages, which is what
/// a mapped POD5 file counts as. `None` where `/proc` does not have it.
fn rss_file_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("RssFile:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Decode every read in file order; return the peak growth of `RssFile`, in KiB.
fn pass(path: &std::path::Path, release: bool) -> (u64, Vec<Vec<i16>>) {
    let reader = Reader::open(path).expect("open");
    let before = rss_file_kib().expect("RssFile");
    let mut peak = 0;
    let mut buf = Vec::new();
    let mut all = Vec::new();
    for read in reader.reads().expect("reads") {
        let read = read.expect("read");
        reader
            .get_signal_into(&read.signal_rows, &mut buf)
            .expect("signal");
        if release {
            reader
                .release_signal_rows(&read.signal_rows)
                .expect("release");
        }
        peak = peak.max(rss_file_kib().expect("RssFile").saturating_sub(before));
        all.push(buf.clone());
    }
    (peak, all)
}

#[test]
fn a_pass_that_releases_does_not_keep_the_file_resident() {
    if rss_file_kib().is_none() {
        eprintln!("no RssFile in /proc/self/status; skipping");
        return;
    }
    let (_tmp, path) = fixture();
    let kib = std::fs::metadata(&path).expect("size").len() / 1024;

    // Control first, so the test can tell: the same pass without releasing
    // must leave most of the file resident, or there is nothing to measure.
    let (control, kept) = pass(&path, false);
    let (released, same) = pass(&path, true);

    assert!(
        control > kib / 2,
        "control: {control} KiB resident of a {kib} KiB file; the test cannot tell"
    );
    assert!(
        released < kib / 4,
        "{released} KiB resident of a {kib} KiB file after releasing (control {control} KiB)"
    );
    // Same samples either way; releasing only changes what is mapped.
    assert!(kept == same, "release_signal_rows changed a sample");
}

#[test]
fn releasing_a_row_twice_or_reading_it_again_is_harmless() {
    let (_tmp, path) = fixture();
    let reader = Reader::open(&path).expect("open");
    let read = reader
        .reads()
        .expect("reads")
        .next()
        .expect("a read")
        .expect("read");
    let first = reader.get_signal(&read.signal_rows).expect("signal");
    reader.release_signal_rows(&read.signal_rows).expect("one");
    reader.release_signal_rows(&read.signal_rows).expect("two");
    let again = reader.get_signal(&read.signal_rows).expect("signal again");
    assert_eq!(first, again);
    assert!(reader.release_signal_rows(&[]).is_ok());
    assert!(reader.release_signal_rows(&[u64::MAX]).is_err());
}
