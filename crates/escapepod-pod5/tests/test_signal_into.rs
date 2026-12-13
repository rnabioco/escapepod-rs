//! `Reader::get_signal_into`: the same samples as `get_signal`, decoded into a
//! buffer the caller keeps — and, once that buffer is big enough, without a
//! single heap allocation.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use escapepod_pod5::{Reader, Writer, WriterOptions};
use tempfile::TempDir;

use common::{make_read, make_run_info, synth_signal};

thread_local! {
    /// Allocations (and reallocations) made by this thread. `const` init and
    /// no destructor, so touching it never allocates itself.
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator, counting per thread so the other tests in this
/// binary (libtest runs them on their own threads) cannot disturb a count.
struct Counting;

// SAFETY: defers every operation to `System` unchanged; only a counter is added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Read lengths chosen to cover an empty tail, a single chunk, and reads that
/// span several signal chunks (the writer cuts a chunk every 102,400 samples).
const LENGTHS: [usize; 6] = [1, 400, 9_500, 102_400, 102_401, 250_007];

fn fixture() -> (TempDir, std::path::PathBuf) {
    let tmp = TempDir::new().expect("tempdir");
    let path = tmp.path().join("reads.pod5");
    let mut writer = Writer::create(&path, WriterOptions::default()).expect("writer::create");
    let run_idx = writer
        .add_run_info(make_run_info("into_acq"))
        .expect("add_run_info");
    for (i, &n) in LENGTHS.iter().enumerate() {
        let read = make_read(run_idx, i as u32 + 1, n as u64);
        writer
            .add_read(read, &synth_signal(n, 0x1A70 + i as u64))
            .expect("add_read");
    }
    writer.finish().expect("finish");
    (tmp, path)
}

#[test]
fn get_signal_into_matches_get_signal() {
    let (_tmp, path) = fixture();
    let reader = Reader::open(&path).unwrap();
    let reads: Vec<_> = reader.reads().unwrap().map(|r| r.unwrap()).collect();
    assert_eq!(reads.len(), LENGTHS.len());
    assert!(
        reads.iter().any(|r| r.signal_rows.len() > 1),
        "fixture must hold a multi-chunk read"
    );

    // One buffer across every read, longest last and first: stale contents
    // from a longer read must never leak into a shorter one.
    let mut buf = vec![7i16; 3];
    for read in reads.iter().chain(reads.iter().rev()) {
        let want = reader.get_signal(&read.signal_rows).unwrap();
        assert_eq!(want.len() as u64, read.num_samples);
        reader.get_signal_into(&read.signal_rows, &mut buf).unwrap();
        assert_eq!(buf, want, "read {}", read.read_id);

        let extractor = reader.signal_extractor().unwrap();
        let mut via_extractor = Vec::new();
        extractor
            .get_signal_into(&read.signal_rows, &mut via_extractor)
            .unwrap();
        assert_eq!(via_extractor, want);
    }
}

#[test]
fn get_signal_into_does_not_allocate_with_capacity() {
    let (_tmp, path) = fixture();
    let reader = Reader::open(&path).unwrap();
    let reads: Vec<_> = reader.reads().unwrap().map(|r| r.unwrap()).collect();
    let longest = *LENGTHS.iter().max().unwrap();

    let mut buf: Vec<i16> = Vec::with_capacity(longest);
    // Warm what is per-thread or per-reader rather than per-call: the ZSTD
    // context and its scratch, and the reader's lazily parsed signal footer.
    for read in &reads {
        reader.get_signal_into(&read.signal_rows, &mut buf).unwrap();
    }
    let ptr = buf.as_ptr();

    let before = ALLOCS.with(Cell::get);
    let mut samples = 0usize;
    for read in &reads {
        reader.get_signal_into(&read.signal_rows, &mut buf).unwrap();
        samples += buf.len();
    }
    let allocations = ALLOCS.with(Cell::get) - before;

    assert_eq!(samples, LENGTHS.iter().sum::<usize>());
    assert_eq!(allocations, 0, "get_signal_into allocated");
    assert_eq!(buf.as_ptr(), ptr, "the caller's buffer was replaced");
    assert_eq!(buf.capacity(), longest);
}

#[test]
fn get_signal_into_grows_a_short_buffer_and_clears_on_error() {
    let (_tmp, path) = fixture();
    let reader = Reader::open(&path).unwrap();
    let reads: Vec<_> = reader.reads().unwrap().map(|r| r.unwrap()).collect();
    let long = reads.iter().max_by_key(|r| r.num_samples).unwrap();

    let mut buf = Vec::new();
    reader.get_signal_into(&long.signal_rows, &mut buf).unwrap();
    assert_eq!(buf, reader.get_signal(&long.signal_rows).unwrap());

    // Rows of two different reads disagree on their read id, and a row past
    // the table is out of bounds; neither may leave half a signal behind.
    let mixed = [reads[0].signal_rows[0], reads[1].signal_rows[0]];
    assert!(reader.get_signal_into(&mixed, &mut buf).is_err());
    assert!(buf.is_empty());
    reader.get_signal_into(&long.signal_rows, &mut buf).unwrap();
    assert!(reader.get_signal_into(&[u64::MAX], &mut buf).is_err());
    assert!(buf.is_empty());
}
