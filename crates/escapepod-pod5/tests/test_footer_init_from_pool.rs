//! A fresh `Reader` reached first from many rayon tasks must not deadlock (#538).
//!
//! The signal footer is parsed lazily in a `OnceLock`; its initialiser used to
//! fan the per-batch header walk out over the shared rayon pool. A worker
//! parked in that walk could steal a sibling task that then blocked on the
//! same `OnceLock`, leaving no worker to finish the init. Needs >= 16 signal
//! batches (the walk's parallel threshold) and no `.p5s`, so the walk is the
//! parallel one. A hang shows as a timeout, not a panic.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use escapepod_pod5::{Reader, Writer, WriterOptions};
use rayon::prelude::*;
use tempfile::TempDir;

use common::{make_read, make_run_info, synth_signal};

const READS: usize = 2000;
const ROUNDS: usize = 200;

#[test]
fn fresh_reader_fetched_from_parallel_tasks_does_not_hang() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("many.pod5");
    let mut writer = Writer::create(
        &path,
        WriterOptions {
            signal_batch_size: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let run = writer.add_run_info(make_run_info("acq")).unwrap();
    for i in 0..READS {
        writer
            .add_read(
                make_read(run, i as u32 + 1, 300),
                &synth_signal(300, i as u64),
            )
            .unwrap();
    }
    writer.finish().unwrap();

    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap();
        for _ in 0..ROUNDS {
            // A fresh reader each round: the lazy init is the thing under test.
            let reader = Reader::open(&path).unwrap();
            let req: Vec<(usize, Vec<u64>)> = reader
                .reads()
                .unwrap()
                .enumerate()
                .map(|(i, r)| (i, r.unwrap().signal_rows))
                .collect();
            let n: usize = pool.install(|| {
                req.par_iter()
                    .map(|one| {
                        reader
                            .get_compressed_signal_bulk(std::slice::from_ref(one))
                            .unwrap()
                            .len()
                    })
                    .sum()
            });
            assert_eq!(n, READS);
        }
        tx.send(()).ok();
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("parallel first fetch from a fresh Reader hung (#538)");
    worker.join().unwrap();
}
