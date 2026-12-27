//! #572 bench: time `Dataset::locate` against what it replaces, on one batch
//! size, over a file or run directory.
//!
//! `locate_bench <pod5|dir> <ids.txt> <batch> <mode>`, where `ids.txt` holds
//! one read id per line and `mode` is
//!
//! - `reads_by_ids`: `Dataset::reads_by_ids`, then `owning_reader` per read
//! - `locate`: `Dataset::locate`
//!
//! Lookup only, no signal. Run one mode per process and drop the page cache
//! between them (`vmtouch -e`, or `posix_fadvise(DONTNEED)`): the first pass
//! warms the reads table for the second.
use escapepod_pod5::{Dataset, Uuid};
use std::collections::HashSet;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, source, ids, batch, mode] = args.as_slice() else {
        return Err("usage: locate_bench <pod5|dir> <ids.txt> <batch> <mode>".into());
    };
    let ids = std::fs::read_to_string(ids)?
        .lines()
        .map(Uuid::parse_str)
        .collect::<Result<Vec<_>, _>>()?;

    let start = Instant::now();
    let dataset = Dataset::open(source)?;
    let opened = start.elapsed();

    let start = Instant::now();
    let mut first = None;
    let mut found = 0;
    let mut rows = 0u64;
    for batch in ids.chunks(batch.parse()?) {
        let batch: HashSet<Uuid> = batch.iter().copied().collect();
        match mode.as_str() {
            "reads_by_ids" => {
                for read in dataset.reads_by_ids(&batch)? {
                    dataset.owning_reader(&read.read_id)?.expect("just found");
                    found += 1;
                    rows += read.signal_rows.iter().sum::<u64>();
                }
            }
            "locate" => {
                for located in dataset.locate(&batch)? {
                    found += 1;
                    rows += located.read.signal_rows.iter().sum::<u64>();
                }
            }
            other => return Err(format!("unknown mode {other}").into()),
        }
        first.get_or_insert_with(|| start.elapsed());
    }
    println!(
        "{mode}: {found}/{} reads, {} files, open {:.2}s, first batch {:.2}s, all {:.2}s, row sum {rows}",
        ids.len(),
        dataset.file_count(),
        opened.as_secs_f64(),
        first.unwrap_or_default().as_secs_f64(),
        start.elapsed().as_secs_f64(),
    );
    Ok(())
}
