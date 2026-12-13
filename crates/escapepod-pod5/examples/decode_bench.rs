//! Decode-only throughput of one POD5: reads/s and samples/s.
//!
//! `decode_bench <pod5> [--threads N] [--passes N] [--max-reads N]`
//!
//! The reads table is walked once up front (untimed) to collect each read's
//! signal rows in file order; every timed pass then VBZ-decodes all of them
//! through `Reader::get_signal_into`, one reused buffer per worker thread.
//! Nothing but the decode and the page faults behind it is on the clock.
//!
//! Pass 1 is the **cold** number if — and only if — the file is not already in
//! this node's page cache: run it on a node that has not read the file. Later
//! passes are **warm**. See `benchmarks/README.md` for recorded numbers.
use escapepod_pod5::Dataset;
use rayon::prelude::*;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut path = None;
    let (mut threads, mut passes, mut max_reads) = (1usize, 3usize, usize::MAX);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> Result<usize, Box<dyn std::error::Error>> {
            let v = args.next().ok_or(format!("{name} needs a value"))?;
            Ok(v.parse()?)
        };
        match arg.as_str() {
            "--threads" => threads = value("--threads")?,
            "--passes" => passes = value("--passes")?,
            "--max-reads" => max_reads = value("--max-reads")?,
            _ => path = Some(arg),
        }
    }
    let path =
        path.ok_or("usage: decode_bench <pod5> [--threads N] [--passes N] [--max-reads N]")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;

    let t = Instant::now();
    let dataset = Dataset::open(&path)?;
    let mut reads = Vec::new();
    'walk: for item in dataset.batches(None) {
        let item = item?;
        let view = item.view()?;
        for row in item.rows() {
            if reads.len() >= max_reads {
                break 'walk;
            }
            reads.push((item.reader.clone(), view.read(row)?.signal_rows));
        }
    }
    println!(
        "{path}: {} reads listed in {:.2} s (untimed), {threads} thread(s)",
        reads.len(),
        t.elapsed().as_secs_f64()
    );

    println!("pass\tcache\tseconds\treads_per_s\tsamples_per_s\tsamples");
    for pass in 1..=passes {
        let t = Instant::now();
        let samples: Result<u64, escapepod_pod5::Error> = pool.install(|| {
            reads
                .par_iter()
                .map_init(Vec::<i16>::new, |buf, (reader, rows)| {
                    reader.get_signal_into(rows, buf)?;
                    Ok(std::hint::black_box(&*buf).len() as u64)
                })
                .try_reduce(|| 0, |a, b| Ok(a + b))
        });
        let (samples, secs) = (samples?, t.elapsed().as_secs_f64());
        println!(
            "{pass}\t{}\t{secs:.3}\t{:.0}\t{:.3e}\t{samples}",
            if pass == 1 { "first" } else { "warm" },
            reads.len() as f64 / secs,
            samples as f64 / secs
        );
    }
    Ok(())
}
