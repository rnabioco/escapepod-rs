//! End-to-end conversion timer reporting process CPU beside wall, so two
//! builds can be A/B'd *interleaved* on one input (criterion reports wall
//! only, and a separate process per arm is what lets the arms alternate).
//!
//! ```text
//! convert_probe <dir> <case> [reps]
//! ```
//!
//! `<dir>` holds the inputs (`in.pod5`, `in.blow5` zlib+svb-zd, `in.slow5`);
//! each is generated on first use (`ESCAPEPOD_BENCH_READS`,
//! default 2000) and reused after, so every arm reads the same files. Cases:
//! `p2b-zlib`, `p2b-zstd`, `p2b-exzd`, `p2b-none`, `p2s`, `b2p`, `s2p`, `b2b-same`,
//! `b2b-recode`. Prints one line per rep: `case rep wall_s cpu_s`.

#[path = "../benches/support/mod.rs"]
#[allow(dead_code)]
mod support;

use std::path::Path;
use std::time::Instant;

use escapepod_slow5::codec::{RecordCompression, SignalCompression};
use escapepod_slow5::convert::{ConvertOptions, pod5_to_slow5, slow5_to_pod5, slow5_to_slow5};

/// User + system CPU of this process so far, in seconds (`/proc/self/stat`).
fn cpu_s() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    // Fields after the parenthesised command name; utime/stime are 14/15.
    let rest = &stat[stat.rfind(')').expect("stat format") + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks: f64 = f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap();
    ticks / 100.0
}

fn opts(record: RecordCompression, signal: SignalCompression) -> ConvertOptions {
    ConvertOptions {
        record,
        signal,
        ..Default::default()
    }
}

// Bench-only knob, not the runtime switch/knob shape.
#[allow(clippy::disallowed_methods)]
fn reads() -> usize {
    std::env::var("ESCAPEPOD_BENCH_READS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000)
}

fn main() {
    // `RUST_LOG=escapepod_slow5=debug` prints the pipeline's per-stage timings.
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let case = args[2].as_str();
    let reps: usize = args.get(3).map_or(5, |s| s.parse().unwrap());
    let nop = |_: u64| {};

    std::fs::create_dir_all(dir).unwrap();
    let pod5 = dir.join("in.pod5");
    let blow5 = dir.join("in.blow5");
    let slow5 = dir.join("in.slow5");
    if !pod5.exists() {
        support::write_pod5(&pod5, reads());
    }
    let pod5_in = std::slice::from_ref(&pod5);
    // Only the input this case reads. `in.pod5` may be a symlink to a real
    // file (never a copy); the derived inputs are written beside it.
    let need = match case {
        "b2p" | "b2b-same" | "b2b-recode" => Some(&blow5),
        "s2p" => Some(&slow5),
        _ => None,
    };
    if let Some(p) = need.filter(|p| !p.exists()) {
        pod5_to_slow5(pod5_in, p, &ConvertOptions::default(), &nop).unwrap();
    }

    let out = dir.join(format!("out-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    for rep in 0..reps {
        let (t, c) = (Instant::now(), cpu_s());
        match case {
            "p2b-zlib" => drop(
                pod5_to_slow5(
                    pod5_in,
                    &out.join("o.blow5"),
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap(),
            ),
            "p2b-zstd" => drop(
                pod5_to_slow5(
                    pod5_in,
                    &out.join("o.blow5"),
                    &opts(RecordCompression::Zstd, SignalCompression::SvbZd),
                    &nop,
                )
                .unwrap(),
            ),
            "p2b-exzd" => drop(
                pod5_to_slow5(
                    pod5_in,
                    &out.join("o.blow5"),
                    &opts(RecordCompression::Zstd, SignalCompression::ExZd),
                    &nop,
                )
                .unwrap(),
            ),
            "p2b-none" => drop(
                pod5_to_slow5(
                    pod5_in,
                    &out.join("o.blow5"),
                    &opts(RecordCompression::None, SignalCompression::None),
                    &nop,
                )
                .unwrap(),
            ),
            "p2s" => drop(
                pod5_to_slow5(
                    pod5_in,
                    &out.join("o.slow5"),
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap(),
            ),
            "b2p" => drop(
                slow5_to_pod5(
                    std::slice::from_ref(&blow5),
                    &out.join("o.pod5"),
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap(),
            ),
            "s2p" => drop(
                slow5_to_pod5(
                    std::slice::from_ref(&slow5),
                    &out.join("o.pod5"),
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap(),
            ),
            "b2b-same" => drop(
                slow5_to_slow5(
                    &blow5,
                    &out.join("o.blow5"),
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap(),
            ),
            "b2b-recode" => drop(
                slow5_to_slow5(
                    &blow5,
                    &out.join("o.blow5"),
                    &opts(RecordCompression::Zstd, SignalCompression::ExZd),
                    &nop,
                )
                .unwrap(),
            ),
            other => panic!("unknown case {other}"),
        }
        println!(
            "{case}\t{rep}\t{:.4}\t{:.2}",
            t.elapsed().as_secs_f64(),
            cpu_s() - c
        );
    }
    std::fs::remove_dir_all(&out).unwrap();
}
