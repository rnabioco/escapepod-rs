//! Microbenchmarks for the SLOW5/BLOW5 hot paths (#527).
//!
//! Self-contained: every input is synthesised (a nanopore-like i16 random
//! walk, POD5/BLOW5/SLOW5 files in a tempdir), so nothing here needs `ext/`
//! or real data.
//!
//! Groups:
//! - `signal_codec`: svb-zd / ex-zd encode and decode at 5k/50k/500k samples
//! - `record_codec`: zlib / zstd compress and decompress of a real record body
//! - `record_body`: `encode_record` / `decode_record` per codec pair
//! - `ascii`: one SLOW5 line formatted and parsed (the comma-separated
//!   integer signal is most of the line)
//! - `convert`: `pod5_to_slow5`, `slow5_to_pod5`, `slow5_to_slow5` end to end
//!
//! Run with:
//!   cargo bench -p escapepod-slow5 --bench slow5_hot_paths
//!   cargo bench -p escapepod-slow5 --bench slow5_hot_paths -- ascii
//!
//! Env vars:
//!   ESCAPEPOD_BENCH_THREADS=N   rayon pool size for the `convert` group
//!   ESCAPEPOD_BENCH_SAMPLES=N   criterion sample size for `convert` (default 10)
//!   ESCAPEPOD_BENCH_READS=N     reads in the synthetic POD5 (default 2000)

use std::hint::black_box;
use std::path::{Path, PathBuf};

mod support;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use escapepod_slow5::ascii::{RawLine, format_record_line, parse_record_line};
use escapepod_slow5::blow5::{
    Blow5Reader, DecodeScratch, EncodeScratch, RawRecord, decode_record, encode_record,
};
use escapepod_slow5::codec::{
    ExZdScratch, RecordCompression, SignalCompression, compress_record, decompress_record,
    ex_zd_decode, ex_zd_encode, svb_zd_decode, svb_zd_encode,
};
use escapepod_slow5::convert::{ConvertOptions, pod5_to_slow5, slow5_to_pod5, slow5_to_slow5};
use escapepod_slow5::header::Slow5Header;
use escapepod_slow5::record::{Slow5Record, encode_body};
use support::{walk, write_pod5};

// Bench-only knobs, not the runtime switch/knob shape.
#[allow(clippy::disallowed_methods)]
fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

fn configure_rayon() {
    if let Some(n) = env_usize("ESCAPEPOD_BENCH_THREADS") {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global();
    }
}

const LENGTHS: [usize; 3] = [5_000, 50_000, 500_000];

fn bench_signal_codec(c: &mut Criterion) {
    let mut g = c.benchmark_group("signal_codec");
    for &n in &LENGTHS {
        let s = walk(n, n as u64);
        g.throughput(Throughput::Elements(n as u64));
        let mut svb = Vec::new();
        svb_zd_encode(&s, &mut svb).unwrap();
        let mut exzd = Vec::new();
        ex_zd_encode(&s, &mut exzd).unwrap();
        let mut buf = Vec::new();
        g.bench_with_input(BenchmarkId::new("svbzd_encode", n), &n, |b, _| {
            b.iter(|| {
                buf.clear();
                svb_zd_encode(black_box(&s), &mut buf).unwrap();
            })
        });
        g.bench_with_input(BenchmarkId::new("exzd_encode", n), &n, |b, _| {
            b.iter(|| {
                buf.clear();
                ex_zd_encode(black_box(&s), &mut buf).unwrap();
            })
        });
        let mut out = Vec::new();
        g.bench_with_input(BenchmarkId::new("svbzd_decode", n), &n, |b, _| {
            b.iter(|| svb_zd_decode(black_box(&svb), &mut out).unwrap())
        });
        let mut scratch = ExZdScratch::new();
        g.bench_with_input(BenchmarkId::new("exzd_decode", n), &n, |b, _| {
            b.iter(|| ex_zd_decode(black_box(&exzd), &mut scratch, &mut out).unwrap())
        });
    }
    g.finish();
}

/// Every record of a BLOW5, raw, with its codecs and header.
fn raw_records(
    p: &Path,
) -> (
    Slow5Header,
    (RecordCompression, SignalCompression),
    Vec<RawRecord>,
) {
    let mut r = Blow5Reader::open(p).unwrap();
    let h = r.header().clone();
    let cs = r.compression();
    let mut all = Vec::new();
    loop {
        let b = r.next_raw_batch(4096, 64 << 20).unwrap();
        if b.is_empty() {
            break;
        }
        all.extend(b);
    }
    (h, cs, all)
}

struct Fixture {
    _dir: tempfile::TempDir,
    pod5: PathBuf,
    blow5_zlib_svb: PathBuf,
    blow5_zstd_exzd: PathBuf,
    slow5: PathBuf,
    samples: u64,
    /// The record nearest 50k samples (scaled down from the largest) and its header.
    header: Slow5Header,
    record: Slow5Record,
}

fn opts(record: RecordCompression, signal: SignalCompression) -> ConvertOptions {
    ConvertOptions {
        record,
        signal,
        ..Default::default()
    }
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let pod5 = dir.path().join("in.pod5");
    let reads = env_usize("ESCAPEPOD_BENCH_READS").unwrap_or(2000);
    let samples = write_pod5(&pod5, reads);
    let nop = |_: u64| {};
    let blow5_zlib_svb = dir.path().join("zlib_svb.blow5");
    pod5_to_slow5(
        std::slice::from_ref(&pod5),
        &blow5_zlib_svb,
        &opts(RecordCompression::Zlib, SignalCompression::SvbZd),
        &nop,
    )
    .unwrap();
    let blow5_zstd_exzd = dir.path().join("zstd_exzd.blow5");
    pod5_to_slow5(
        std::slice::from_ref(&pod5),
        &blow5_zstd_exzd,
        &opts(RecordCompression::Zstd, SignalCompression::ExZd),
        &nop,
    )
    .unwrap();
    let slow5 = dir.path().join("out.slow5");
    pod5_to_slow5(
        std::slice::from_ref(&pod5),
        &slow5,
        &ConvertOptions::default(),
        &nop,
    )
    .unwrap();

    let (header, cs, raws) = raw_records(&blow5_zlib_svb);
    let mut s = DecodeScratch::default();
    let mut record = decode_record(&raws[0], &header, cs.0, cs.1, &mut s).unwrap();
    // Pin the record to a 50k-sample signal so the group is comparable.
    record.signal = walk(50_000, 0x50);
    Fixture {
        _dir: dir,
        pod5,
        blow5_zlib_svb,
        blow5_zstd_exzd,
        slow5,
        samples,
        header,
        record,
    }
}

const PAIRS: [(RecordCompression, SignalCompression, &str); 4] = [
    (
        RecordCompression::None,
        SignalCompression::None,
        "none_none",
    ),
    (
        RecordCompression::Zlib,
        SignalCompression::SvbZd,
        "zlib_svbzd",
    ),
    (
        RecordCompression::Zstd,
        SignalCompression::SvbZd,
        "zstd_svbzd",
    ),
    (
        RecordCompression::Zstd,
        SignalCompression::ExZd,
        "zstd_exzd",
    ),
];

fn bench_record(c: &mut Criterion, fx: &Fixture) {
    let (h, rec) = (&fx.header, &fx.record);
    let n = rec.signal.len() as u64;

    let mut g = c.benchmark_group("record_codec");
    g.throughput(Throughput::Elements(n));
    for (sc, sname) in [
        (SignalCompression::None, "none"),
        (SignalCompression::SvbZd, "svbzd"),
    ] {
        let mut body = Vec::new();
        encode_body(rec, h, sc, &mut Vec::new(), &mut body).unwrap();
        for (rc, rname) in [
            (RecordCompression::Zlib, "zlib"),
            (RecordCompression::Zstd, "zstd"),
        ] {
            let mut enc = Vec::new();
            compress_record(rc, &body, &mut enc).unwrap();
            let mut out = Vec::new();
            g.bench_function(format!("{rname}_compress/{sname}"), |b| {
                b.iter(|| {
                    out.clear();
                    compress_record(rc, black_box(&body), &mut out).unwrap();
                })
            });
            g.bench_function(format!("{rname}_decompress/{sname}"), |b| {
                b.iter(|| decompress_record(rc, black_box(&enc), &mut out).unwrap())
            });
        }
    }
    g.finish();

    let mut g = c.benchmark_group("record_body");
    g.throughput(Throughput::Elements(n));
    for (rc, sc, name) in PAIRS {
        let mut es = EncodeScratch::default();
        let bytes = encode_record(rec, h, rc, sc, &mut es).unwrap();
        let raw = RawRecord {
            offset: 0,
            bytes: bytes[8..].to_vec(),
        };
        g.bench_function(format!("encode/{name}"), |b| {
            b.iter(|| encode_record(black_box(rec), h, rc, sc, &mut es).unwrap())
        });
        let mut ds = DecodeScratch::default();
        g.bench_function(format!("decode/{name}"), |b| {
            b.iter(|| decode_record(black_box(&raw), h, rc, sc, &mut ds).unwrap())
        });
    }
    g.finish();

    let mut g = c.benchmark_group("ascii");
    g.throughput(Throughput::Elements(n));
    let mut line = Vec::new();
    format_record_line(rec, h, &mut line).unwrap();
    line.pop();
    let raw = RawLine {
        offset: 0,
        bytes: line,
    };
    let mut out = Vec::new();
    g.bench_function("format_line", |b| {
        b.iter(|| {
            out.clear();
            format_record_line(black_box(rec), h, &mut out).unwrap();
        })
    });
    g.bench_function("parse_line", |b| {
        b.iter(|| parse_record_line(black_box(&raw), h).unwrap())
    });
    g.finish();
}

fn bench_convert(c: &mut Criterion, fx: &Fixture) {
    let mut g = c.benchmark_group("convert");
    g.sample_size(env_usize("ESCAPEPOD_BENCH_SAMPLES").unwrap_or(10));
    g.throughput(Throughput::Elements(fx.samples));
    let out_dir = tempfile::tempdir().unwrap();
    let nop = |_: u64| {};
    let pod5_in = std::slice::from_ref(&fx.pod5);

    for (rc, sc, name) in &PAIRS[1..] {
        let out = out_dir.path().join(format!("{name}.blow5"));
        g.bench_function(format!("pod5_to_blow5/{name}"), |b| {
            b.iter(|| pod5_to_slow5(pod5_in, &out, &opts(*rc, *sc), &nop).unwrap())
        });
    }
    let out = out_dir.path().join("out.slow5");
    g.bench_function("pod5_to_slow5_ascii", |b| {
        b.iter(|| pod5_to_slow5(pod5_in, &out, &ConvertOptions::default(), &nop).unwrap())
    });
    for (src, name) in [
        (&fx.blow5_zlib_svb, "zlib_svbzd"),
        (&fx.blow5_zstd_exzd, "zstd_exzd"),
        (&fx.slow5, "ascii"),
    ] {
        let out = out_dir.path().join(format!("{name}.pod5"));
        g.bench_function(format!("slow5_to_pod5/{name}"), |b| {
            b.iter(|| {
                slow5_to_pod5(
                    std::slice::from_ref(src),
                    &out,
                    &ConvertOptions::default(),
                    &nop,
                )
                .unwrap()
            })
        });
    }
    let out = out_dir.path().join("recode.blow5");
    g.bench_function("slow5_to_slow5/zlib_svbzd_to_zstd_exzd", |b| {
        b.iter(|| {
            slow5_to_slow5(
                &fx.blow5_zlib_svb,
                &out,
                &opts(RecordCompression::Zstd, SignalCompression::ExZd),
                &nop,
            )
            .unwrap()
        })
    });
    let out = out_dir.path().join("same.blow5");
    g.bench_function("slow5_to_slow5/zlib_svbzd_same", |b| {
        b.iter(|| {
            slow5_to_slow5(&fx.blow5_zlib_svb, &out, &ConvertOptions::default(), &nop).unwrap()
        })
    });
    g.finish();
}

fn benches(c: &mut Criterion) {
    configure_rayon();
    bench_signal_codec(c);
    let fx = fixture();
    bench_record(c, &fx);
    bench_convert(c, &fx);
}

criterion_group!(slow5, benches);
criterion_main!(slow5);
