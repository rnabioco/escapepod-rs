// SPDX-License-Identifier: MIT

//! Registration check for rnabioco/escapepod-rs#546, on real reads.
//!
//! For each BAM record: raw signal from the POD5, the move-table map, then
//! `process_read` with no refinement, legacy refinement and current
//! refinement. Reports Pearson r between each base's mean signal under the map
//! and that base's expected k-mer level, and the base shift ("lag") that
//! maximises it. A correct refinement should sit at lag 0 with r no worse than
//! the move-table map.
//!
//! ```text
//! cargo run --release -p escapepod-classify --example registration_546 -- \
//!   --pod5 reads.pod5 --bam reads.bam --kmer table.txt.gz --kmer-len 9 --center 4 --rna
//! ```

use std::collections::HashSet;
use std::path::PathBuf;

use escapepod_classify::Pod5Index;
use escapepod_classify::bam_tags::{int_tag, parse_mv_tag};
use escapepod_classify::pipeline::signal_adc;
use escapepod_classify::waveform::reference_from_md;
use escapepod_signal::chunk::{
    Anchor, LevelModel, ProcessConfig, ReadInputs, RefineParams, SignalNorm, process_read,
};
use escapepod_signal::mapping::{CigarKind, CigarOp};
use escapepod_signal::resquiggle::{RefineRevision, load_kmer_table};
use noodles_bam as bam;
use noodles_sam::alignment::record::Flags;
use noodles_sam::alignment::record::cigar::op::Kind;
use noodles_sam::alignment::record::data::field::Tag;
use noodles_sam::alignment::record_buf::data::field::Value;
use uuid::Uuid;

const LAGS: i64 = 12;

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx).powi(2);
        syy += (b - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

/// Mean signal per base under `map`, paired with `levels`; empty spans dropped.
fn base_means(signal: &[f32], map: &[i64], levels: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut m, mut l) = (Vec::new(), Vec::new());
    for i in 0..map.len() - 1 {
        let (a, b) = (
            map[i].max(0) as usize,
            (map[i + 1].max(0) as usize).min(signal.len()),
        );
        if b > a {
            m.push(signal[a..b].iter().map(|&v| v as f64).sum::<f64>() / (b - a) as f64);
            l.push(levels[i]);
        }
    }
    (m, l)
}

/// r at lag 0 and the lag in [-LAGS, LAGS] maximising r, over one read.
fn registration(m: &[f64], l: &[f64]) -> (f64, i64) {
    let at = |lag: i64| -> f64 {
        let (lo, hi) = (lag.max(0) as usize, (m.len() as i64 + lag.min(0)) as usize);
        let (x, y): (Vec<f64>, Vec<f64>) = (lo..hi)
            .map(|i| (m[i], l[(i as i64 - lag) as usize]))
            .unzip();
        pearson(&x, &y)
    };
    let best = (-LAGS..=LAGS)
        .map(|g| (g, at(g)))
        .filter(|(_, r)| r.is_finite())
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(g, _)| g);
    (at(0), best)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut pod5, mut bam_p, mut kmer) = (None, None, None);
    let (mut klen, mut center, mut rna, mut limit) = (9usize, 4usize, false, usize::MAX);
    let mut a = std::env::args().skip(1);
    while let Some(f) = a.next() {
        match f.as_str() {
            "--pod5" => pod5 = a.next().map(PathBuf::from),
            "--bam" => bam_p = a.next().map(PathBuf::from),
            "--kmer" => kmer = a.next().map(PathBuf::from),
            "--kmer-len" => klen = a.next().unwrap().parse()?,
            "--center" => center = a.next().unwrap().parse()?,
            "--limit" => limit = a.next().unwrap().parse()?,
            "--rna" => rna = true,
            o => panic!("unknown flag {o}"),
        }
    }
    let (pod5, bam_p, kmer) = (
        pod5.expect("--pod5"),
        bam_p.expect("--bam"),
        kmer.expect("--kmer"),
    );
    let (table, k) = load_kmer_table(&kmer)?;
    assert_eq!(k, klen, "table k-mer length is {k}, --kmer-len says {klen}");

    // Pass 1: BAM -> per-read inputs.
    let mut reader = bam::io::reader::Builder.build_from_path(&bam_p)?;
    let header = reader.read_header()?;
    let mut reads = Vec::new();
    for rec in reader.record_bufs(&header) {
        let rec = rec?;
        if rec
            .flags()
            .intersects(Flags::SECONDARY | Flags::SUPPLEMENTARY)
        {
            continue;
        }
        let Some(name) = rec
            .name()
            .and_then(|n| Uuid::parse_str(&n.to_string()).ok())
        else {
            continue;
        };
        let Ok((stride, moves)) = parse_mv_tag(&rec) else {
            continue;
        };
        let (Some(ts), Some(ns)) = (
            int_tag(&rec, Tag::new(b't', b's')),
            int_tag(&rec, Tag::new(b'n', b's')),
        ) else {
            continue;
        };
        let seq: Vec<u8> = rec.sequence().as_ref().to_vec();
        let cigar: Vec<CigarOp> = rec
            .cigar()
            .as_ref()
            .iter()
            .map(|op| {
                let kind = match op.kind() {
                    Kind::Match => CigarKind::Match,
                    Kind::Insertion => CigarKind::Insertion,
                    Kind::Deletion => CigarKind::Deletion,
                    Kind::Skip => CigarKind::Skip,
                    Kind::SoftClip => CigarKind::SoftClip,
                    Kind::HardClip => CigarKind::HardClip,
                    Kind::Pad => CigarKind::Pad,
                    Kind::SequenceMatch => CigarKind::SequenceMatch,
                    Kind::SequenceMismatch => CigarKind::SequenceMismatch,
                };
                CigarOp::new(kind, op.len() as u32)
            })
            .collect();
        // Reference slice from MD (not a FASTA), as the classify path does.
        let refseq = match rec.data().get(&Tag::new(b'M', b'D')) {
            Some(Value::String(md))
                if !rec.flags().is_unmapped() && !rec.flags().is_reverse_complemented() =>
            {
                reference_from_md(&md.to_string(), &seq, &cigar)
            }
            _ => None,
        };
        reads.push((
            name,
            seq,
            stride as u32,
            moves,
            ts,
            ns as u64,
            cigar,
            refseq,
        ));
        if reads.len() >= limit {
            break;
        }
    }
    let wanted: HashSet<Uuid> = reads.iter().map(|r| r.0).collect();
    let index = Pod5Index::build(&[pod5], &wanted)?;
    let extractors = index.extractors()?;
    println!(
        "{} BAM reads, {} found in POD5, rna={rna}",
        reads.len(),
        index.reads().len()
    );

    // (revision, scale_iters, half_bandwidth); `None` leaves the map unrefined.
    type Refine = Option<(RefineRevision, usize, usize)>;
    let configs: [(&str, Refine); 8] = [
        ("move table (no DP)", None),
        ("legacy  iters=0", Some((RefineRevision::Legacy, 0, 5))),
        ("legacy  iters=2", Some((RefineRevision::Legacy, 2, 5))),
        ("current iters=0", Some((RefineRevision::Current, 0, 5))),
        ("current iters=2", Some((RefineRevision::Current, 2, 5))),
        (
            "current iters=0 hb=10",
            Some((RefineRevision::Current, 0, 10)),
        ),
        (
            "current iters=0 hb=20",
            Some((RefineRevision::Current, 0, 20)),
        ),
        (
            "current iters=1 hb=10",
            Some((RefineRevision::Current, 1, 10)),
        ),
    ];
    for use_ref in [false, true] {
        for (label, cfg_rev) in configs {
            let (mut r0, mut lags, mut n, mut refined) = (Vec::new(), Vec::new(), 0usize, 0usize);
            for (id, seq, stride, moves, ts, ns, cigar, refseq) in &reads {
                let Some(info) = index.reads().get(id) else {
                    continue;
                };
                let raw = signal_adc(info, &extractors)?;
                let cfg = ProcessConfig {
                    reverse_signal: rna,
                    normalization: SignalNorm::MedianMad,
                    levels: Some(LevelModel {
                        table: &table,
                        kmer_len: klen,
                        center_idx: center,
                    }),
                    refine: cfg_rev.map(|(revision, scale_iters, half_bandwidth)| RefineParams {
                        half_bandwidth,
                        scale_iters,
                        seed: Some(42),
                        revision,
                    }),
                };
                let anchor = if use_ref {
                    match refseq {
                        Some(r) => Anchor::Reference { sequence: r, cigar },
                        None => continue,
                    }
                } else {
                    Anchor::Query { sequence: seq }
                };
                let Some(out) = process_read(
                    ReadInputs {
                        raw: &raw,
                        moves,
                        stride: *stride,
                        trim: *ts,
                        num_samples: *ns,
                    },
                    anchor,
                    &cfg,
                ) else {
                    continue;
                };
                let Some(levels) = out.levels.as_ref() else {
                    continue;
                };
                let (m, l) = base_means(&out.signal, &out.seq_to_sig, levels);
                if m.len() < 3 * LAGS as usize {
                    continue;
                }
                let (r, lag) = registration(&m, &l);
                if r.is_finite() {
                    r0.push(r);
                    lags.push(lag);
                    n += 1;
                    refined += usize::from(out.refined);
                }
            }
            r0.sort_by(f64::total_cmp);
            lags.sort_unstable();
            let med = |v: &[f64]| v.get(v.len() / 2).copied().unwrap_or(f64::NAN);
            println!(
                "{}-anchored {label:<20} reads={n:<5} refined={refined:<5} median r@lag0={:+.3}  median best-lag={:+}",
                if use_ref { "ref  " } else { "query" },
                med(&r0),
                lags.get(lags.len() / 2).copied().unwrap_or(0)
            );
        }
    }
    Ok(())
}
