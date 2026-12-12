// SPDX-License-Identifier: MIT

//! Real-data guard for banded-DP refinement (rnabioco/escapepod-rs#546).
//!
//! Refinement must move a move-table map *toward* the expected levels, not
//! away from them. The registration metric is Pearson r between each base's
//! mean signal under the map and that base's expected k-mer level, and the base
//! shift ("lag") that maximises it. #546 shipped for months because nothing
//! measured this on real signal: the synthetic tests had exact maps, both
//! leech backends called the same buggy code so their parity suite agreed with
//! itself, and the one integration test self-skipped without `data/drna/`.
//!
//! This runs on the committed fixture reads, so it cannot self-skip. The 5-mer
//! table here is weak (r tops out near 0.45 where an RNA004 9-mer table gives
//! 0.95 on 180 yeast tRNA reads), so the assertions are about *relationships*
//! that a correct DP holds on any table — lag 0, clearly better than the move
//! table, clearly better than legacy — rather than an absolute r.
//!
//! Measured on this fixture, median over the 20 reads present in the POD5:
//! move table r +0.09; legacy +0.00 at lag +9 (`scale_iters = 2`); current +0.41
//! at lag 0.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use escapepod_classify::Pod5Index;
use escapepod_classify::bam_tags::{int_tag, parse_mv_tag};
use escapepod_classify::pipeline::signal_adc;
use escapepod_signal::chunk::{
    Anchor, LevelModel, ProcessConfig, ReadInputs, RefineParams, SignalNorm, process_read,
};
use escapepod_signal::resquiggle::{RefineRevision, load_kmer_table};
use noodles_bam as bam;
use noodles_sam::alignment::record::Flags;
use noodles_sam::alignment::record::data::field::Tag;
use uuid::Uuid;

const LAGS: i64 = 12;
const KMER_LEN: usize = 5;
const CENTER: usize = 2;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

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

/// `(r at lag 0, lag in [-LAGS, LAGS] maximising r)` for one read.
fn registration(signal: &[f32], map: &[i64], levels: &[f64]) -> Option<(f64, i64)> {
    let (mut m, mut l) = (Vec::new(), Vec::new());
    for i in 0..map.len() - 1 {
        let a = map[i].max(0) as usize;
        let b = (map[i + 1].max(0) as usize).min(signal.len());
        if b > a {
            m.push(signal[a..b].iter().map(|&v| f64::from(v)).sum::<f64>() / (b - a) as f64);
            l.push(levels[i]);
        }
    }
    if m.len() < 3 * LAGS as usize {
        return None;
    }
    let at = |lag: i64| {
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
        .map(|(g, _)| g)?;
    let r0 = at(0);
    r0.is_finite().then_some((r0, best))
}

struct Read {
    id: Uuid,
    seq: Vec<u8>,
    stride: u32,
    moves: Vec<u8>,
    ts: i64,
    ns: u64,
}

fn load_reads() -> Vec<Read> {
    let mut reader = bam::io::reader::Builder
        .build_from_path(fixtures().join("trna_mappings_padded.bam"))
        .expect("open fixture BAM");
    let header = reader.read_header().unwrap();
    let mut out = Vec::new();
    for rec in reader.record_bufs(&header) {
        let rec = rec.unwrap();
        if rec
            .flags()
            .intersects(Flags::SECONDARY | Flags::SUPPLEMENTARY)
        {
            continue;
        }
        let Some(id) = rec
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
        out.push(Read {
            id,
            seq: rec.sequence().as_ref().to_vec(),
            stride: stride as u32,
            moves,
            ts,
            ns: ns as u64,
        });
    }
    out
}

/// Median `(r at lag 0, best lag)` over the fixture reads, refining with
/// `refine` (`None` leaves the move-table map alone). Also returns how many
/// reads contributed, so a fixture that quietly stops matching cannot pass.
fn median_registration(refine: Option<(RefineRevision, usize)>) -> (f64, i64, usize) {
    let reads = load_reads();
    let wanted: HashSet<Uuid> = reads.iter().map(|r| r.id).collect();
    let index = Pod5Index::build(&[fixtures().join("trna_reads.pod5")], &wanted).unwrap();
    let extractors = index.extractors().unwrap();
    let (table, k) = load_kmer_table(&fixtures().join("bundle/kmer_levels.tsv")).unwrap();
    assert_eq!(k, KMER_LEN);

    let (mut r0, mut lags) = (Vec::new(), Vec::new());
    for read in &reads {
        let Some(info) = index.reads().get(&read.id) else {
            continue;
        };
        let raw = signal_adc(info, &extractors).unwrap();
        let cfg = ProcessConfig {
            // The fixture is direct RNA: acquired 3'->5', put in 5'->3' order.
            reverse_signal: true,
            normalization: SignalNorm::MedianMad,
            levels: Some(LevelModel {
                table: &table,
                kmer_len: KMER_LEN,
                center_idx: CENTER,
            }),
            refine: refine.map(|(revision, scale_iters)| RefineParams {
                half_bandwidth: 5,
                scale_iters,
                seed: Some(42),
                revision,
            }),
        };
        let out = process_read(
            ReadInputs {
                raw: &raw,
                moves: &read.moves,
                stride: read.stride,
                trim: read.ts,
                num_samples: read.ns,
            },
            Anchor::Query {
                sequence: &read.seq,
            },
            &cfg,
        )
        .expect("fixture read processes");
        assert_eq!(
            out.refined,
            refine.is_some(),
            "refinement must report whether it ran"
        );
        let levels = out.levels.as_ref().expect("levels requested");
        if let Some((r, lag)) = registration(&out.signal, &out.seq_to_sig, levels) {
            r0.push(r);
            lags.push(lag);
        }
    }
    let n = r0.len();
    r0.sort_by(f64::total_cmp);
    lags.sort_unstable();
    (r0[n / 2], lags[n / 2], n)
}

#[test]
fn refinement_registers_the_map_and_legacy_does_not() {
    let (r_move, _, n_move) = median_registration(None);
    assert!(n_move >= 15, "only {n_move} fixture reads scored");

    for scale_iters in [0, 2] {
        let (r_cur, lag_cur, n_cur) =
            median_registration(Some((RefineRevision::Current, scale_iters)));
        assert_eq!(n_cur, n_move, "reads dropped out under refinement");
        assert_eq!(
            lag_cur, 0,
            "current refinement (scale_iters={scale_iters}) is not at lag 0: \
             it is sliding the map, as in #546"
        );
        assert!(
            r_cur >= 0.30,
            "current refinement registration r = {r_cur:.3} (scale_iters={scale_iters}), \
             expected >= 0.30 on this fixture (measured ~0.41)"
        );
        assert!(
            r_cur >= r_move + 0.2,
            "refinement r = {r_cur:.3} is not clearly better than the unrefined \
             move table ({r_move:.3}): refining is not improving boundaries"
        );

        // The reproduction of #546 itself, so this test proves it can see it.
        let (r_leg, lag_leg, _) = median_registration(Some((RefineRevision::Legacy, scale_iters)));
        assert!(
            lag_leg.abs() >= 3,
            "legacy no longer slides the map (lag {lag_leg}); the guard's premise is gone"
        );
        assert!(
            r_leg < r_cur - 0.2,
            "legacy r = {r_leg:.3} is not clearly worse than current {r_cur:.3}"
        );
    }
}
