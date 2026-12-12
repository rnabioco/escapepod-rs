// SPDX-License-Identifier: MIT
//! Regression for rnabioco/escapepod-rs#546: banded-DP refinement must leave an
//! already-exact base-to-signal map (essentially) alone.
//!
//! Self-contained: the read is synthesised, so this never self-skips for want
//! of `data/` fixtures.

use escapepod_signal::resquiggle::{RefineRevision, RefineSettings, refine_signal_map};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn normal(rng: &mut StdRng) -> f32 {
    let u1: f32 = rng.random_range(f32::EPSILON..1.0);
    let u2: f32 = rng.random_range(0.0..1.0);
    (-2.0f32 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// 1,500 bases, levels ~ N(0,1), dwells uniform 6..=16, noise sd 0.15.
fn synth(seed: u64) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
    synth_range(seed, 6, 16)
}

/// [`synth`] with dwells uniform in `lo..=hi`.
fn synth_range(seed: u64, lo: usize, hi: usize) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let levels: Vec<f32> = (0..1500).map(|_| normal(&mut rng)).collect();
    let mut signal = Vec::new();
    let mut map = vec![0usize];
    for &l in &levels {
        let dwell = rng.random_range(lo..=hi);
        for _ in 0..dwell {
            signal.push(l + 0.15 * normal(&mut rng));
        }
        map.push(signal.len());
    }
    (signal, map, levels)
}

/// Signed per-boundary offsets (refined - true), in samples.
fn offsets(revision: RefineRevision, hb: usize, iters: usize, seed: u64) -> Vec<i64> {
    let (signal, map, levels) = synth(seed);
    let settings =
        RefineSettings::move_table_refinement_with_revision(hb, iters, Some(42), revision);
    let out = refine_signal_map(&settings, &signal, &map, &levels, 1.0, 0.0).unwrap();
    out.seq_to_signal_map
        .iter()
        .zip(&map)
        .map(|(&a, &b)| a as i64 - b as i64)
        .collect()
}

/// An exact map in must come out unshifted.
///
/// Not "95% of boundaries bit-identical": boundaries between similar adjacent
/// levels are genuinely ambiguous at this noise, so even plain Viterbi moves
/// ~14% of them by a sample, and the dwell penalty (target = median dwell)
/// pulls short dwells toward it by a few samples more. What #546 broke was a
/// *systematic* slide of tens to hundreds of samples, so that is what is pinned:
/// a zero median, a near-zero mean, and nearly every boundary within a few
/// samples of the truth.
#[test]
fn exact_map_is_not_shifted() {
    for hb in [2, 5, 8] {
        for iters in 1..=3 {
            for seed in 0..3 {
                let mut o = offsets(RefineRevision::Current, hb, iters, seed);
                let n = o.len() as f64;
                let mean = o.iter().sum::<i64>() as f64 / n;
                let near = o.iter().filter(|d| d.abs() <= 5).count() as f64 / n;
                o.sort_unstable();
                let ctx = format!("hb={hb} iters={iters} seed={seed}");
                assert_eq!(o[o.len() / 2], 0, "{ctx}: median offset");
                assert!(mean.abs() < 0.5, "{ctx}: mean offset {mean:.2}");
                assert!(near >= 0.97, "{ctx}: only {near:.3} within 5 samples");
            }
        }
    }
}

#[test]
fn legacy_revision_still_shifts_the_map() {
    // Pins that the old behaviour stays selectable (and is the broken one).
    let mut o = offsets(RefineRevision::Legacy, 5, 2, 0);
    o.sort_unstable();
    assert!(o[o.len() / 2] < -20, "legacy median {}", o[o.len() / 2]);
}

// ---------------------------------------------------------------------------
// Through `process_read`, in both signal orientations.
//
// DNA is acquired 5'→3'; direct RNA is acquired 3'→5', so its raw samples (and
// the move table indexing them) must be reversed into 5'→3' before the DP sees
// them. The DP itself has no direction, so the thing to pin is that the whole
// path — flip, anchor, refine — hands back the *same* boundaries either way.
// ---------------------------------------------------------------------------

mod through_process_read {
    use super::*;
    use escapepod_signal::chunk::{
        Anchor, LevelModel, ProcessConfig, ReadInputs, RefineParams, SignalNorm, process_read,
    };
    use escapepod_signal::resquiggle::extract_levels;
    use std::collections::HashMap;

    /// (raw samples in acquisition order, move vector, 5'→3' sequence,
    /// k-mer table, true 5'→3' boundaries)
    type Synth = (Vec<i16>, Vec<u8>, Vec<u8>, HashMap<String, f64>, Vec<i64>);

    const K: usize = 5;
    const CENTER: usize = 2;

    /// Returns (raw samples in acquisition order, move vector, 5'→3' sequence,
    /// k-mer table, true 5'→3' boundaries).
    fn read(rna: bool, seed: u64) -> Synth {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut table = HashMap::new();
        for i in 0..4usize.pow(K as u32) {
            let kmer: String = (0..K)
                .map(|j| b"ACGT"[(i >> (2 * j)) & 3] as char)
                .collect();
            table.insert(kmer, normal(&mut rng) as f64);
        }
        let seq: Vec<u8> = (0..1500).map(|_| b"ACGT"[rng.random_range(0..4)]).collect();
        let levels = extract_levels(std::str::from_utf8(&seq).unwrap(), &table, K, Some(CENTER));

        // 5'→3' signal and exact boundaries.
        let mut sig = Vec::new();
        let mut fwd = vec![0i64];
        for &l in &levels {
            for _ in 0..rng.random_range(6..=16usize) {
                sig.push(l as f32 + 0.15 * normal(&mut rng));
            }
            fwd.push(sig.len() as i64);
        }
        let n = sig.len() as i64;

        // Acquisition frame: RNA runs 3'→5', so reverse samples and the map.
        let (acq_sig, acq_map): (Vec<f32>, Vec<i64>) = if rna {
            (
                sig.iter().rev().copied().collect(),
                fwd.iter().rev().map(|&v| n - v).collect(),
            )
        } else {
            (sig, fwd.clone())
        };
        let raw: Vec<i16> = acq_sig
            .iter()
            .map(|&x| (x * 100.0).round() as i16)
            .collect();
        // Stride 1: one move flag per sample, set at each base's first sample.
        let mut moves = vec![0u8; raw.len()];
        for &b in &acq_map[..acq_map.len() - 1] {
            moves[b as usize] = 1;
        }
        (raw, moves, seq, table, fwd)
    }

    fn run(rna: bool, revision: RefineRevision) -> (Vec<i64>, Vec<i64>, bool) {
        let (raw, moves, seq, table, truth) = read(rna, 7);
        let cfg = ProcessConfig {
            reverse_signal: rna,
            normalization: SignalNorm::MedianMad,
            levels: Some(LevelModel {
                table: &table,
                kmer_len: K,
                center_idx: CENTER,
            }),
            refine: Some(RefineParams {
                half_bandwidth: 5,
                scale_iters: 2,
                seed: Some(42),
                revision,
            }),
        };
        let out = process_read(
            ReadInputs {
                raw: &raw,
                moves: &moves,
                stride: 1,
                trim: 0,
                num_samples: raw.len() as u64,
            },
            Anchor::Query { sequence: &seq },
            &cfg,
        )
        .expect("read processes");
        (out.seq_to_sig, truth, out.refined)
    }

    fn check(rna: bool) {
        let (got, truth, refined) = run(rna, RefineRevision::Current);
        assert!(refined, "refinement must report success");
        assert_eq!(got.len(), truth.len());
        let mut d: Vec<i64> = got.iter().zip(&truth).map(|(a, b)| a - b).collect();
        let n = d.len() as f64;
        let mean = d.iter().sum::<i64>() as f64 / n;
        let near = d.iter().filter(|x| x.abs() <= 5).count() as f64 / n;
        d.sort_unstable();
        assert_eq!(d[d.len() / 2], 0, "rna={rna}: median offset");
        assert!(mean.abs() < 0.5, "rna={rna}: mean offset {mean:.2}");
        assert!(near >= 0.97, "rna={rna}: only {near:.3} within 5 samples");
    }

    #[test]
    fn dna_orientation() {
        check(false);
    }

    #[test]
    fn rna_orientation() {
        check(true);
    }

    #[test]
    fn legacy_still_slides_in_both_orientations() {
        for rna in [false, true] {
            let (got, truth, _) = run(rna, RefineRevision::Legacy);
            let mut d: Vec<i64> = got.iter().zip(&truth).map(|(a, b)| a - b).collect();
            d.sort_unstable();
            assert!(
                d[d.len() / 2] < -20,
                "rna={rna}: legacy median {}",
                d[d.len() / 2]
            );
        }
    }
}

/// RNA004-like dwells (~31 samples/base median, wide spread) with an exact map
/// in. The second half of #546: with a per-read dwell target the quadratic
/// penalty (`0.5 * median^2` at the short end) swamps the squared error and
/// drags every boundary toward the median dwell, which on real tRNA cost 0.2 of
/// registration (0.73 against 0.95). The current preset's fixed target leaves
/// the true boundaries alone; the legacy per-read one cannot, so this holds the
/// line independently of the real-data fixture's weak k-mer table.
#[test]
fn long_dwells_are_not_pulled_toward_the_median() {
    for seed in 0..3 {
        let (signal, map, levels) = synth_range(seed, 8, 70);
        let settings = RefineSettings::move_table_refinement(5, 2, Some(42));
        let out = refine_signal_map(&settings, &signal, &map, &levels, 1.0, 0.0).unwrap();
        let mut d: Vec<i64> = out
            .seq_to_signal_map
            .iter()
            .zip(&map)
            .map(|(&a, &b)| a as i64 - b as i64)
            .collect();
        let n = d.len() as f64;
        let near = d.iter().filter(|x| x.abs() <= 5).count() as f64 / n;
        d.sort_unstable();
        assert_eq!(d[d.len() / 2], 0, "seed {seed}: median offset");
        assert!(
            near >= 0.92,
            "seed {seed}: only {near:.3} of boundaries within 5 samples of the truth \
             on a long-dwell read; the dwell penalty is pulling boundaries toward the \
             median dwell (#546)"
        );
    }
}
