// SPDX-License-Identifier: MIT
//! Diagnostic for #546: registration under different dwell penalties.
use escapepod_signal::resquiggle::{RefineAlgo, RefineSettings, refine_signal_map};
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

fn median_dwell(map: &[usize]) -> f32 {
    let mut d: Vec<usize> = map.windows(2).map(|w| w[1] - w[0]).collect();
    d.sort();
    d[d.len() / 2] as f32
}

type Read = (Vec<f32>, Vec<i64>, Vec<f64>);

fn load(path: &str) -> Vec<Read> {
    let b = std::fs::read(path).unwrap();
    let mut p = 0usize;
    let rd = |p: &mut usize| {
        let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v as usize
    };
    let n = rd(&mut p);
    let mut reads = vec![];
    for _ in 0..n {
        let ns = rd(&mut p);
        let nm = rd(&mut p);
        let sig: Vec<f32> = (0..ns)
            .map(|i| f32::from_le_bytes(b[p + 4 * i..p + 4 * i + 4].try_into().unwrap()))
            .collect();
        p += 4 * ns;
        let map: Vec<i64> = (0..nm)
            .map(|i| i64::from_le_bytes(b[p + 8 * i..p + 8 * i + 8].try_into().unwrap()))
            .collect();
        p += 8 * nm;
        let lv: Vec<f64> = (0..nm - 1)
            .map(|i| f64::from_le_bytes(b[p + 8 * i..p + 8 * i + 8].try_into().unwrap()))
            .collect();
        p += 8 * (nm - 1);
        reads.push((sig, map, lv));
    }
    reads
}

/// Registration-metric ablation of the dwell penalty on a dumped read set
/// (see rnabioco/escapepod-rs#546). Arg 1: reads.bin.
fn main() {
    let path = std::env::args().nth(1).expect("reads.bin path");
    let reads = load(&path);
    // (label, algo override: None = preset's per-read target, scale_iters)
    let configs: Vec<(&str, Option<RefineAlgo>, usize)> = vec![
        ("preset: per-read target, w=0.5", None, 0),
        (
            "fixed target 4, w=0.5 (Remora default)",
            Some(RefineAlgo::DwellPenalty {
                target: 4.0,
                weight: 0.5,
            }),
            0,
        ),
        (
            "fixed target 3, w=0.5",
            Some(RefineAlgo::DwellPenalty {
                target: 3.0,
                weight: 0.5,
            }),
            0,
        ),
        ("Viterbi (no dwell penalty)", Some(RefineAlgo::Viterbi), 0),
        ("preset: per-read target, iters=2", None, 2),
        (
            "fixed target 4, iters=2",
            Some(RefineAlgo::DwellPenalty {
                target: 4.0,
                weight: 0.5,
            }),
            2,
        ),
        ("Viterbi, iters=2", Some(RefineAlgo::Viterbi), 2),
    ];
    for (label, algo, iters) in configs {
        let (mut r0, mut lags, mut fail) = (vec![], vec![], 0);
        for (sig, map, lv) in &reads {
            let m: Vec<usize> = map.iter().map(|&v| v as usize).collect();
            let l32: Vec<f32> = lv.iter().map(|&v| v as f32).collect();
            let mut s = RefineSettings::move_table_refinement(5, iters, Some(42));
            if let Some(a) = &algo {
                s.refinement_algo = a.clone();
            }
            let _ = median_dwell(&m);
            let new: Vec<i64> = match refine_signal_map(&s, sig, &m, &l32, 1.0, 0.0) {
                Ok(r) => r.seq_to_signal_map.iter().map(|&v| v as i64).collect(),
                Err(_) => {
                    fail += 1;
                    map.clone()
                }
            };
            let (mm, ll) = base_means(sig, &new, lv);
            if mm.len() < 3 * LAGS as usize {
                continue;
            }
            let (r, lag) = registration(&mm, &ll);
            if r.is_finite() {
                r0.push(r);
                lags.push(lag);
            }
        }
        r0.sort_by(f64::total_cmp);
        lags.sort_unstable();
        println!(
            "{label:<42} reads={:<4} median r@lag0={:+.3}  best-lag={:+}  fail={fail}",
            r0.len(),
            r0[r0.len() / 2],
            lags[lags.len() / 2]
        );
    }
}
