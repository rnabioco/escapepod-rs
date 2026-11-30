//! Synthetic inputs shared by the `slow5_hot_paths` bench and the
//! `convert_probe` example.

use std::path::Path;

use escapepod_pod5::{EndReason, PoreType, ReadData, RunInfoData, Uuid, Writer, WriterOptions};

pub struct XorShift(u64);

impl XorShift {
    pub fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }
}

/// A nanopore-like raw signal: a random walk whose steps are mostly small
/// noise, sometimes a few tens of units, and rarely a level jump of hundreds,
/// kept inside a plausible ADC range.
pub fn walk(n: usize, seed: u64) -> Vec<i16> {
    let mut rng = XorShift(seed | 1);
    let mut v: i32 = 700;
    (0..n)
        .map(|_| {
            let r = rng.next();
            let pick = (r & 0xff) as u32;
            let mag = ((r >> 8) & 0xffff) as i32;
            let step = if pick < 230 {
                mag % 17 - 8
            } else if pick < 253 {
                mag % 97 - 48
            } else {
                mag % 801 - 400
            };
            v = (v + step).clamp(100, 1800);
            v as i16
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Synthetic POD5 and the records converted from it
// ---------------------------------------------------------------------------

fn run_info() -> RunInfoData {
    let kv = |p: &[(&str, &str)]| {
        p.iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    RunInfoData {
        acquisition_id: "acq-bench".into(),
        acquisition_start_time: 1_669_033_875_335,
        adc_min: -4096,
        adc_max: 4095,
        context_tags: kv(&[("experiment_type", "rna"), ("sequencing_kit", "sqk-rna004")]),
        experiment_name: "bench".into(),
        flow_cell_id: "FC123".into(),
        flow_cell_product_code: "FLO-PRO004RA".into(),
        protocol_name: "proto".into(),
        protocol_run_id: "prid".into(),
        protocol_start_time: 1_669_033_000_000,
        sample_id: "sample".into(),
        sample_rate: 4000,
        sequencing_kit: "sqk-rna004".into(),
        sequencer_position: "P2S-1".into(),
        sequencer_position_type: "PromethION".into(),
        software: "MinKNOW 25".into(),
        system_name: "sys".into(),
        system_type: "linux".into(),
        tracking_id: kv(&[("run_id", "r"), ("device_id", "B")]),
    }
}

fn read_data(rng: &mut XorShift, n: u32, samples: usize) -> ReadData {
    let f = |rng: &mut XorShift, lo: f32, hi: f32| {
        lo + (rng.next() as u32 as f32 / u32::MAX as f32) * (hi - lo)
    };
    ReadData {
        read_id: Uuid::from_u128(u128::from(rng.next()) << 64 | u128::from(rng.next())),
        read_number: n,
        start_sample: 1_000_000 * u64::from(n),
        channel: 1 + n % 3000,
        well: (n % 4) as u8 + 1,
        pore_type: PoreType::from("rna004"),
        calibration_offset: f(rng, -300.0, 300.0),
        calibration_scale: f(rng, 0.01, 0.5),
        median_before: f(rng, 150.0, 250.0),
        end_reason: EndReason::SignalPositive,
        end_reason_forced: false,
        run_info_index: 0,
        num_minknow_events: u64::from(n) * 3,
        tracked_scaling_scale: f(rng, 0.5, 2.0),
        tracked_scaling_shift: f(rng, -5.0, 5.0),
        predicted_scaling_scale: f32::NAN,
        predicted_scaling_shift: f(rng, -5.0, 5.0),
        num_reads_since_mux_change: n * 2,
        time_since_mux_change: f(rng, 0.0, 1000.0),
        num_samples: samples as u64,
        open_pore_level: f(rng, 200.0, 260.0),
        expected_open_pore_level: f32::NAN,
        selected_read_level: f(rng, 200.0, 260.0),
        signal_rows: Vec::new(),
    }
}

/// A POD5 of `reads` reads, 2k..40k samples each (mean ~21k).
pub fn write_pod5(path: &Path, reads: usize) -> u64 {
    let mut rng = XorShift(0x5105);
    let mut w = Writer::create(path, WriterOptions::default()).unwrap();
    w.add_run_info(run_info()).unwrap();
    let mut total = 0u64;
    for i in 0..reads {
        let n = 2_000 + (rng.next() % 38_000) as usize;
        let sig = walk(n, rng.next());
        total += n as u64;
        w.add_read(read_data(&mut rng, i as u32 + 1, n), &sig)
            .unwrap();
    }
    w.finish().unwrap();
    total
}
