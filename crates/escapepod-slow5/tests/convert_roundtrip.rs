//! POD5 <-> BLOW5 conversion: losslessness, invariants and error paths.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use arrow::array::{Array, DictionaryArray, StringArray};
use arrow::datatypes::Int16Type;
use escapepod_pod5::{
    EndReason, PoreType, ReadData, Reader, ReadsBatchView, RunInfoData, Uuid, Writer, WriterOptions,
};
use escapepod_slow5::blow5::{
    Blow5Reader, Blow5Writer, DecodeScratch, EncodeScratch, WriterOpts, decode_record,
    encode_record,
};
use escapepod_slow5::codec::{RecordCompression, SignalCompression};
use escapepod_slow5::convert::{ConvertOptions, pod5_to_slow5, slow5_to_pod5, slow5_to_slow5};
use escapepod_slow5::mapping::{Warnings, header_for_pod5, record_from_pod5};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn no_progress(_: u64) {}

fn run(acq: &str, adc: (i16, i16), rate: u16, tag: &str) -> RunInfoData {
    RunInfoData {
        acquisition_id: acq.into(),
        acquisition_start_time: 1_669_033_875_335,
        adc_min: adc.0,
        adc_max: adc.1,
        context_tags: [
            ("experiment_type", "rna"),
            ("sequencing_kit", "sqk-rna004"),
            ("protocol_name", "collides with a scalar"),
            ("empty", ""),
            ("shared", "ctx"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect(),
        experiment_name: format!("exp-{tag}"),
        flow_cell_id: "FC123".into(),
        flow_cell_product_code: "FLO-PRO004RA".into(),
        protocol_name: format!("proto-{tag}"),
        protocol_run_id: "prid".into(),
        protocol_start_time: 1_669_033_000_000,
        sample_id: "sample".into(),
        sample_rate: rate,
        sequencing_kit: "sqk-rna004".into(),
        sequencer_position: "P2S-1".into(),
        sequencer_position_type: "PromethION".into(),
        software: "MinKNOW 25".into(),
        system_name: "sys".into(),
        system_type: "linux".into(),
        tracking_id: [
            ("run_id", "r"),
            ("shared", "trk"),
            ("device_id", "B"),
            ("e", ""),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect(),
    }
}

fn default_forced(er: EndReason) -> bool {
    matches!(
        er,
        EndReason::MuxChange | EndReason::UnblockMuxChange | EndReason::DataServiceUnblockMuxChange
    )
}

fn walk(rng: &mut StdRng, n: usize) -> Vec<i16> {
    let mut v = 500i32;
    (0..n)
        .map(|_| {
            v = (v + rng.random_range(-30..=30)).clamp(-3000, 3000);
            v as i16
        })
        .collect()
}

struct Case {
    read: ReadData,
    signal: Vec<i16>,
    acq: String,
}

fn read(
    rng: &mut StdRng,
    n: u32,
    run_idx: u32,
    pore: &str,
    er: EndReason,
    signal: &[i16],
) -> ReadData {
    ReadData {
        read_id: Uuid::from_u128(rng.random::<u128>() | (4 << 76)),
        read_number: n,
        start_sample: 1_000_000 * u64::from(n) + 17,
        channel: 1 + n % 3000,
        well: (n % 4) as u8 + 1,
        pore_type: PoreType::from(pore),
        calibration_offset: rng.random_range(-300.0f32..300.0),
        calibration_scale: rng.random_range(0.01f32..0.5),
        median_before: if n.is_multiple_of(5) {
            f32::NAN
        } else {
            rng.random_range(150.0..250.0)
        },
        end_reason: er,
        end_reason_forced: !default_forced(er),
        run_info_index: run_idx,
        num_minknow_events: u64::from(n) * 3,
        tracked_scaling_scale: rng.random_range(0.5f32..2.0),
        tracked_scaling_shift: rng.random_range(-5.0f32..5.0),
        predicted_scaling_scale: f32::NAN,
        predicted_scaling_shift: rng.random_range(-5.0f32..5.0),
        num_reads_since_mux_change: n * 2,
        time_since_mux_change: rng.random_range(0.0f32..1000.0),
        num_samples: signal.len() as u64,
        open_pore_level: rng.random_range(200.0f32..260.0),
        expected_open_pore_level: f32::NAN,
        selected_read_level: rng.random_range(200.0f32..260.0),
        signal_rows: Vec::new(),
    }
}

fn write_pod5(path: &Path, runs: &[RunInfoData], cases: &[Case]) {
    let mut w = Writer::create(path, WriterOptions::default()).unwrap();
    for r in runs {
        w.add_run_info(r.clone()).unwrap();
    }
    for c in cases {
        w.add_read(c.read.clone(), &c.signal).unwrap();
    }
    w.finish().unwrap();
}

/// Two POD5 files: 2 runs, `acqA` shared by both files, `acqB` with two pore
/// types, so 3 read groups.
fn synthetic(dir: &Path) -> (Vec<PathBuf>, Vec<RunInfoData>, Vec<Case>, Vec<Case>) {
    let mut rng = StdRng::seed_from_u64(42);
    let ra = run("acqA", (-4096, 4095), 4000, "a");
    let rb = run("acqB", (0, 2047), 5000, "b");
    let ers = [
        EndReason::Unknown,
        EndReason::MuxChange,
        EndReason::UnblockMuxChange,
        EndReason::DataServiceUnblockMuxChange,
        EndReason::SignalPositive,
        EndReason::SignalNegative,
        EndReason::ApiRequest,
        EndReason::DeviceDataError,
        EndReason::AnalysisConfigChange,
        EndReason::Paused,
    ];
    let mut file_a: Vec<Case> = Vec::new();
    let mut file_b: Vec<Case> = Vec::new();
    for (i, er) in ers.iter().enumerate() {
        let n = i as u32 + 1;
        let (run_idx, pore, acq) = match i % 3 {
            0 => (0, "rna004", "acqA"),
            1 => (1, "rna004", "acqB"),
            _ => (1, "dna_r10", "acqB"),
        };
        let sig = walk(&mut rng, 500 + i * 37);
        file_a.push(Case {
            read: read(&mut rng, n, run_idx, pore, *er, &sig),
            signal: sig,
            acq: acq.into(),
        });
    }
    // Extremes and a read longer than one 102400-sample chunk, in file B.
    let extreme: Vec<i16> = (0..1000)
        .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
        .collect();
    let long = walk(&mut rng, 250_000);
    for (n, sig) in [(100u32, extreme), (101, long), (102, vec![i16::MAX; 33])] {
        file_b.push(Case {
            read: read(&mut rng, n, 0, "rna004", EndReason::SignalPositive, &sig),
            signal: sig,
            acq: "acqA".into(),
        });
    }
    let (pa, pb) = (dir.join("a.pod5"), dir.join("b.pod5"));
    write_pod5(&pa, &[ra.clone(), rb.clone()], &file_a);
    write_pod5(&pb, std::slice::from_ref(&ra), &file_b);
    (vec![pa, pb], vec![ra, rb], file_a, file_b)
}

fn same_f32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn assert_read_eq(exp: &Case, got: &ReadData, got_signal: &[i16], got_runs: &[RunInfoData]) {
    let e = &exp.read;
    let id = e.read_id;
    assert_eq!(got.read_id, e.read_id);
    assert_eq!(got.read_number, e.read_number, "{id}");
    assert_eq!(got.start_sample, e.start_sample, "{id}");
    assert_eq!(got.channel, e.channel, "{id}");
    assert_eq!(got.well, e.well, "{id}");
    assert_eq!(got.pore_type, e.pore_type, "{id}");
    assert_eq!(got.end_reason, e.end_reason, "{id}");
    assert_eq!(got.end_reason_forced, e.end_reason_forced, "{id}");
    assert_eq!(got.num_minknow_events, e.num_minknow_events, "{id}");
    assert_eq!(
        got.num_reads_since_mux_change, e.num_reads_since_mux_change,
        "{id}"
    );
    assert_eq!(got.num_samples, e.num_samples, "{id}");
    for (name, a, b) in [
        ("offset", got.calibration_offset, e.calibration_offset),
        ("scale", got.calibration_scale, e.calibration_scale),
        ("median_before", got.median_before, e.median_before),
        ("tss", got.tracked_scaling_scale, e.tracked_scaling_scale),
        ("tsh", got.tracked_scaling_shift, e.tracked_scaling_shift),
        (
            "pss",
            got.predicted_scaling_scale,
            e.predicted_scaling_scale,
        ),
        (
            "psh",
            got.predicted_scaling_shift,
            e.predicted_scaling_shift,
        ),
        ("tsm", got.time_since_mux_change, e.time_since_mux_change),
        ("opl", got.open_pore_level, e.open_pore_level),
        (
            "eopl",
            got.expected_open_pore_level,
            e.expected_open_pore_level,
        ),
        ("srl", got.selected_read_level, e.selected_read_level),
    ] {
        assert!(same_f32(a, b), "{id}: {name}: {a} vs {b}");
    }
    assert_eq!(got_signal, exp.signal.as_slice(), "{id}: signal");
    assert_eq!(
        got_runs[got.run_info_index as usize].acquisition_id, exp.acq,
        "{id}"
    );
}

fn assert_run_eq(got: &RunInfoData, exp: &RunInfoData) {
    assert_eq!(got.acquisition_id, exp.acquisition_id);
    assert_eq!(got.acquisition_start_time, exp.acquisition_start_time);
    assert_eq!(got.adc_max, exp.adc_max);
    assert_eq!(got.adc_min, exp.adc_min);
    assert_eq!(got.context_tags, exp.context_tags);
    assert_eq!(got.experiment_name, exp.experiment_name);
    assert_eq!(got.flow_cell_id, exp.flow_cell_id);
    assert_eq!(got.flow_cell_product_code, exp.flow_cell_product_code);
    assert_eq!(got.protocol_name, exp.protocol_name);
    assert_eq!(got.protocol_run_id, exp.protocol_run_id);
    assert_eq!(got.protocol_start_time, exp.protocol_start_time);
    assert_eq!(got.sample_id, exp.sample_id);
    assert_eq!(got.sample_rate, exp.sample_rate);
    assert_eq!(got.sequencing_kit, exp.sequencing_kit);
    assert_eq!(got.sequencer_position, exp.sequencer_position);
    assert_eq!(got.sequencer_position_type, exp.sequencer_position_type);
    assert_eq!(got.software, exp.software);
    assert_eq!(got.system_name, exp.system_name);
    assert_eq!(got.system_type, exp.system_type);
    assert_eq!(got.tracking_id, exp.tracking_id);
}

fn check_pod5(path: &Path, runs: &[RunInfoData], expected: &[&Case]) {
    let r = Reader::open(path).unwrap();
    let got_runs = r.run_infos().to_vec();
    assert_eq!(got_runs.len(), runs.len());
    for (g, e) in got_runs.iter().zip(runs) {
        assert_run_eq(g, e);
    }
    let reads = r.collect_all_reads().unwrap();
    assert_eq!(reads.len(), expected.len());
    for (got, exp) in reads.iter().zip(expected) {
        let sig = r.get_signal(&got.signal_rows).unwrap();
        assert_read_eq(exp, got, &sig, &got_runs);
    }
}

#[test]
fn pod5_slow5_pod5_is_lossless() {
    let dir = tempfile::tempdir().unwrap();
    let (inputs, runs, fa, fb) = synthetic(dir.path());
    let expected: Vec<&Case> = fa.iter().chain(fb.iter()).collect();
    for (i, (rc, sc)) in [
        (RecordCompression::Zlib, SignalCompression::SvbZd),
        (RecordCompression::Zstd, SignalCompression::ExZd),
        (RecordCompression::None, SignalCompression::None),
    ]
    .into_iter()
    .enumerate()
    {
        let o = ConvertOptions {
            record: rc,
            signal: sc,
            index: i == 0,
            ..Default::default()
        };
        let blow5 = dir.path().join(format!("out{i}.blow5"));
        let rep = pod5_to_slow5(&inputs, &blow5, &o, &no_progress).unwrap();
        assert_eq!(rep.reads_written, expected.len() as u64);
        assert_eq!(rep.duplicates_skipped, 0);
        let b = Blow5Reader::open(&blow5).unwrap();
        assert_eq!(b.compression(), (rc, sc));
        assert_eq!(b.header().read_groups.len(), 3, "3 groups");
        assert_eq!(
            dir.path().join(format!("out{i}.blow5.idx")).exists(),
            i == 0,
            "--index writes the .idx"
        );
        drop(b);

        let back = dir.path().join(format!("back{i}.pod5"));
        let rep = slow5_to_pod5(&[blow5], &back, &o, &no_progress).unwrap();
        assert_eq!(rep.reads_written, expected.len() as u64);
        check_pod5(&back, &runs, &expected);
    }

    // ASCII SLOW5, with an index.
    let o = ConvertOptions {
        index: true,
        ..Default::default()
    };
    let ascii = dir.path().join("out_ascii.slow5");
    let rep = pod5_to_slow5(&inputs, &ascii, &o, &no_progress).unwrap();
    assert_eq!(rep.reads_written, expected.len() as u64);
    assert!(dir.path().join("out_ascii.slow5.idx").exists());
    let back = dir.path().join("back_ascii.pod5");
    slow5_to_pod5(std::slice::from_ref(&ascii), &back, &o, &no_progress).unwrap();
    check_pod5(&back, &runs, &expected);

    // ASCII to BLOW5 and back: the records are unchanged.
    let blow5 = dir.path().join("from_ascii.blow5");
    slow5_to_slow5(&ascii, &blow5, &ConvertOptions::default(), &no_progress).unwrap();
    let back = dir.path().join("back_from_ascii.pod5");
    slow5_to_pod5(&[blow5], &back, &o, &no_progress).unwrap();
    check_pod5(&back, &runs, &expected);
}

/// Enough reads that one window's signal is fetched as many parallel slices,
/// from a POD5 with no sidecar, so the reader's lazy signal-footer parse is
/// first reached from the fan-out (it once deadlocked there).
#[test]
fn many_reads_fetch_in_parallel_slices() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = StdRng::seed_from_u64(7);
    let ra = run("acqA", (-4096, 4095), 4000, "a");
    let cases: Vec<Case> = (0..2000u32)
        .map(|n| {
            let sig = walk(&mut rng, 20 + (n as usize % 300));
            Case {
                read: read(
                    &mut rng,
                    n + 1,
                    0,
                    "rna004",
                    EndReason::SignalPositive,
                    &sig,
                ),
                signal: sig,
                acq: "acqA".into(),
            }
        })
        .collect();
    let pod5 = dir.path().join("many.pod5");
    write_pod5(&pod5, std::slice::from_ref(&ra), &cases);
    let blow5 = dir.path().join("many.blow5");
    let o = ConvertOptions {
        record: RecordCompression::Zstd,
        ..Default::default()
    };
    let rep = pod5_to_slow5(&[pod5], &blow5, &o, &no_progress).unwrap();
    assert_eq!(rep.reads_written, cases.len() as u64);
    let back = dir.path().join("back.pod5");
    slow5_to_pod5(&[blow5], &back, &o, &no_progress).unwrap();
    check_pod5(&back, &[ra], &cases.iter().collect::<Vec<_>>());
}

#[test]
fn run_info_table_order_matches_dictionary() {
    let dir = tempfile::tempdir().unwrap();
    let (inputs, _runs, fa, fb) = synthetic(dir.path());
    let blow5 = dir.path().join("o.blow5");
    let o = ConvertOptions::default();
    pod5_to_slow5(&inputs, &blow5, &o, &no_progress).unwrap();
    let back = dir.path().join("o.pod5");
    slow5_to_pod5(&[blow5], &back, &o, &no_progress).unwrap();

    let r = Reader::open(&back).unwrap();
    let runs = r.run_infos().to_vec();
    let expected: HashMap<Uuid, &str> = fa
        .iter()
        .chain(fb.iter())
        .map(|c| (c.read.read_id, c.acq.as_str()))
        .collect();
    let mut seen = 0;
    for batch in r.read_batches().unwrap() {
        let batch = batch.unwrap();
        let col = batch.column_by_name("run_info").expect("run_info column");
        let dict = col
            .as_any()
            .downcast_ref::<DictionaryArray<Int16Type>>()
            .expect("dictionary column");
        let values = dict
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let ids = ReadsBatchView::new(&batch, false).unwrap();
        for row in 0..batch.num_rows() {
            let key = dict.keys().value(row) as usize;
            let table_string = values.value(key);
            assert_eq!(
                runs[key].acquisition_id, table_string,
                "table order == dictionary order"
            );
            assert_eq!(expected[&ids.read_id(row).unwrap()], table_string);
            seen += 1;
        }
    }
    assert_eq!(seen, fa.len() + fb.len());
}

#[test]
fn duplicate_read_ids_are_skipped_and_counted() {
    let dir = tempfile::tempdir().unwrap();
    let (inputs, _runs, fa, fb) = synthetic(dir.path());
    // The same two files again: every read is a duplicate of the first pass.
    let doubled: Vec<PathBuf> = inputs.iter().chain(inputs.iter()).cloned().collect();
    let o = ConvertOptions::default();
    let blow5 = dir.path().join("d.blow5");
    let rep = pod5_to_slow5(&doubled, &blow5, &o, &no_progress).unwrap();
    let n = (fa.len() + fb.len()) as u64;
    assert_eq!(rep.reads_written, n);
    assert_eq!(rep.duplicates_skipped, n);
    assert!(rep.warnings.iter().any(|(m, _)| m.contains("duplicate")));

    // And on the way back.
    let back = dir.path().join("d.pod5");
    let rep = slow5_to_pod5(&[blow5.clone(), blow5], &back, &o, &no_progress).unwrap();
    assert_eq!(rep.reads_written, n);
    assert_eq!(rep.duplicates_skipped, n);
    assert_eq!(Reader::open(&back).unwrap().read_count().unwrap() as u64, n);
}

#[test]
fn ex_zd_rejects_empty_signal_naming_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = StdRng::seed_from_u64(1);
    let sig = vec![1i16, 2, 3];
    let normal = read(&mut rng, 0, 0, "p", EndReason::Unknown, &sig);
    let empty = read(&mut rng, 1, 0, "p", EndReason::Unknown, &[]);
    let id = empty.read_id;
    let p = dir.path().join("e.pod5");
    write_pod5(
        &p,
        &[run("acq", (0, 2047), 4000, "x")],
        &[
            Case {
                read: normal,
                signal: sig,
                acq: "acq".into(),
            },
            Case {
                read: empty,
                signal: vec![],
                acq: "acq".into(),
            },
        ],
    );
    let o = ConvertOptions {
        signal: SignalCompression::ExZd,
        ..Default::default()
    };
    let out = dir.path().join("e.blow5");
    let err = pod5_to_slow5(std::slice::from_ref(&p), &out, &o, &no_progress).unwrap_err();
    assert!(err.to_string().contains(&id.to_string()), "{err}");
    assert!(!out.exists(), "no partial output");
    // svb-zd handles it.
    pod5_to_slow5(&[p], &out, &ConvertOptions::default(), &no_progress).unwrap();
}

#[test]
fn inconsistent_digitisation_in_run_is_error() {
    let dir = tempfile::tempdir().unwrap();
    let r = run("acq", (0, 2047), 4000, "x");
    let w = Warnings::new();
    let header = header_for_pod5(&[(r.clone(), PoreType::from("p"))], &w).unwrap();
    let path = dir.path().join("bad.blow5");
    let mut writer = Blow5Writer::create(
        &path,
        &header,
        RecordCompression::Zlib,
        SignalCompression::SvbZd,
        WriterOpts::default(),
    )
    .unwrap();
    let mut rng = StdRng::seed_from_u64(3);
    let mut scratch = EncodeScratch::default();
    let mut second_id = String::new();
    for i in 0..2u32 {
        let rd = read(&mut rng, i, 0, "p", EndReason::Unknown, &[1, 2, 3]);
        let mut run_i = r.clone();
        if i == 1 {
            run_i.adc_min = -4096;
            run_i.adc_max = 4095;
        }
        let rec = record_from_pod5(&rd, vec![1, 2, 3], 0, &run_i).unwrap();
        second_id = rec.read_id.clone();
        let bytes = encode_record(
            &rec,
            &header,
            RecordCompression::Zlib,
            SignalCompression::SvbZd,
            &mut scratch,
        )
        .unwrap();
        writer.write_encoded(&rec.read_id, &bytes).unwrap();
    }
    writer.finish().unwrap();
    let out = dir.path().join("bad.pod5");
    let err = slow5_to_pod5(&[path], &out, &ConvertOptions::default(), &no_progress).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("bad.blow5") && msg.contains(&second_id),
        "{msg}"
    );
    assert!(!out.exists());
}

#[test]
fn empty_pod5_writes_valid_empty_blow5() {
    let dir = tempfile::tempdir().unwrap();
    let o = ConvertOptions::default();
    // With a run but no reads, and with neither.
    for (name, runs) in [
        ("with_run", vec![run("acq", (0, 2047), 4000, "x")]),
        ("no_runs", vec![]),
    ] {
        let p = dir.path().join(format!("{name}.pod5"));
        write_pod5(&p, &runs, &[]);
        let out = dir.path().join(format!("{name}.blow5"));
        let rep = pod5_to_slow5(&[p], &out, &o, &no_progress).unwrap();
        assert_eq!(rep.reads_written, 0);
        let mut b = Blow5Reader::open(&out).unwrap();
        assert!(!b.header().read_groups.is_empty());
        assert!(b.next_raw_batch(10, 1 << 20).unwrap().is_empty());
        drop(b);
        let back = dir.path().join(format!("{name}_back.pod5"));
        // A POD5 cannot be written without any signal; the error says so.
        let err = slow5_to_pod5(&[out], &back, &o, &no_progress).unwrap_err();
        assert!(err.to_string().contains("no signal"), "{err}");
        assert!(!back.exists());
    }
}

#[test]
fn slow5_to_slow5_recodes_without_changing_records() {
    let dir = tempfile::tempdir().unwrap();
    let (inputs, _runs, fa, fb) = synthetic(dir.path());
    let a = dir.path().join("a.blow5");
    pod5_to_slow5(&inputs, &a, &ConvertOptions::default(), &no_progress).unwrap();
    let b = dir.path().join("b.blow5");
    let o = ConvertOptions {
        record: RecordCompression::Zstd,
        signal: SignalCompression::ExZd,
        index: true,
        ..Default::default()
    };
    let rep = slow5_to_slow5(&a, &b, &o, &no_progress).unwrap();
    assert_eq!(rep.reads_written, (fa.len() + fb.len()) as u64);
    assert!(dir.path().join("b.blow5.idx").exists());
    assert_eq!(
        Blow5Reader::open(&b).unwrap().compression(),
        (o.record, o.signal)
    );

    let decode = |p: &Path| {
        let mut r = Blow5Reader::open(p).unwrap();
        let (rc, sc) = r.compression();
        let h = r.header().clone();
        let mut s = DecodeScratch::default();
        let mut out = Vec::new();
        loop {
            let raws = r.next_raw_batch(100, 1 << 20).unwrap();
            if raws.is_empty() {
                break;
            }
            for raw in raws {
                out.push(decode_record(&raw, &h, rc, sc, &mut s).unwrap());
            }
        }
        (h, out)
    };
    let (ha, ra) = decode(&a);
    let (hb, rb) = decode(&b);
    assert_eq!(ha.read_groups, hb.read_groups);
    assert_eq!(ha.aux, hb.aux);
    assert_eq!(ra.len(), rb.len());
    for (x, y) in ra.iter().zip(&rb) {
        assert_eq!(x.read_id, y.read_id);
        assert_eq!(x.signal, y.signal);
    }
}

#[test]
fn blue_crab_fixture_to_pod5() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../escapepod-classify/tests/fixtures/trna_reads.pod5");
    if !oracle.exists() {
        eprintln!("skipping: oracle POD5 {} is absent", oracle.display());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bc.pod5");
    let rep = slow5_to_pod5(
        &[fixtures.join("bc_zlib_svbzd.blow5")],
        &out,
        &ConvertOptions::default(),
        &no_progress,
    )
    .unwrap();
    assert_eq!(rep.reads_written, 8);

    let o = Reader::open(&oracle).unwrap();
    let oracle_reads: HashMap<Uuid, ReadData> = o
        .collect_all_reads()
        .unwrap()
        .into_iter()
        .map(|r| (r.read_id, r))
        .collect();
    let g = Reader::open(&out).unwrap();
    let got_reads = g.collect_all_reads().unwrap();
    assert_eq!(got_reads.len(), 8);
    for got in &got_reads {
        let exp = &oracle_reads[&got.read_id];
        assert_eq!(
            g.get_signal(&got.signal_rows).unwrap(),
            o.get_signal(&exp.signal_rows).unwrap(),
            "{}",
            got.read_id
        );
        assert_eq!(got.read_number, exp.read_number);
        assert_eq!(got.channel, exp.channel);
        assert_eq!(got.well, exp.well);
        assert_eq!(got.start_sample, exp.start_sample);
        assert_eq!(got.end_reason, exp.end_reason);
        assert!(same_f32(got.median_before, exp.median_before));
        assert!(same_f32(got.calibration_offset, exp.calibration_offset));
        assert!(same_f32(got.calibration_scale, exp.calibration_scale));
    }
    // Run info reconstructed from blue-crab's flat header.
    let (gr, or) = (&g.run_infos()[0], &o.run_infos()[0]);
    assert_eq!(gr.acquisition_id, or.acquisition_id);
    assert_eq!(gr.acquisition_start_time, or.acquisition_start_time);
    assert_eq!(
        (gr.adc_min, gr.adc_max, gr.sample_rate),
        (or.adc_min, or.adc_max, or.sample_rate)
    );
    assert_eq!(gr.flow_cell_id, or.flow_cell_id);
    assert_eq!(gr.sample_id, or.sample_id);
    assert_eq!(gr.experiment_name, or.experiment_name);
    assert_eq!(gr.protocol_name, or.protocol_name);
    assert_eq!(gr.sequencing_kit, or.sequencing_kit);
    assert_eq!(gr.software, or.software);
    assert_eq!(gr.sequencer_position, or.sequencer_position);
    assert_eq!(
        gr.context_tags.get("sequencing_kit"),
        or.context_tags.get("sequencing_kit")
    );
}
