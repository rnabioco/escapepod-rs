//! Interop with files written by foreign tools (blue-crab, slow5tools).
//! Provenance and regeneration: `tests/fixtures/README.md`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use escapepod_pod5::Durability;
use escapepod_slow5::ascii::{AsciiReader, AsciiWriter, format_record_line, parse_record_line};
use escapepod_slow5::blow5::{
    Blow5Reader, Blow5Writer, DecodeScratch, EncodeScratch, RawRecord, WriterOpts, decode_record,
    encode_record,
};
use escapepod_slow5::idx::{IdxEntry, write_idx};
use escapepod_slow5::record::{AuxValue, Slow5Record};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Every binary fixture. `s5t_zstd_exzd.blow5` is absent: see the README.
const BINARY: [&str; 5] = [
    "bc_zlib_svbzd.blow5",
    "s5t_zlib_none.blow5",
    "s5t_zstd_svbzd.blow5",
    "s5t_none_svbzd.blow5",
    "s5t_none_exzd.blow5",
];

/// A minimal ASCII SLOW5 splitter, deliberately independent of the crate.
struct Ascii {
    attrs: BTreeMap<String, Vec<String>>,
    types: Vec<String>,
    names: Vec<String>,
    records: Vec<Vec<String>>,
}

fn parse_ascii(path: &Path) -> Ascii {
    let text = std::fs::read_to_string(path).unwrap();
    assert!(text.ends_with('\n'));
    let mut a = Ascii {
        attrs: BTreeMap::new(),
        types: vec![],
        names: vec![],
        records: vec![],
    };
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if let Some(name) = f[0].strip_prefix('@') {
            a.attrs.insert(
                name.to_string(),
                f[1..].iter().map(|s| s.to_string()).collect(),
            );
        } else if f[0] == "#slow5_version" || f[0] == "#num_read_groups" {
        } else if f[0] == "#char*" {
            a.types = f.iter().map(|s| s.to_string()).collect();
        } else if f[0] == "#read_id" {
            a.names = f.iter().map(|s| s.to_string()).collect();
        } else {
            a.records.push(f.iter().map(|s| s.to_string()).collect());
        }
    }
    a
}

fn read_records(path: &Path) -> (Blow5Reader, Vec<(RawRecord, Slow5Record)>) {
    let mut r = Blow5Reader::open(path).unwrap();
    let (rc, sc) = r.compression();
    let h = r.header().clone();
    let mut scratch = DecodeScratch::default();
    let mut out = Vec::new();
    loop {
        let batch = r.next_raw_batch(3, 1 << 20).unwrap();
        if batch.is_empty() {
            break;
        }
        for raw in batch {
            let rec = decode_record(&raw, &h, rc, sc, &mut scratch)
                .map_err(|e| e.with_path(path))
                .unwrap();
            out.push((raw, rec));
        }
    }
    (r, out)
}

fn close(a: f64, b: f64, what: &str) {
    let tol = 5e-7 + f64::EPSILON * a.abs().max(b.abs()) * 4.0;
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

/// Compare one aux value with its ASCII form.
fn check_aux(ty: &str, v: &AuxValue, field: &str, what: &str) {
    let int = |sentinel: i128, got: i128| {
        if field == "." {
            assert_eq!(got, sentinel, "{what}: sentinel");
        } else {
            assert_eq!(field.parse::<i128>().unwrap(), got, "{what}");
        }
    };
    let float = |got: f64| {
        if field == "." {
            assert!(got.is_nan(), "{what}: expected NaN");
        } else {
            close(field.parse::<f64>().unwrap(), got, what);
        }
    };
    match v {
        AuxValue::I8(x) => int(i8::MAX.into(), (*x).into()),
        AuxValue::I16(x) => int(i16::MAX.into(), (*x).into()),
        AuxValue::I32(x) => int(i32::MAX.into(), (*x).into()),
        AuxValue::I64(x) => int(i64::MAX.into(), (*x).into()),
        AuxValue::U8(x) => int(u8::MAX.into(), (*x).into()),
        AuxValue::U16(x) => int(u16::MAX.into(), (*x).into()),
        AuxValue::U32(x) => int(u32::MAX.into(), (*x).into()),
        AuxValue::U64(x) => int(u64::MAX.into(), (*x).into()),
        AuxValue::Enum(x) => {
            assert!(ty.starts_with("enum{"), "{what}");
            int(255, (*x).into());
        }
        AuxValue::F32(x) => float((*x).into()),
        AuxValue::F64(x) => float(*x),
        AuxValue::Str(s) => {
            let want = if field == "." { "" } else { field };
            assert_eq!(std::str::from_utf8(s).unwrap(), want, "{what}");
        }
        other => panic!("{what}: fixture has no {other:?} field"),
    }
}

#[test]
fn reads_every_slow5tools_fixture() {
    let ascii = parse_ascii(&fixtures().join("s5t_view.slow5"));
    assert_eq!(ascii.records.len(), 8);
    for name in BINARY {
        let path = fixtures().join(name);
        let (reader, recs) = read_records(&path);
        let h = reader.header();
        assert_eq!(recs.len(), ascii.records.len(), "{name}");

        // Header attributes: same keys, same values ('.' reads as "").
        assert_eq!(h.read_groups.len(), 1, "{name}");
        let keys: Vec<&String> = h.read_groups[0].keys().collect();
        let want_keys: Vec<&String> = ascii.attrs.keys().collect();
        assert_eq!(keys, want_keys, "{name}: attribute keys");
        for (k, v) in &h.read_groups[0] {
            let want = &ascii.attrs[k][0];
            assert_eq!(v, if want == "." { "" } else { want }, "{name}: @{k}");
        }

        // Aux schema.
        let types: Vec<String> = h.aux.iter().map(|f| f.ty.type_str()).collect();
        assert_eq!(types, ascii.types[8..], "{name}: aux types");
        let names: Vec<&str> = h.aux.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ascii.names[8..], "{name}: aux names");

        for ((_, rec), line) in recs.iter().zip(&ascii.records) {
            let what = format!("{name} {}", rec.read_id);
            assert_eq!(rec.read_id, line[0], "{what}");
            assert_eq!(rec.read_group.to_string(), line[1], "{what}");
            close(rec.digitisation, line[2].parse().unwrap(), &what);
            close(rec.offset, line[3].parse().unwrap(), &what);
            close(rec.range, line[4].parse().unwrap(), &what);
            close(rec.sampling_rate, line[5].parse().unwrap(), &what);
            assert_eq!(rec.signal.len().to_string(), line[6], "{what}: len");
            let signal: Vec<i16> = line[7].split(',').map(|s| s.parse().unwrap()).collect();
            assert_eq!(rec.signal, signal, "{what}: signal");
            assert_eq!(rec.aux.len(), line.len() - 8, "{what}");
            for (i, v) in rec.aux.iter().enumerate() {
                check_aux(&types[i], v, &line[8 + i], &format!("{what} {}", names[i]));
            }
        }
    }
}

#[test]
fn rewrite_uncompressed_fixtures_byte_identical() {
    for name in ["s5t_none_svbzd.blow5", "s5t_none_exzd.blow5"] {
        let path = fixtures().join(name);
        let (reader, recs) = read_records(&path);
        let (rc, sc) = reader.compression();
        let h = reader.header().clone();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join(name);
        let mut w = Blow5Writer::create(&out, &h, rc, sc, WriterOpts::default()).unwrap();
        let mut scratch = EncodeScratch::default();
        for (_, rec) in &recs {
            let bytes = encode_record(rec, &h, rc, sc, &mut scratch).unwrap();
            w.write_encoded(&rec.read_id, &bytes).unwrap();
        }
        w.finish().unwrap();
        assert_eq!(
            std::fs::read(&out).unwrap(),
            std::fs::read(&path).unwrap(),
            "{name}: rewrite differs from slow5tools' bytes"
        );
    }
}

#[test]
fn idx_matches_slow5tools_index() {
    let path = fixtures().join("bc_zlib_svbzd.blow5");
    let (reader, recs) = read_records(&path);
    let entries: Vec<IdxEntry> = recs
        .iter()
        .map(|(raw, rec)| IdxEntry {
            read_id: rec.read_id.clone(),
            offset: raw.offset,
            size: 8 + raw.bytes.len() as u64,
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("ours.idx");
    write_idx(&out, reader.header().version, &entries, Durability::None).unwrap();
    assert_eq!(
        std::fs::read(&out).unwrap(),
        std::fs::read(fixtures().join("bc_zlib_svbzd.blow5.idx")).unwrap()
    );
}

fn read_ascii(path: &Path) -> (escapepod_slow5::header::Slow5Header, Vec<Slow5Record>) {
    let mut r = AsciiReader::open(path).unwrap();
    let h = r.header().clone();
    let mut out = Vec::new();
    loop {
        let lines = r.next_lines(3).unwrap();
        if lines.is_empty() {
            break;
        }
        for l in lines {
            out.push(
                parse_record_line(&l, &h)
                    .map_err(|e| e.with_path(path))
                    .unwrap(),
            );
        }
    }
    (h, out)
}

/// Two aux values agree: floats within the `%f` quantum (NaN with NaN), the
/// rest exactly.
fn aux_close(a: &AuxValue, b: &AuxValue, what: &str) {
    match (a, b) {
        (AuxValue::F32(x), AuxValue::F32(y)) => {
            assert!(
                x.is_nan() && y.is_nan() || (f64::from(*x) - f64::from(*y)).abs() < 1e-6,
                "{what}"
            );
        }
        (AuxValue::F64(x), AuxValue::F64(y)) => {
            assert!(x.is_nan() && y.is_nan() || (x - y).abs() < 1e-6, "{what}");
        }
        _ => assert_eq!(a, b, "{what}"),
    }
}

#[test]
fn ascii_fixture_matches_binary_fixtures() {
    let (ah, arecs) = read_ascii(&fixtures().join("s5t_view.slow5"));
    assert_eq!(arecs.len(), 8);
    for name in BINARY {
        let (reader, recs) = read_records(&fixtures().join(name));
        let bh = reader.header();
        assert_eq!(ah.read_groups, bh.read_groups, "{name}: attributes");
        assert_eq!(ah.aux, bh.aux, "{name}: aux schema");
        assert_eq!(recs.len(), arecs.len(), "{name}");
        for ((_, b), a) in recs.iter().zip(&arecs) {
            let what = format!("{name} {}", b.read_id);
            assert_eq!(a.read_id, b.read_id, "{what}");
            assert_eq!(a.read_group, b.read_group, "{what}");
            assert_eq!(a.signal, b.signal, "{what}: signal");
            close(a.digitisation, b.digitisation, &what);
            close(a.offset, b.offset, &what);
            close(a.range, b.range, &what);
            close(a.sampling_rate, b.sampling_rate, &what);
            assert_eq!(a.aux.len(), b.aux.len(), "{what}");
            for (x, y) in a.aux.iter().zip(&b.aux) {
                aux_close(x, y, &what);
            }
        }
    }
}

#[test]
fn ascii_rewrite_reads_back_identically() {
    let (h, recs) = read_ascii(&fixtures().join("s5t_view.slow5"));
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("rewrite.slow5");
    let opts = WriterOpts {
        index: true,
        ..Default::default()
    };
    let mut w = AsciiWriter::create(&out, &h, opts).unwrap();
    let mut buf = Vec::new();
    for r in &recs {
        buf.clear();
        format_record_line(r, &h, &mut buf).unwrap();
        w.write_line(&r.read_id, &buf).unwrap();
    }
    w.finish().unwrap();
    let (h2, recs2) = read_ascii(&out);
    assert_eq!(h, h2);
    assert_eq!(format!("{recs:?}"), format!("{recs2:?}"));
    // The text is stable under a second rewrite.
    let out2 = dir.path().join("rewrite2.slow5");
    let mut w = AsciiWriter::create(&out2, &h2, WriterOpts::default()).unwrap();
    for r in &recs2 {
        buf.clear();
        format_record_line(r, &h2, &mut buf).unwrap();
        w.write_line(&r.read_id, &buf).unwrap();
    }
    w.finish().unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&out2).unwrap());
}
