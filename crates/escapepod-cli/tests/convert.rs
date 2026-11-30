// SPDX-License-Identifier: MIT

//! `escpod convert` against the real binary: POD5 <-> BLOW5/SLOW5 identity on
//! the tracked fixture, the slow5tools foreign fixtures, and the refusals.

#![cfg(feature = "cli")]

mod common;

use common::{assert_ok, fixture_pod5, run};
use escapepod_signal::pod5::{ALL_FIELDS, Reader};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn view_sorted(p: &Path) -> Vec<String> {
    let include = ALL_FIELDS.join(",");
    let out = assert_ok(&["view", s(p), "--include", &include]);
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let header = lines.remove(0);
    lines.sort();
    lines.insert(0, header);
    lines
}

fn assert_same_pod5(a: &Path, b: &Path) {
    assert_eq!(view_sorted(a), view_sorted(b), "view output differs");
    let (ra, rb) = (Reader::open(a).unwrap(), Reader::open(b).unwrap());
    let sig = |r: &Reader| -> HashMap<_, _> {
        r.collect_all_reads()
            .unwrap()
            .into_iter()
            .map(|x| (x.read_id, r.get_signal(&x.signal_rows).unwrap()))
            .collect()
    };
    assert_eq!(sig(&ra), sig(&rb), "signal differs");
    // Maps are HashMaps: Debug-format with the maps sorted.
    let norm = |r: &Reader| -> Vec<String> {
        r.run_infos()
            .iter()
            .map(|x| {
                let ctx: std::collections::BTreeMap<_, _> = x.context_tags.iter().collect();
                let trk: std::collections::BTreeMap<_, _> = x.tracking_id.iter().collect();
                let mut y = x.clone();
                y.context_tags.clear();
                y.tracking_id.clear();
                format!("{y:?} {ctx:?} {trk:?}")
            })
            .collect()
    };
    assert_eq!(norm(&ra), norm(&rb), "run_infos differ");
}

#[test]
fn convert_pod5_blow5_pod5_identity() {
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_pod5();
    let combos: [(&str, &str, &str); 4] = [
        ("zlib", "svb-zd", "blow5"),
        ("zstd", "ex-zd", "blow5"),
        ("none", "none", "blow5"),
        ("", "", "slow5"),
    ];
    for (i, (rc, sc, ext)) in combos.iter().enumerate() {
        let mid = dir.path().join(format!("m{i}.{ext}"));
        let back = dir.path().join(format!("b{i}.pod5"));
        if rc.is_empty() {
            assert_ok(&["convert", s(&src), "-o", s(&mid)]);
        } else {
            assert_ok(&["convert", s(&src), "-o", s(&mid), "-c", rc, "-s", sc]);
        }
        assert_ok(&["convert", s(&mid), "-o", s(&back)]);
        assert_same_pod5(&src, &back);
    }
}

#[test]
fn convert_reads_slow5tools_fixture() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("escapepod-slow5/tests/fixtures");
    if !fixtures.exists() {
        eprintln!("skipping: {} is absent", fixtures.display());
        return;
    }
    // Oracle: the ASCII dump slow5tools wrote.
    let text = std::fs::read_to_string(fixtures.join("s5t_view.slow5")).unwrap();
    let oracle: HashMap<String, Vec<i16>> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with('@') && !l.is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (
                f[0].to_string(),
                f[7].split(',').map(|x| x.parse().unwrap()).collect(),
            )
        })
        .collect();
    assert_eq!(oracle.len(), 8);

    let dir = tempfile::tempdir().unwrap();
    let mut n = 0;
    for entry in std::fs::read_dir(&fixtures).unwrap() {
        let p = entry.unwrap().path();
        if !p.extension().is_some_and(|e| e == "blow5") {
            continue;
        }
        let out = dir.path().join(format!("{n}.pod5"));
        n += 1;
        assert_ok(&["convert", s(&p), "-o", s(&out)]);
        let r = Reader::open(&out).unwrap();
        let reads = r.collect_all_reads().unwrap();
        assert_eq!(reads.len(), 8, "{}", p.display());
        for rd in reads {
            let want = &oracle[&rd.read_id.hyphenated().to_string()];
            assert_eq!(
                &r.get_signal(&rd.signal_rows).unwrap(),
                want,
                "{}",
                p.display()
            );
        }
    }
    assert!(n >= 5, "expected every committed fixture, saw {n}");
}

fn stderr(args: &[&str]) -> String {
    let out = run(args);
    assert!(!out.status.success(), "expected failure: {args:?}");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn convert_refuses_pod5_to_pod5() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o.pod5");
    let e = stderr(&["convert", s(&fixture_pod5()), "-o", s(&out)]);
    assert!(e.contains("escpod merge"), "{e}");
    assert!(!out.exists());
}

#[test]
fn convert_refuses_mixed_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let b = dir.path().join("a.blow5");
    assert_ok(&["convert", s(&fixture_pod5()), "-o", s(&b)]);
    let out = dir.path().join("o.blow5");
    let e = stderr(&["convert", s(&fixture_pod5()), s(&b), "-o", s(&out)]);
    assert!(e.contains("mix"), "{e}");
}

#[test]
fn convert_compression_flags_require_blow5_output() {
    let dir = tempfile::tempdir().unwrap();
    for (flag, val, ext) in [("-c", "zstd", "slow5"), ("-s", "ex-zd", "slow5")] {
        let out = dir.path().join(format!("o.{ext}"));
        let e = stderr(&["convert", s(&fixture_pod5()), "-o", s(&out), flag, val]);
        assert!(e.contains(".blow5 output only"), "{e}");
    }
    let b = dir.path().join("a.blow5");
    assert_ok(&["convert", s(&fixture_pod5()), "-o", s(&b)]);
    let out = dir.path().join("o.pod5");
    let e = stderr(&["convert", s(&b), "-o", s(&out), "-c", "zlib"]);
    assert!(e.contains(".blow5 output only"), "{e}");
}

#[test]
fn convert_bad_magic_error_names_file() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("garbage.blow5");
    std::fs::write(&bad, b"this is not a blow5 file at all, not even close").unwrap();
    let out = dir.path().join("o.pod5");
    let e = stderr(&["convert", s(&bad), "-o", s(&out)]);
    assert!(e.contains("garbage.blow5"), "{e}");
    assert!(!out.exists());
}

#[test]
fn convert_truncated_input_error_names_file() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.blow5");
    assert_ok(&["convert", s(&fixture_pod5()), "-o", s(&good)]);
    let bytes = std::fs::read(&good).unwrap();
    let cut = dir.path().join("cut.blow5");
    std::fs::write(&cut, &bytes[..bytes.len() * 2 / 3]).unwrap();
    let out = dir.path().join("o.pod5");
    let e = stderr(&["convert", s(&cut), "-o", s(&out)]);
    assert!(e.contains("cut.blow5"), "{e}");
    assert!(!out.exists(), "partial output left behind");
}

#[test]
fn convert_index_flag_writes_idx() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a.blow5");
    assert_ok(&["convert", s(&fixture_pod5()), "-o", s(&out), "--index"]);
    let idx = dir.path().join("a.blow5.idx");
    assert!(idx.exists());
    // Without the flag, no index.
    let out2 = dir.path().join("b.blow5");
    assert_ok(&["convert", s(&fixture_pod5()), "-o", s(&out2)]);
    assert!(!dir.path().join("b.blow5.idx").exists());
}

#[test]
fn convert_directory_input() {
    let dir = tempfile::tempdir().unwrap();
    let pod = dir.path().join("pod5s");
    std::fs::create_dir(&pod).unwrap();
    std::fs::copy(fixture_pod5(), pod.join("reads.pod5")).unwrap();
    let b = dir.path().join("o.blow5");
    assert_ok(&["convert", s(&pod), "-o", s(&b)]);

    let blows: PathBuf = dir.path().join("blows");
    std::fs::create_dir(&blows).unwrap();
    std::fs::copy(&b, blows.join("x.blow5")).unwrap();
    let back = dir.path().join("o.pod5");
    assert_ok(&["convert", s(&blows), "-o", s(&back)]);
    assert_same_pod5(&fixture_pod5(), &back);
}
