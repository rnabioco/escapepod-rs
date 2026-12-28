// SPDX-License-Identifier: MIT

//! What the binary says about itself: each subcommand's own help text, and
//! `-v` reaching every workspace crate's debug lines.

#![cfg(feature = "cli")]

mod common;

use common::{assert_ok, fixture_pod5};

#[test]
fn each_subcommand_is_described_by_its_own_doc_comment() {
    let out = assert_ok(&["--help"]);
    let help = String::from_utf8(out.stdout).unwrap();
    let line = |name: &str| {
        help.lines()
            .find(|l| l.split_whitespace().next() == Some(name))
            .unwrap_or_else(|| panic!("no `{name}` in:\n{help}"))
            .to_string()
    };
    assert!(line("classify").contains("tRNA charging"), "{help}");
    assert!(!help.contains("rebuild with"), "{help}");
}

#[test]
fn verbose_reaches_the_slow5_crate() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out.blow5");
    let run = assert_ok(&[
        "-v",
        "convert",
        fixture_pod5().to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    let log = String::from_utf8(run.stderr).unwrap();
    assert!(log.contains("convert pipeline"), "{log}");
}
