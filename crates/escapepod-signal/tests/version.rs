// SPDX-License-Identifier: MIT

//! `escapepod_signal::VERSION` is what a crate that links this one statically
//! records as provenance (rnabioco/escapepod-rs#573).

#[test]
fn version_is_this_crates_own() {
    // An integration test is compiled with the package's own environment, so
    // this is the manifest version seen from outside the library.
    assert_eq!(escapepod_signal::VERSION, env!("CARGO_PKG_VERSION"));

    let core = escapepod_signal::VERSION
        .split(['-', '+'])
        .next()
        .unwrap_or_default();
    let parts: Vec<&str> = core.split('.').collect();
    assert_eq!(parts.len(), 3, "{:?}", escapepod_signal::VERSION);
    assert!(parts.iter().all(|p| p.parse::<u64>().is_ok()));
}
