//! `Dataset::batches` with a read-id set on files that have **no** read index
//! and no `.p5s` sidecar: the filter must answer by walking, never by building
//! an index first.
//!
//! Its own test binary on purpose, like `test_autoindex_max.rs`: it sets the
//! process-global `ESCAPEPOD_AUTOINDEX_MAX=0` so that opening these small
//! fixtures skips the index warm-up, exactly as opening a file above the
//! default threshold does.

mod common;

use std::collections::HashSet;

use escapepod_pod5::sidecar::sidecar_path;
use escapepod_pod5::{Dataset, Reader, Uuid, autoindex_max};

use common::{batches_fixture, walk_batches, wanted_ids};

#[test]
fn dataset_batches_filter_by_read_ids_without_building_an_index() {
    // SAFETY: the only test in this binary, so no other thread reads the
    // environment while it is written.
    unsafe { std::env::set_var("ESCAPEPOD_AUTOINDEX_MAX", "0") };
    assert_eq!(autoindex_max(), 0);

    let (_tmp, paths, ids) = batches_fixture();
    let dataset = Dataset::open_with(&paths, false, ".pod5").unwrap();
    let want = wanted_ids(&ids);
    let scanned = walk_batches(&dataset, Some(&want));

    let expected: Vec<Uuid> = ids.iter().copied().filter(|i| want.contains(i)).collect();
    assert_eq!(scanned.iter().map(|s| s.2).collect::<Vec<_>>(), expected);
    let order: Vec<(usize, usize)> = scanned.iter().map(|s| (s.0, s.1)).collect();
    assert!(order.is_sorted(), "batches must ascend by (file, batch)");

    // The whole point: no `.p5s`, and still no file had its read-id column
    // scanned into an index to answer the filter.
    for i in 0..dataset.file_count() {
        let reader = dataset.reader_at(i).unwrap();
        assert!(!reader.has_sidecar_index());
        assert!(
            reader.read_index_if_built().is_none(),
            "file {i}: the filter built a read index"
        );
    }
    assert!(walk_batches(&dataset, Some(&HashSet::new())).is_empty());
    let strangers: HashSet<Uuid> = [Uuid::from_u128(1), Uuid::from_u128(2)].into();
    assert!(walk_batches(&dataset, Some(&strangers)).is_empty());

    // The same reads again, with a sidecar beside the middle file only (written
    // before the dataset opens it): that file is planned from its sidecar, its
    // neighbours are still walked, and the answer does not change.
    let (_tmp2, paths2, ids2) = batches_fixture();
    assert_eq!(ids2, ids);
    Reader::open(&paths2[1])
        .unwrap()
        .build_and_write_index(sidecar_path(&paths2[1]))
        .unwrap();
    let mixed = Dataset::open_with(&paths2, false, ".pod5").unwrap();
    assert!(mixed.reader_at(1).unwrap().has_sidecar_index());
    assert_eq!(walk_batches(&mixed, Some(&want)), scanned);
    assert!(mixed.reader_at(0).unwrap().read_index_if_built().is_none());
    assert!(mixed.reader_at(2).unwrap().read_index_if_built().is_none());
}
