//! `Dataset::batches`: every read once, in ascending file order, optionally
//! narrowed to a read-id set.
//!
//! These files are small, so `Dataset::open` warms each one's read index and
//! the filter here is planned from it. The path that matters for a file too
//! large to warm — no index, no sidecar — needs `ESCAPEPOD_AUTOINDEX_MAX=0`
//! and so lives in its own binary, `test_dataset_batches_unindexed.rs`.

mod common;

use std::collections::HashSet;

use escapepod_pod5::{Dataset, Uuid};

use common::{FILES, READS_PER_FILE, batches_fixture, walk_batches, wanted_ids};

#[test]
fn dataset_batches_yield_every_read_in_file_order() {
    let (tmp, _paths, ids) = batches_fixture();
    let dataset = Dataset::open(tmp.path()).unwrap();
    let seen = walk_batches(&dataset, None);

    assert_eq!(seen.iter().map(|s| s.2).collect::<Vec<_>>(), ids);
    let order: Vec<(usize, usize)> = seen.iter().map(|s| (s.0, s.1)).collect();
    assert!(order.is_sorted(), "batches must ascend by (file, batch)");
    assert_eq!(seen.last().unwrap().0, FILES - 1);
    assert_eq!(seen.last().unwrap().1, READS_PER_FILE.div_ceil(5) - 1);
}

#[test]
fn dataset_batches_filter_by_read_ids_from_a_resident_index() {
    let (_tmp, paths, ids) = batches_fixture();
    let dataset = Dataset::open_with(&paths, false, ".pod5").unwrap();
    let want = wanted_ids(&ids);
    let seen = walk_batches(&dataset, Some(&want));

    let expected: Vec<Uuid> = ids.iter().copied().filter(|i| want.contains(i)).collect();
    assert_eq!(seen.iter().map(|s| s.2).collect::<Vec<_>>(), expected);
    let order: Vec<(usize, usize)> = seen.iter().map(|s| (s.0, s.1)).collect();
    assert!(order.is_sorted(), "batches must ascend by (file, batch)");

    // An empty set and a set of strangers select nothing, quietly.
    assert!(walk_batches(&dataset, Some(&HashSet::new())).is_empty());
    let strangers: HashSet<Uuid> = [Uuid::from_u128(1), Uuid::from_u128(2)].into();
    assert!(walk_batches(&dataset, Some(&strangers)).is_empty());
}
