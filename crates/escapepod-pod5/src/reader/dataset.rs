//! A collection of POD5 files presented as one logical dataset.
//!
//! [`ReaderCache`](super::ReaderCache) solved "one indexed reader per file per
//! process"; this module solves the same problem one level up, for a
//! directory of files. A MinKNOW run is never one POD5 — every Rust consumer
//! that wants to treat a run directory as a single random-access-by-read-id
//! source had to write the directory walk and the read-id → owning-file
//! routing map itself, and until now the only place that logic existed was
//! `escapepod-python`'s `PyDatasetReader`, which is pyo3-specific and
//! unreachable from a plain Rust dependency on this crate (escapepod-rs#384).
//!
//! [`Dataset`] is that missing piece: open a file, a directory, or a mix of
//! both as one collection, and get bulk-decode and read-id routing across
//! every file in it. It never opens a file itself — every entry is fetched
//! through [`cached_reader`], the *same* process-global [`ReaderCache`] a
//! direct caller would use, so a file reachable both directly and via a
//! directory scan shares one `Arc<Reader>` and one warmed index rather than
//! two independent copies.
//!
//! [`DatasetCache`] and [`cached_dataset`] are the dataset-level analogue of
//! `ReaderCache`/`cached_reader`: same ordering guarantees, same failure
//! semantics, same canonicalized-key story — see [`DatasetCache::get`].

use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::cache::cache_key;
use super::cached_reader;
use super::file_reader::{Reader, SignalCalibration, autoindex_max};
use crate::arrow_helpers::ReadsBatchView;
use crate::error::{Error, Result};
use crate::types::{ReadData, RunInfoData, Uuid};
use crate::utils::pod5_assembler::deduplicate_run_infos;
use arrow::record_batch::RecordBatch;

/// Suffix used to match files inside a scanned directory when the caller
/// does not name one — `*.pod5` with the glob stripped to a plain suffix.
const DEFAULT_SUFFIX: &str = ".pod5";

/// Recursively collect POD5 files under `path` into `out`.
///
/// A path that is an explicit file is included regardless of `suffix` (the
/// caller named it directly); directories are scanned for entries whose file
/// name ends with `suffix`, descending into subdirectories only when
/// `recursive` is set.
fn collect_pod5(
    path: &Path,
    recursive: bool,
    suffix: &str,
    out: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            let p = entry?.path();
            if p.is_dir() {
                if recursive {
                    collect_pod5(&p, recursive, suffix, out)?;
                }
            } else if p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(suffix))
            {
                out.push(p);
            }
        }
    } else {
        // Explicit file path — include it even if it doesn't match the suffix.
        out.push(path.to_path_buf());
    }
    Ok(())
}

/// A collection of POD5 files presented as one logical dataset.
///
/// Accepts a single file, a directory (scanned for a suffix, `.pod5` by
/// default), or a mixed list of files and directories, and presents the reads
/// across every file as a single, random-access-by-read-id source — the
/// escapepod analogue of `pod5.DatasetReader`.
///
/// Every file is opened through [`cached_reader`], never through a second,
/// dataset-private cache, so a `Dataset` and a direct [`cached_reader`] call
/// on one of its files always share the same `Arc<Reader>`.
///
/// # Example
///
/// ```no_run
/// use escapepod_pod5::Dataset;
///
/// let dataset = Dataset::open("run_dir/")?;
/// println!("{} files, {} reads", dataset.file_count(), dataset.read_count()?);
/// # Ok::<(), escapepod_pod5::Error>(())
/// ```
pub struct Dataset {
    /// File path → its shared reader, in sorted, deduplicated file order.
    files: Vec<(PathBuf, Arc<Reader>)>,
    /// Lazily built map from read UUID to the index of its owning file in
    /// [`Self::files`], used to route bulk signal decode and single-read
    /// lookups to the file that holds a read. A build **failure** is cached
    /// too, by message rather than the `Error` itself (which is not
    /// `Clone`), so a persistent error on one file does not repay a full
    /// rescan of every file on each subsequent lookup.
    id_index: OnceLock<std::result::Result<HashMap<Uuid, usize>, String>>,
}

impl Dataset {
    /// Open `root` — a single file or a directory — as one dataset.
    ///
    /// A directory is scanned recursively for files whose name ends with
    /// `.pod5`. Use [`Dataset::open_with`] for a mixed file/directory list, a
    /// non-recursive scan, or a different suffix.
    pub fn open<P: AsRef<Path>>(root: P) -> Result<Self> {
        Self::open_with(std::slice::from_ref(&root), true, DEFAULT_SUFFIX)
    }

    /// Open `roots` — files and/or directories — as one dataset.
    ///
    /// Each directory in `roots` is scanned for entries whose file name ends
    /// with `suffix`, descending into subdirectories only when `recursive` is
    /// set; an explicit file is always included regardless of `suffix`. The
    /// resolved file list is sorted and deduplicated, so a file reachable
    /// both directly (in `roots`) and via a directory scan appears once.
    ///
    /// Errors if `roots` resolves to zero files — a directory of the wrong
    /// shape is a configuration mistake, not an empty-but-successful dataset.
    pub fn open_with<P: AsRef<Path>>(roots: &[P], recursive: bool, suffix: &str) -> Result<Self> {
        let mut files = Vec::new();
        for root in roots {
            collect_pod5(root.as_ref(), recursive, suffix, &mut files).map_err(|e| {
                Error::Io(std::io::Error::new(
                    e.kind(),
                    format!("scanning {}: {e}", root.as_ref().display()),
                ))
            })?;
        }
        // Sort/dedup by literal spelling first (cheap, and keeps a stable
        // "sorted" order for `paths()`), then collapse any spellings left
        // over that name the *same* file under a different name — an
        // explicit path and the same file reached via a directory scan, a
        // symlink, a `./`, … `cached_reader` would hand them the same
        // `Arc<Reader>` anyway; not deduping here double-counts the file in
        // `read_count()`, `paths()`, `read_ids()`, and `reads_by_ids()`.
        files.sort();
        files.dedup();
        let mut seen_canonical: HashSet<PathBuf> = HashSet::with_capacity(files.len());
        files.retain(|f| seen_canonical.insert(cache_key(f)));

        if files.is_empty() {
            let roots: Vec<String> = roots
                .iter()
                .map(|p| p.as_ref().display().to_string())
                .collect();
            return Err(Error::InvalidState(format!(
                "no POD5 files found matching '{suffix}' in: {roots:?}"
            )));
        }

        // Opened concurrently: each open pays a SIGBUS probe, run-info load
        // and index warm-up, all of them round trips on a network filesystem
        // that overlap across files. The results are collected in `files`
        // order and the *first* failure in that order is returned, exactly
        // what the serial loop did — rayon's own `collect::<Result<_>>()`
        // would report whichever failure finished first.
        let opened: Vec<Result<Arc<Reader>>> = files.par_iter().map(cached_reader).collect();
        let mut entries = Vec::with_capacity(files.len());
        for (file, reader) in files.into_iter().zip(opened) {
            entries.push((file, reader?));
        }

        Ok(Self {
            files: entries,
            id_index: OnceLock::new(),
        })
    }

    /// Paths of the POD5 files in this dataset, in sorted order.
    pub fn paths(&self) -> Vec<&Path> {
        self.files.iter().map(|(p, _)| p.as_path()).collect()
    }

    /// Number of POD5 files in the dataset.
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// The shared reader for the file at `index`, in the same order as
    /// [`Self::paths`] — for a caller that wants to walk the dataset file by
    /// file (e.g. a streaming iterator over every read) rather than route by
    /// read id.
    pub fn reader_at(&self, index: usize) -> Option<&Arc<Reader>> {
        self.files.get(index).map(|(_, r)| r)
    }

    /// Total number of reads across every file.
    pub fn read_count(&self) -> Result<usize> {
        // Per-file counts are independent and, without a sidecar, a cold
        // header walk each; sum them concurrently.
        self.files
            .par_iter()
            .map(|(_, reader)| reader.read_count())
            .try_reduce(|| 0, |a, b| Ok(a + b))
    }

    /// All run info records across the dataset, deduplicated by acquisition id.
    ///
    /// Shares [`deduplicate_run_infos`] with `merge`/`filter`'s multi-source
    /// dedup, so the rule can't silently diverge between this path and theirs.
    pub fn run_infos(&self) -> Vec<RunInfoData> {
        let per_file: Vec<&[RunInfoData]> = self
            .files
            .iter()
            .map(|(_, reader)| reader.run_infos())
            .collect();
        deduplicate_run_infos(&per_file).0
    }

    /// All read IDs across every file.
    pub fn read_ids(&self) -> Result<Vec<Uuid>> {
        let mut out = Vec::new();
        for (_, reader) in &self.files {
            out.extend(reader.read_ids()?);
        }
        Ok(out)
    }

    /// Reads across the dataset whose id is in `target_ids`.
    ///
    /// Looks each file's matches up via [`Reader::reads_by_ids`]; ids absent
    /// from every file are simply not present in the result — the same
    /// contract a single [`Reader::reads_by_ids`] call has.
    pub fn reads_by_ids(&self, target_ids: &HashSet<Uuid>) -> Result<Vec<ReadData>> {
        let mut out = Vec::new();
        for (_, reader) in &self.files {
            out.extend(reader.reads_by_ids(target_ids)?);
        }
        Ok(out)
    }

    /// Where each read in `ids` is stored: its owning file and everything a
    /// signal fetch needs, in ascending [`LocatedRead::storage_key`] order.
    ///
    /// The dataset-level [`Reader::find_signal_rows_with_calibration_by_ids`],
    /// asked of every file in parallel. Each file answers from its own read
    /// index, so this never builds the dataset-wide id map that
    /// [`Self::owning_reader`] and [`Self::decode_bulk`] do. Ids absent from
    /// every file are simply not in the result.
    ///
    /// Fetching signal in the returned order is one forward sweep of each
    /// file. In any other order — a BAM's, say — it is a seek per read.
    ///
    /// ```no_run
    /// use std::collections::HashSet;
    /// use escapepod_pod5::{Dataset, Uuid};
    ///
    /// # let ids: HashSet<Uuid> = HashSet::new();
    /// let dataset = Dataset::open("run_dir/")?;
    /// for located in dataset.locate(&ids)? {
    ///     let reader = dataset.reader_at(located.file_index).unwrap();
    ///     let run = reader.get_run_info(located.read.run_info_index as usize);
    ///     let signal = reader.get_signal(&located.read.signal_rows)?;
    /// }
    /// # Ok::<(), escapepod_pod5::Error>(())
    /// ```
    pub fn locate(&self, ids: &HashSet<Uuid>) -> Result<Vec<LocatedRead>> {
        let per_file: Vec<Result<Vec<SignalCalibration>>> = self
            .files
            .par_iter()
            .map(|(_, reader)| reader.find_signal_rows_with_calibration_by_ids(ids))
            .collect();

        let mut out = Vec::with_capacity(ids.len());
        for (file_index, reads) in per_file.into_iter().enumerate() {
            out.extend(
                reads?
                    .into_iter()
                    .map(|read| LocatedRead { file_index, read }),
            );
        }
        out.sort_by_key(LocatedRead::storage_key);
        Ok(out)
    }

    /// Walk the dataset's reads-table batches in ascending file order — files
    /// as in [`Self::paths`], batches in table order within each — optionally
    /// keeping only the reads whose id is in `ids`.
    ///
    /// With `ids == None` every batch of every file is yielded. With a set,
    /// only batches holding at least one wanted read are yielded, each with
    /// the matching rows in ascending order ([`DatasetBatch::rows`]); ids
    /// absent from the dataset are simply never seen.
    ///
    /// The filter never builds a read-id index. A file whose index is already
    /// resident, or that has a `.p5s` sidecar to load it from, is planned from
    /// that index and only its matching batches are decoded. Any other file is
    /// filtered as it is walked: one `read_id`-column projection per batch,
    /// and a full decode only for a batch with a match. That is a single
    /// forward pass over the id column for the whole call, interleaved with
    /// the batches it yields — against [`Self::reads_by_ids`] and
    /// [`Self::owning_reader`], which scan the whole column up front before
    /// the first lookup can answer.
    ///
    /// The iterator is lazy and does no work a consumer has not asked for, so
    /// a caller that has collected everything it wants can just drop it. Read
    /// order is file order, which is also ascending signal order for a file
    /// written in one pass — the order a network filesystem wants (see
    /// [`Reader::get_signal_bulk`]).
    ///
    /// ```no_run
    /// use escapepod_pod5::Dataset;
    ///
    /// let dataset = Dataset::open("run_dir/")?;
    /// let mut signal = Vec::new();
    /// for item in dataset.batches(None) {
    ///     let item = item?;
    ///     let view = item.view()?;
    ///     for row in item.rows() {
    ///         let read = view.read(row)?;
    ///         item.reader.get_signal_into(&read.signal_rows, &mut signal)?;
    ///     }
    /// }
    /// # Ok::<(), escapepod_pod5::Error>(())
    /// ```
    pub fn batches<'a>(&'a self, ids: Option<&'a HashSet<Uuid>>) -> DatasetBatches<'a> {
        DatasetBatches {
            dataset: self,
            ids,
            file: 0,
            cursor: None,
        }
    }

    /// The shared reader that owns `id`, or `Ok(None)` if `id` is simply not
    /// part of this dataset.
    ///
    /// Builds (and caches) the dataset's read-id → owning-file index on first
    /// call; a [`Dataset`] obtained via [`cached_dataset`] already has it warm.
    /// A failure to build that index (e.g. an I/O error scanning one file's
    /// read ids) is returned as `Err`, not folded into "not found" — a real
    /// error and a read that genuinely isn't here are different problems,
    /// and reporting the wrong one is worse than the scan it replaced.
    pub fn owning_reader(&self, id: &Uuid) -> Result<Option<&Arc<Reader>>> {
        let index = self.id_index()?;
        Ok(index.get(id).map(|&idx| &self.files[idx].1))
    }

    /// Decode signal for many reads, one bulk call per owning file.
    ///
    /// Buckets `reads` by the file that owns each one, calls
    /// [`Reader::get_signal_bulk_prefix`] once per file, and restores the
    /// caller's input order — the shape a batched consumer wants instead of
    /// one [`Reader::get_signal_prefix`] call per read. `max_samples` decodes
    /// at most that many leading samples of each read, as on
    /// [`Reader::get_signal_prefix`].
    ///
    /// Errors with [`Error::ReadNotFound`] if any read's id is not part of
    /// this dataset.
    pub fn decode_bulk(
        &self,
        reads: &[ReadData],
        max_samples: usize,
    ) -> Result<Vec<(Uuid, Vec<i16>)>> {
        let index = self.id_index()?;

        // Bucket (original position, signal_rows) by owning file. No need to
        // carry the read id through the bucket too — `reads[pos]` already
        // has it when order is restored below — so `signal_rows` is cloned
        // exactly once, into the shape `get_signal_bulk_prefix` wants.
        let mut buckets: HashMap<usize, Vec<(usize, Vec<u64>)>> = HashMap::new();
        for (pos, r) in reads.iter().enumerate() {
            let idx = *index
                .get(&r.read_id)
                .ok_or(Error::ReadNotFound(r.read_id))?;
            buckets
                .entry(idx)
                .or_default()
                .push((pos, r.signal_rows.clone()));
        }

        let mut ordered: Vec<Option<(Uuid, Vec<i16>)>> = (0..reads.len()).map(|_| None).collect();
        for (file_idx, inputs) in &buckets {
            let results = self.files[*file_idx]
                .1
                .get_signal_bulk_prefix(inputs, max_samples)?;
            // get_signal_bulk_prefix preserves input order, so zip back to pos.
            for (pos, signal) in results {
                ordered[pos] = Some((reads[pos].read_id, signal));
            }
        }

        Ok(ordered
            .into_iter()
            .map(|o| o.expect("every position was filled by its owning file's bucket"))
            .collect())
    }

    /// The read-id → owning-file-index routing map, building it on first
    /// call. A build failure is cached too (see the field doc), so a
    /// persistent error doesn't repay a full rescan of every file on every
    /// subsequent lookup — it costs one string clone instead.
    fn id_index(&self) -> Result<&HashMap<Uuid, usize>> {
        if self.id_index.get().is_none() {
            let built = self.build_id_index().map_err(|e| e.to_string());
            // Ignore whether we won the publish race: if another thread beat
            // us to it, its result is read back below and is equivalent
            // enough — the same trade `ReaderCache::get` makes for a
            // redundant `Reader::open`. Either way, `get()` below is now
            // guaranteed `Some` — ours if we won, theirs if we lost — so
            // there is no outcome where this read has nothing to unwrap.
            let _ = self.id_index.set(built);
        }
        self.id_index
            .get()
            .expect("just ensured above that an entry is present")
            .as_ref()
            .map_err(|msg| Error::InvalidState(msg.clone()))
    }

    /// Scan every file's read ids into a routing map, reusing an
    /// already-warm per-file `ReadIndex` when one is resident
    /// (`Reader::read_index_if_built` — warmed by `ReaderCache`, or loaded
    /// near-instantly from a `.p5s` sidecar) instead of paying for a second
    /// full-table scan via [`Reader::read_ids`].
    fn build_id_index(&self) -> Result<HashMap<Uuid, usize>> {
        let mut map = HashMap::new();
        for (i, (_, reader)) in self.files.iter().enumerate() {
            if let Some(index) = reader.read_index_if_built() {
                map.extend(index.uuids().map(|id| (id, i)));
            } else {
                for id in reader.read_ids()? {
                    map.insert(id, i);
                }
            }
        }
        Ok(map)
    }
}

/// One read's place in a [`Dataset`], as returned by [`Dataset::locate`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LocatedRead {
    /// Index of the owning file in [`Dataset::paths`].
    pub file_index: usize,
    /// The read's signal rows, calibration and run-info index in that file.
    pub read: SignalCalibration,
}

impl LocatedRead {
    /// `(file, first signal row)`: ascending order is the order the signal is
    /// laid out in. A read with no signal rows sorts first within its file.
    pub fn storage_key(&self) -> (usize, u64) {
        (
            self.file_index,
            self.read.signal_rows.first().copied().unwrap_or(0),
        )
    }
}

/// One reads-table batch of one file, as yielded by [`Dataset::batches`].
#[non_exhaustive]
pub struct DatasetBatch {
    /// Index of the owning file in [`Dataset::paths`].
    pub file_index: usize,
    /// Index of this batch in the owning file's reads table.
    pub batch_index: usize,
    /// The owning file's shared reader, for signal access.
    pub reader: Arc<Reader>,
    /// The decoded reads-table batch (all of its rows, filtered or not).
    pub batch: RecordBatch,
    /// Rows selected by the read-id filter, ascending; `None` without one.
    selected: Option<Vec<usize>>,
}

impl DatasetBatch {
    /// The rows of [`Self::batch`] to visit, ascending: the filter's matches,
    /// or every row when [`Dataset::batches`] was given no id set.
    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        let all = match self.selected {
            Some(_) => 0..0,
            None => 0..self.batch.num_rows(),
        };
        self.selected.iter().flatten().copied().chain(all)
    }

    /// Number of rows [`Self::rows`] yields.
    pub fn row_count(&self) -> usize {
        self.selected
            .as_ref()
            .map_or_else(|| self.batch.num_rows(), Vec::len)
    }

    /// A column-resolved view of [`Self::batch`], for `view.read(row)`.
    pub fn view(&self) -> Result<ReadsBatchView<'_>> {
        ReadsBatchView::new(&self.batch, false)
    }
}

/// Where [`DatasetBatches`] stands within one file.
enum FileCursor {
    /// Visit batches `next..total`; with a filter, test each one's id column.
    Scan { next: usize, total: usize },
    /// Matching `(batch, rows)` pairs resolved from a resident read index.
    Planned(std::vec::IntoIter<(usize, Vec<usize>)>),
}

impl FileCursor {
    fn open(reader: &Reader, ids: Option<&HashSet<Uuid>>) -> Result<Self> {
        if let Some(ids) = ids
            && (reader.read_index_if_built().is_some() || reader.has_sidecar_index())
        {
            // Cheap here by construction: resident, or one sidecar load.
            let index = reader.read_index()?;
            let mut plan: std::collections::BTreeMap<usize, Vec<usize>> =
                std::collections::BTreeMap::new();
            for id in ids {
                if let Some((batch, row)) = index.get(id) {
                    plan.entry(batch).or_default().push(row);
                }
            }
            let mut plan: Vec<(usize, Vec<usize>)> = plan.into_iter().collect();
            for (_, rows) in &mut plan {
                rows.sort_unstable();
            }
            return Ok(Self::Planned(plan.into_iter()));
        }
        Ok(Self::Scan {
            next: 0,
            total: reader.read_batch_count()?,
        })
    }

    /// The next batch of this file to yield, or `None` once it is exhausted.
    #[allow(clippy::type_complexity)]
    fn advance(
        &mut self,
        reader: &Reader,
        ids: Option<&HashSet<Uuid>>,
    ) -> Option<Result<(usize, RecordBatch, Option<Vec<usize>>)>> {
        match self {
            Self::Planned(plan) => {
                let (index, rows) = plan.next()?;
                Some(reader.read_batch(index).map(|b| (index, b, Some(rows))))
            }
            Self::Scan { next, total } => {
                while *next < *total {
                    let index = *next;
                    // Advance first, so an error on this batch is reported
                    // once and the walk carries on behind it.
                    *next += 1;
                    let Some(ids) = ids else {
                        return Some(reader.read_batch(index).map(|b| (index, b, None)));
                    };
                    let rows: Vec<usize> = match reader.read_ids_from_batch(index) {
                        Ok(batch_ids) => batch_ids
                            .iter()
                            .enumerate()
                            .filter(|(_, id)| ids.contains(id))
                            .map(|(row, _)| row)
                            .collect(),
                        Err(e) => return Some(Err(e)),
                    };
                    if !rows.is_empty() {
                        return Some(reader.read_batch(index).map(|b| (index, b, Some(rows))));
                    }
                }
                None
            }
        }
    }
}

/// Iterator over a [`Dataset`]'s reads-table batches in ascending file order;
/// see [`Dataset::batches`].
pub struct DatasetBatches<'a> {
    dataset: &'a Dataset,
    ids: Option<&'a HashSet<Uuid>>,
    /// Index of the file being walked.
    file: usize,
    /// Position within that file; `None` until its first batch is asked for.
    cursor: Option<FileCursor>,
}

impl Iterator for DatasetBatches<'_> {
    type Item = Result<DatasetBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (_, reader) = self.dataset.files.get(self.file)?;
            let cursor = match &mut self.cursor {
                Some(cursor) => cursor,
                None => match FileCursor::open(reader, self.ids) {
                    Ok(cursor) => self.cursor.insert(cursor),
                    Err(e) => {
                        // Report this file once and move on to the next.
                        self.file += 1;
                        return Some(Err(e));
                    }
                },
            };
            match cursor.advance(reader, self.ids) {
                Some(Ok((batch_index, batch, selected))) => {
                    return Some(Ok(DatasetBatch {
                        file_index: self.file,
                        batch_index,
                        reader: Arc::clone(reader),
                        batch,
                        selected,
                    }));
                }
                Some(Err(e)) => return Some(Err(e)),
                None => {
                    self.file += 1;
                    self.cursor = None;
                }
            }
        }
    }
}

// `Reader` and `Dataset` are shared across threads everywhere (`Arc<Reader>`
// in the caches, rayon in the bulk paths). Nothing but auto traits made that
// true, so a field that is neither — an `Rc`, a `RefCell` — would only have
// surfaced as an error at some distant use. Pin it here instead.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Reader>();
    assert_send_sync::<Dataset>();
    assert_send_sync::<DatasetBatch>();
};

/// A cache of open datasets, keyed by the canonicalized root path(s) each was
/// opened from.
///
/// The dataset-level mirror of [`ReaderCache`](super::ReaderCache): every
/// [`get`](DatasetCache::get) for the same roots (and the same `recursive`,
/// `suffix`) returns the same `Arc<Dataset>`, and every file inside it is
/// opened through the process-global [`ReaderCache`] via [`cached_reader`] —
/// never a second, dataset-private cache.
///
/// # Example
///
/// ```no_run
/// use escapepod_pod5::DatasetCache;
///
/// let cache = DatasetCache::new();
/// let dataset = cache.get(&["run_dir/"], true, ".pod5")?;
/// // Same roots, different spelling — same dataset, index already warm.
/// let again = cache.get(&["./run_dir/"], true, ".pod5")?;
/// assert!(std::sync::Arc::ptr_eq(&dataset, &again));
/// # Ok::<(), escapepod_pod5::Error>(())
/// ```
#[derive(Default)]
pub struct DatasetCache {
    /// Key (canonicalized roots + scan settings) → open dataset.
    ///
    /// The mutex guards **only the map**, mirroring
    /// [`ReaderCache`](super::ReaderCache): no directory scan, no file open,
    /// and no index build ever happens while it is held (see
    /// [`DatasetCache::get`]).
    entries: Mutex<HashMap<DatasetKey, Arc<Dataset>>>,
}

/// The key a `(roots, recursive, suffix)` combination is filed under: each
/// root canonicalized (or used as given if that fails), sorted and
/// deduplicated so root order and spelling don't change identity.
#[derive(Clone, PartialEq, Eq, Hash)]
struct DatasetKey {
    roots: Vec<PathBuf>,
    recursive: bool,
    suffix: String,
}

impl DatasetKey {
    fn new<P: AsRef<Path>>(roots: &[P], recursive: bool, suffix: &str) -> Self {
        let mut roots: Vec<PathBuf> = roots.iter().map(|p| cache_key(p.as_ref())).collect();
        roots.sort();
        roots.dedup();
        Self {
            roots,
            recursive,
            suffix: suffix.to_string(),
        }
    }
}

impl DatasetCache {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// The shared dataset for `roots`, opening it (and warming its read-id
    /// routing index) if this is the first time this cache has seen this
    /// combination of roots, `recursive`, and `suffix`.
    ///
    /// Mirrors [`ReaderCache::get`](super::ReaderCache::get)'s three
    /// properties, one level up:
    ///
    /// 1. **The dataset is built outside the lock.** [`Dataset::open_with`]
    ///    — including every per-file open, which itself never blocks on
    ///    another path (see [`ReaderCache::get`](super::ReaderCache::get)) —
    ///    runs with no lock held, so a slow scan or open on one set of roots
    ///    never blocks a lookup on another.
    /// 2. **The routing index is warmed before the entry is published.** By
    ///    the time another thread can observe the entry,
    ///    [`Dataset::owning_reader`]'s backing map has already been built, so
    ///    concurrent first lookups find it warm instead of piling up inside
    ///    one lazy init.
    /// 3. **Warm-up failure is not propagated.** A failed [`Dataset::open_with`]
    ///    *is* an error — there is no dataset to hand back. A failed routing-index
    ///    build is logged and otherwise ignored: the dataset is still usable for
    ///    everything that does not need it (iteration, per-file metadata), and a
    ///    caller that does need routing sees the same error from the call that
    ///    demands it.
    ///
    /// Keys are the **canonicalized** roots ([`std::fs::canonicalize`]), sorted
    /// and deduplicated, so the same roots in a different order or spelling
    /// collapse to one entry.
    pub fn get<P: AsRef<Path>>(
        &self,
        roots: &[P],
        recursive: bool,
        suffix: &str,
    ) -> Result<Arc<Dataset>> {
        let key = DatasetKey::new(roots, recursive, suffix);

        if let Some(hit) = self.lock().get(&key).cloned() {
            return Ok(hit);
        }

        // Outside the lock, deliberately — see (1) above.
        let dataset = Dataset::open_with(roots, recursive, suffix)?;
        warm_id_index(&dataset);

        // Re-lock only to publish. A concurrent winner keeps its entry and
        // our dataset is dropped here.
        Ok(self
            .lock()
            .entry(key)
            .or_insert_with(|| Arc::new(dataset))
            .clone())
    }

    /// Number of datasets currently held open.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether the cache holds no datasets.
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// Drop every cached dataset.
    ///
    /// Datasets other code is still holding stay alive until those `Arc`s
    /// drop; the underlying `Arc<Reader>`s they share with [`ReaderCache`](super::ReaderCache)
    /// are unaffected either way — this only forgets the dataset-level grouping.
    pub fn clear(&self) {
        self.lock().clear();
    }

    /// Lock the map, recovering from poisoning — mirrors
    /// [`ReaderCache`](super::ReaderCache)'s own lock helper: the critical
    /// sections here can't panic partway and leave a torn map, so a poisoned
    /// lock means an unrelated panic happened elsewhere while a guard was
    /// alive, and refusing every future lookup over it would turn one panic
    /// into a permanently disabled cache.
    fn lock(&self) -> MutexGuard<'_, HashMap<DatasetKey, Arc<Dataset>>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Build the dataset's read-id routing index now, before the dataset is
/// shared, so concurrent first lookups find it built.
///
/// Respects [`autoindex_max`]: above that many total reads across every file
/// in the dataset, warming is skipped — mirroring
/// [`ReaderCache::get`](super::ReaderCache::get)'s identical per-file gate,
/// for the identical reason. Warming is a *guess* that random access is
/// coming, and a huge dataset that is only ever iterated should not pay to
/// build a routing index nobody asked for; skipping only defers the build to
/// the first lookup that genuinely demands one. Best-effort otherwise: see
/// property (3) on [`DatasetCache::get`].
fn warm_id_index(dataset: &Dataset) {
    let reads = dataset.read_count().unwrap_or(usize::MAX);
    if reads > autoindex_max() {
        tracing::debug!(
            files = dataset.file_count(),
            reads,
            "not warming the dataset's read-id routing index for a large dataset; the \
             first lookup that needs it will build it"
        );
        return;
    }
    if let Err(e) = dataset.id_index() {
        tracing::warn!(
            error = %e,
            "could not build the dataset's read-id routing index; the dataset is \
             cached anyway and lookups by read id will report this again"
        );
    }
}

/// The process-global [`DatasetCache`].
///
/// The `OnceLock` guards only the construction of an *empty* map — never a
/// scan or an open — so it cannot serialize anything.
static GLOBAL_DATASET_CACHE: OnceLock<DatasetCache> = OnceLock::new();

/// The process-global [`DatasetCache`], for reaching
/// [`clear`](DatasetCache::clear) / [`len`](DatasetCache::len) on the cache
/// [`cached_dataset`] uses.
pub fn global_dataset_cache() -> &'static DatasetCache {
    GLOBAL_DATASET_CACHE.get_or_init(DatasetCache::new)
}

/// Shared dataset for `path` — a single file or directory, scanned
/// recursively for `.pod5` files — opened and indexed once per process.
///
/// The convenience shape of [`DatasetCache::get`] against a process-global
/// cache, for the common case of one root with the default scan settings.
/// Call [`global_dataset_cache`] directly for a mixed roots list, a
/// non-recursive scan, or a different suffix.
///
/// # Example
///
/// ```no_run
/// use escapepod_pod5::cached_dataset;
///
/// // In a per-batch worker: the scan, the opens, and the routing-index build
/// // happen on the first batch only; every later batch gets the warm dataset.
/// let dataset = cached_dataset("run_dir/")?;
/// println!("{} reads", dataset.read_count()?);
/// # Ok::<(), escapepod_pod5::Error>(())
/// ```
pub fn cached_dataset<P: AsRef<Path>>(path: P) -> Result<Arc<Dataset>> {
    global_dataset_cache().get(std::slice::from_ref(&path), true, DEFAULT_SUFFIX)
}
