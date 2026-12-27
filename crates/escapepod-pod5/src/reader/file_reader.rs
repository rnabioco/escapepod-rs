//! Main POD5 file reader.

use crate::CompressedSignalChunk;
use crate::arrow_helpers::{BatchFieldExtractor, ReadColumns, ReadsBatchView};
use crate::arrow_ipc::ArrowIpcFooter;
use crate::compression;
use crate::error::{Error, Result};
use crate::footer::{self, Footer};
use crate::types::{POD5_SIGNATURE, ReadData, RunInfoData, SECTION_MARKER_LENGTH, Uuid};
use arrow::ipc::reader::FileReader as ArrowFileReader;
use arrow::record_batch::RecordBatch;
use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::read_index::ReadIndex;
use super::read_iter::{ReadIterator, extract_read_from_batch};
use super::signal_extractor::SignalExtractor;

/// Signal-row + calibration data for a single read, returned by
/// [`Reader::find_signal_rows_with_calibration_by_ids`].
///
/// Everything a caller needs to fetch, calibrate and attribute one read's
/// signal, and nothing else: the five columns are the whole projection that
/// lookup decodes, against the 22 a full `ReadData` would.
#[derive(Debug, Clone)]
pub struct SignalCalibration {
    pub read_id: Uuid,
    pub signal_rows: Vec<u64>,
    pub calibration_offset: f32,
    pub calibration_scale: f32,
    /// Position in the owning file's [`Reader::run_infos`], as
    /// [`ReadData::run_info_index`] is. It does not index
    /// [`Dataset::run_infos`](crate::Dataset::run_infos), which is
    /// deduplicated across files.
    pub run_info_index: u32,
}

impl SignalCalibration {
    /// This read's raw ADC samples in picoamperes, through
    /// [`crate::calibrate_pa`] — the one calibration definition.
    pub fn to_pa(&self, adc: &[i16]) -> Vec<f32> {
        crate::calibrate_pa_slice(adc, self.calibration_offset, self.calibration_scale)
    }
}

/// Default maximum number of signal batches to cache.
const DEFAULT_MAX_CACHED_BATCHES: usize = 10;

/// How many signal footers this process has parsed (one per [`Reader`] that
/// needed one; each is the per-batch header walk the cold open pays for).
static SIGNAL_FOOTER_PARSES: AtomicUsize = AtomicUsize::new(0);

/// Signal footers parsed so far in this process.
///
/// A test hook, not API: it lets a test assert that a command resolves a
/// file's signal geometry once, because the cost it guards is invisible in
/// the output and shows only on a cold network filesystem (rnabioco/escapepod-rs#465).
#[doc(hidden)]
pub fn signal_footer_parses() -> usize {
    SIGNAL_FOOTER_PARSES.load(Ordering::Relaxed)
}

/// A signal batch whose row count breaks the file's stride.
///
/// See [`Reader::nonuniform_signal_batch`] — a portability fault, not a read
/// error: escapepod resolves such a file correctly, other readers do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonUniformSignalBatch {
    /// Index of the offending batch.
    pub index: usize,
    /// Rows it actually holds.
    pub rows: u64,
    /// Rows the stride implies (the first batch's count).
    pub expected: u64,
}

/// First non-final batch whose row count differs from the first batch's.
///
/// Split out from [`Reader::nonuniform_signal_batch`] so the rule is testable
/// without a malformed file — which the writer can no longer produce
/// (escapepod-rs#195), leaving no way to build one through the public API.
fn first_nonuniform_batch(counts: &[u64]) -> Option<NonUniformSignalBatch> {
    // Under 3 batches there is at most one non-final batch, and that one
    // defines the stride, so it cannot disagree with it.
    if counts.len() < 3 {
        return None;
    }
    let expected = counts[0];
    counts[..counts.len() - 1]
        .iter()
        .enumerate()
        .find(|(_, n)| **n != expected)
        .map(|(index, rows)| NonUniformSignalBatch {
            index,
            rows: *rows,
            expected,
        })
}

/// A reader for POD5 files.
pub struct Reader {
    /// Memory-mapped file data.
    mmap: Mmap,
    /// Parsed file footer.
    pub(crate) footer: Footer,
    /// Cached run info data.
    run_info_cache: Vec<RunInfoData>,
    /// Parsed Arrow IPC footer of the signal table (lazy — computed on first
    /// signal access). Owns only per-batch offset/row-count descriptors, so
    /// signal fetches locate a row and slice its compressed bytes straight out
    /// of the mmap via [`ArrowIpcFooter::extract_signal_rows`] — no whole-batch
    /// Arrow deserialization. `None` when the file has no signal table or the
    /// footer can't be parsed (callers fall back to the Arrow reader path).
    signal_ipc_footer: OnceLock<Option<ArrowIpcFooter>>,
    /// Cached read UUID index: UUID → (batch_idx, row_within_batch).
    /// Lazily built on first lookup via `.p5s` sidecar or column-projected scan.
    read_index: OnceLock<ReadIndex>,
    /// Cached total read count (see [`Self::read_count`]).
    read_count: OnceLock<usize>,
    /// The `.p5s` schema metadata, read once (see [`Self::sidecar_metadata`]).
    sidecar_meta: OnceLock<Option<crate::sidecar::SidecarMetadata>>,
    /// Path to the POD5 file (for locating `.p5s` sidecar).
    file_path: Option<PathBuf>,
}

/// Probe the POD5 header and footer through ordinary buffered I/O *before* the
/// file is memory-mapped.
///
/// Memory-mapping a truncated file or an archive "stub" — a placeholder whose
/// size is correct in metadata but whose data is not actually resident, common
/// on HSM / tape-backed filesystems — and then faulting a page whose backing
/// store is unavailable raises SIGBUS, an uncatchable signal that aborts the
/// process. Reading the same bytes with `read()` instead surfaces a recoverable
/// [`std::io::Error`]. We touch only the header and footer, where POD5 keeps its
/// structural metadata; this catches the overwhelmingly common stub / truncation
/// case at `open()` for the cost of two small reads, mirroring upstream pod5
/// 0.3.37. It does not guarantee the interior signal pages are resident, so a
/// partially-materialised stub can still SIGBUS on a later scan — the same
/// scope upstream chose. Structural validation is left to `parse_footer`, which
/// runs against the mmap immediately afterwards.
fn probe_header_footer(file: &File) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    // Trailer laid out at end-of-file: footer_len(8) + section_marker + trailing
    // signature(8).
    const TRAILER: u64 = 8 + SECTION_MARKER_LENGTH as u64 + 8;

    let file_len = file.metadata()?.len();
    // Too small to be a POD5 file — let the signature / footer checks that run
    // after mmap produce the precise diagnostic.
    if file_len < 8 + TRAILER {
        return Ok(());
    }

    let mut reader: &File = file;

    // Header signature page.
    let mut header = [0u8; 8];
    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut header)?;

    // Footer trailer (footer_len + section marker + trailing signature).
    let mut trailer = [0u8; TRAILER as usize];
    reader.seek(SeekFrom::Start(file_len - TRAILER))?;
    reader.read_exact(&mut trailer)?;
    let footer_len = i64::from_le_bytes(trailer[0..8].try_into().unwrap());

    // Fault the FlatBuffer footer + FOOTER magic too when the recorded length is
    // plausible. Bounded by the file itself and capped at 1 MiB so a corrupt
    // length can never trigger a huge read — parse_footer re-validates from the
    // mmap regardless.
    if (0..=file_len as i64).contains(&footer_len) {
        let region = ((footer_len as u64) + 8).min(1 << 20);
        if let Some(start) = (file_len - TRAILER).checked_sub(region) {
            let mut sink = vec![0u8; region as usize];
            reader.seek(SeekFrom::Start(start))?;
            reader.read_exact(&mut sink)?;
        }
    }

    Ok(())
}

/// Read count above which building the in-memory read-id index automatically
/// is worth announcing. Overridable via `ESCAPEPOD_AUTOINDEX_MAX`.
///
/// This is a threshold on *speculative* work, not on demanded work, and the
/// distinction is the whole point. A caller that has asked for random access
/// — [`Reader::reads_by_ids`] and friends — always gets an index, however
/// large the file, because the only alternative is a full scan of the reads
/// table on every call, which is orders of magnitude worse than the memory it
/// would save. Above this threshold that build is reported at `warn` rather
/// than `debug`, naming `escpod sidecar index`, because it is a cost worth knowing
/// about even though it is the right cost to pay.
///
/// A caller that is merely *guessing* that random access is coming — the
/// Python context-manager warm-up — should still gate on it, so that opening
/// a huge file and only iterating it does not pay for an index nobody asked
/// for.
///
/// It is deliberately not a memory guard: [`Reader::read_index`] loads a
/// `.p5s` sidecar of any size uncapped, so the same file with a sidecar
/// already holds the same entries in memory. The threshold decides where an
/// index comes from and how loudly, never whether one exists.
///
/// `0` is a meaningful setting — every file is "above" it, so warm-up is
/// always skipped — which is why this reads through
/// [`crate::env::usize_allow_zero`] rather than `positive_usize`, which would
/// reject it and fall back to the default (rnabioco/escapepod-rs#421).
pub fn autoindex_max() -> usize {
    crate::env::usize_allow_zero("ESCAPEPOD_AUTOINDEX_MAX").unwrap_or(5_000_000)
}

impl Reader {
    /// Open a POD5 file for reading.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_with_cache_size(path, DEFAULT_MAX_CACHED_BATCHES)
    }

    /// Open a POD5 file. The `cache_size` argument is retained for API
    /// compatibility but no longer used: signal is now read via a zero-copy,
    /// lock-free path that slices compressed bytes directly from the mmap, so
    /// there is no per-batch cache to size.
    pub fn open_with_cache_size<P: AsRef<Path>>(path: P, _cache_size: usize) -> Result<Self> {
        let file_path = path.as_ref().to_path_buf();
        let file = File::open(&file_path)?;

        // Defensive pre-mmap probe (see `probe_header_footer`). Reading the
        // structural metadata through ordinary I/O first turns the common
        // truncated-file / archive-stub failure into a recoverable error
        // instead of an uncatchable SIGBUS on first page fault. Set
        // `POD5_DISABLE_MMAP_OPEN=1` to skip it and map straight away.
        // `POD5_..` predates the `ESCAPEPOD_*` flag() convention and is a
        // presence-only escape hatch (any value skips the probe), not the
        // on/off `flag()` shape (see the crate's "Env levers" table).
        #[allow(clippy::disallowed_methods)]
        if std::env::var_os("POD5_DISABLE_MMAP_OPEN").is_none() {
            probe_header_footer(&file)?;
        }

        let mmap = unsafe { Mmap::map(&file)? };

        // Hint the OS to stream the mapping. POD5 access is overwhelmingly a
        // single front-to-back scan of the (large) signal + reads tables —
        // `view`, `filter`, `merge`, `repack`, and `demux` all read the whole
        // file once. Without a readahead hint the kernel faults mmap pages 4 KiB
        // at a time on demand; on a network filesystem (BeeGFS/Lustre/NFS) each
        // fault is a server round-trip, collapsing effective throughput to a few
        // MB/s even though the FS streams sequentially at ~1 GB/s — the dominant
        // cost (and the multi-minute "slow to get going" stall) on large remote
        // POD5 files. `MADV_SEQUENTIAL` widens the readahead window so the
        // mapping streams near raw bandwidth. It is a hint (ignored where
        // unsupported); single-read random access pays only a negligible
        // over-readahead cost.
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);

        // Verify signature at start
        if mmap.len() < 8 || mmap[..8] != POD5_SIGNATURE {
            return Err(Error::InvalidSignature);
        }

        // Parse footer
        let footer = footer::parse_footer(&mmap)?;

        // Load run info eagerly (it's usually small)
        let run_info_cache = Self::load_run_info(&mmap, &footer)?;

        let reader = Self {
            mmap,
            footer,
            run_info_cache,
            signal_ipc_footer: OnceLock::new(),
            read_index: OnceLock::new(),
            read_count: OnceLock::new(),
            sidecar_meta: OnceLock::new(),
            file_path: Some(file_path),
        };
        Ok(reader)
    }

    /// Lazily parse and cache the signal table's Arrow IPC footer.
    ///
    /// Reads only the footer (a few KB at the end of the signal table) to
    /// enumerate per-batch offsets and row counts, avoiding deserialization of
    /// any signal batch (which can be 50-100 MB on large files). The parsed
    /// footer owns nothing but these descriptors, so signal fetches locate a
    /// row and slice its compressed bytes straight out of the mmap. Returns
    /// `None` when the file has no signal table, the table extends past EOF, or
    /// the footer is empty/unparseable — callers fall back to the Arrow reader.
    ///
    /// The per-batch row counts come from the `.p5s` sidecar when it records
    /// them, which turns the one genuinely expensive part of this parse — a
    /// scattered read of every batch's message header — into two. See
    /// [`crate::sidecar::P5S_SIGNAL_BATCH_ROWS_KEY`]; the geometry is spot
    /// checked against the file before use, so a stale one costs time, never
    /// correctness.
    fn signal_ipc_footer(&self) -> Option<&ArrowIpcFooter> {
        self.signal_ipc_footer
            .get_or_init(|| {
                let embedded = self.footer.signal_table()?;
                let start = embedded.offset as usize;
                let end = start + embedded.length as usize;
                let slice = self.mmap.get(start..end)?;
                let known = self.sidecar_signal_batch_rows();
                SIGNAL_FOOTER_PARSES.fetch_add(1, Ordering::Relaxed);
                let footer = ArrowIpcFooter::parse_with_row_counts(slice, known.as_deref()).ok()?;
                if footer.record_batches.is_empty() || footer.total_rows == 0 {
                    return None;
                }
                Some(footer)
            })
            .as_ref()
    }

    /// The signal batch geometry recorded by this POD5's `.p5s`, if any.
    ///
    /// Reads the sidecar's schema metadata only — no record batch is decoded,
    /// so this does not pay for the multi-million-row read index just to
    /// recover a few numbers, and it stays cheap for a reader that will never
    /// look up a read by id.
    ///
    /// Every failure here is `None`: a missing sidecar, one bound to another
    /// POD5, an unreadable one. This is a cache lookup on a path where the
    /// answer is always recoverable from the POD5 itself, so it must not be
    /// the thing that fails an open. The same sidecar being wrong is still a
    /// loud error on the paths that *depend* on it — [`Self::read_index`]
    /// keeps that behaviour, and this deliberately does not duplicate it.
    fn sidecar_signal_batch_rows(&self) -> Option<Vec<u64>> {
        self.sidecar_metadata()?.signal_batch_rows.clone()
    }

    /// The `.p5s` schema metadata bound to this POD5, opened and footer-parsed
    /// **once** per reader.
    ///
    /// The signal geometry, the read count and [`Self::has_sidecar_index`] all
    /// want the same few keys, and each used to open the sidecar and parse its
    /// Arrow footer for itself — three network round-trips' worth for one
    /// file. `None` is a missing sidecar, one bound to another POD5, or an
    /// unreadable one: this is a cache lookup on paths whose answer the POD5
    /// itself holds, so it never fails an open. The paths that *depend* on the
    /// sidecar ([`Self::read_index`]) read it themselves and stay loud.
    ///
    /// Cached for the reader's lifetime, like the read index: a sidecar
    /// written after the first call is not seen by this instance.
    fn sidecar_metadata(&self) -> Option<&crate::sidecar::SidecarMetadata> {
        self.sidecar_meta
            .get_or_init(|| {
                let p5s_path = self.p5s_path()?;
                let identity = self.sidecar_identity().ok()?;
                crate::sidecar::read_sidecar_metadata(&p5s_path, &identity)
                    .ok()
                    .flatten()
            })
            .as_ref()
    }

    /// The signal footer for a bulk fetch — the cached one wherever there is
    /// one, rather than a fresh parse per call.
    ///
    /// [`ArrowIpcFooter::parse`] is not the cheap tail read its name suggests:
    /// it calls `parse_batch_row_count` for **every** record batch, which is
    /// one scattered mmap touch per batch — thousands on a large file, each a
    /// round trip on a network filesystem. The bulk paths used to re-parse it
    /// on entry, so a driver that chunks a large id set into N calls paid that
    /// whole walk N times to rebuild descriptors [`Self::signal_ipc_footer`]
    /// had already cached. That is the cost that made scattered access over a
    /// large POD5 so much worse than the bytes it moves would explain.
    ///
    /// The owned arm is reached only for the degenerate tables the cache
    /// deliberately reports as `None` (no batches, no rows, unparseable).
    /// There the previous behaviour is an empty footer whose every lookup
    /// misses, which is what each caller's fallback below is written against —
    /// so it is reproduced rather than turned into an error.
    pub(crate) fn signal_footer_for_bulk(
        &self,
        signal_bytes: &[u8],
    ) -> Result<Cow<'_, ArrowIpcFooter>> {
        match self.signal_ipc_footer() {
            Some(footer) => Ok(Cow::Borrowed(footer)),
            None => Ok(Cow::Owned(ArrowIpcFooter::parse(signal_bytes)?)),
        }
    }

    /// Get the file identifier (UUID).
    pub fn file_identifier(&self) -> &str {
        &self.footer.file_identifier
    }

    /// Get the software that wrote this file.
    pub fn software(&self) -> &str {
        &self.footer.software
    }

    /// Get the POD5 version.
    pub fn pod5_version(&self) -> &str {
        &self.footer.pod5_version
    }

    /// Get the number of run info entries.
    pub fn run_info_count(&self) -> usize {
        self.run_info_cache.len()
    }

    /// Get run info by index.
    pub fn get_run_info(&self, index: usize) -> Option<&RunInfoData> {
        self.run_info_cache.get(index)
    }

    /// Get all run info entries.
    pub fn run_infos(&self) -> &[RunInfoData] {
        &self.run_info_cache
    }

    /// Get the number of read batches.
    pub fn read_batch_count(&self) -> Result<usize> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        let reader = self.create_arrow_reader(embedded)?;
        Ok(reader.num_batches())
    }

    /// Get a specific read batch.
    pub fn read_batch(&self, index: usize) -> Result<RecordBatch> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        let mut reader = self.create_arrow_reader(embedded)?;

        if index >= reader.num_batches() {
            return Err(Error::BatchIndexOutOfBounds {
                index,
                max: reader.num_batches(),
            });
        }

        // Seek directly to the batch via the IPC footer's block offsets (O(1))
        // instead of decoding every preceding batch.
        reader.set_index(index)?;

        reader
            .next()
            .ok_or_else(|| Error::BatchIndexOutOfBounds {
                index,
                max: reader.num_batches(),
            })?
            .map_err(Error::from)
    }

    /// Iterate over all reads in the file.
    pub fn reads(&self) -> Result<ReadIterator<'_>> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        let reader = self.create_arrow_reader(embedded)?;

        Ok(ReadIterator {
            pod5_reader: self,
            arrow_reader: reader,
            current_batch: None,
            batch_row: 0,
            view: None,
        })
    }

    /// Collect every read in the file into a single `Vec<ReadData>`.
    ///
    /// Functionally equivalent to `reads()?.collect()`, but resolves
    /// column lookups once per batch via `ReadsBatchView` instead of once
    /// per row. This is the hot path for merge (which materializes every
    /// read of every input file) and for filter's non-UUID criteria path.
    pub fn collect_all_reads(&self) -> Result<Vec<ReadData>> {
        let mut out: Vec<ReadData> = Vec::new();
        for batch_result in self.read_batches()? {
            let batch = batch_result?;
            let view = ReadsBatchView::new(&batch, false)?;
            out.reserve(view.num_rows());
            for row in 0..view.num_rows() {
                out.push(view.read(row)?);
            }
        }
        Ok(out)
    }

    /// Collect every read's metadata into a [`ReadColumns`] struct-of-arrays.
    ///
    /// The columnar counterpart to [`Self::collect_all_reads`]: it skips the
    /// per-read `ReadData` (and its `signal_rows` `Vec`) and fills numeric
    /// columns by a bulk slice copy from each batch's Arrow buffers. This is the
    /// fast backing for the Python `to_dict`/`to_pandas`/`to_polars` metadata
    /// exports, where `signal_rows` is never used.
    pub fn read_columns(&self) -> Result<ReadColumns> {
        let mut cols = ReadColumns::default();
        if let Ok(n) = self.read_count() {
            cols.reserve(n);
        }
        for batch_result in self.read_batches()? {
            let batch = batch_result?;
            let view = ReadsBatchView::new(&batch, false)?;
            view.append_columns(&mut cols)?;
        }
        Ok(cols)
    }

    /// Iterate the reads-table batches as raw Arrow `RecordBatch`es.
    ///
    /// This is the streaming counterpart to `collect_all_reads`. Hot
    /// consumers that don't want to materialize every read up front
    /// (e.g. `repack`, `resquiggle`'s read indexer, `demux fingerprint`'s
    /// pre-filter) should iterate batches and build a `ReadsBatchView`
    /// per batch:
    ///
    /// ```ignore
    /// for batch_result in reader.read_batches()? {
    ///     let batch = batch_result?;
    ///     let view = ReadsBatchView::new(&batch, false)?;
    ///     for row in 0..view.num_rows() {
    ///         let read = view.read(row)?;
    ///         // ...
    ///     }
    /// }
    /// ```
    ///
    /// This avoids the per-row `column_by_name` lookups that
    /// `Reader::reads()`'s row-yielding iterator pays.
    pub fn read_batches(&self) -> Result<impl Iterator<Item = Result<RecordBatch>> + '_> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        let reader = self.create_arrow_reader(embedded)?;
        Ok(reader.map(|r| r.map_err(Error::from)))
    }

    /// The reads-table batches whose index is `offset` mod `stride`, and only
    /// those.
    ///
    /// The obvious spelling — `read_batches().enumerate()` with a `continue` on
    /// the ones that are not ours — is not equivalent. `enumerate` has already
    /// pulled from the iterator by the time the test runs, and Arrow's
    /// `next()` *decodes* the batch, so every shard paid to decode the whole
    /// reads table and threw away all but its share. That table carries the
    /// `signal` row-index list column, whose eager decode is the same cost
    /// [`Self::reads_dictionaries`] exists to avoid.
    ///
    /// Seeking instead makes N readers cost one table decode between them
    /// rather than N, so the shard count is free to be tuned on its I/O
    /// behaviour alone (#297).
    pub fn read_batches_strided(
        &self,
        offset: usize,
        stride: usize,
    ) -> Result<impl Iterator<Item = Result<RecordBatch>> + '_> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        let mut reader = self.create_arrow_reader(embedded)?;
        let total = reader.num_batches();
        let stride = stride.max(1);
        Ok((offset..total).step_by(stride).map(move |i| {
            reader.set_index(i).map_err(Error::from)?;
            match reader.next() {
                Some(batch) => batch.map_err(Error::from),
                // `set_index` bounds-checks against the same `total`, so this
                // is unreachable rather than a case worth a fallback.
                None => Err(Error::MissingField(format!("reads batch {i}"))),
            }
        }))
    }

    /// Distinct `pore_type` and end_reason dictionary labels for the reads
    /// table. Truly O(dict): a POD5 reads table is a single Arrow IPC stream
    /// with one shared dictionary per dictionary-encoded column (no IPC
    /// dictionary replacement/deltas), so every record batch carries the same
    /// `pore_type` / end_reason dictionary values. We therefore read only the
    /// **first** batch's dictionaries rather than scanning the whole table.
    ///
    /// Scanning every batch (the previous implementation) decoded the entire
    /// reads table — including the large `signal` row-index list column — up
    /// front, which stalled `demux` for minutes before the first read was
    /// processed on multi-GB / multi-million-read files. Useful for
    /// pre-declaring a writer's dictionaries when block-copying reads into one
    /// or more output files.
    pub fn reads_dictionaries(&self) -> Result<(Vec<String>, Vec<String>)> {
        let Some(batch) = self.read_batches()?.next() else {
            // Empty reads table (no batches) → no dictionary labels.
            return Ok((Vec::new(), Vec::new()));
        };
        let batch = batch?;
        let view = crate::arrow_helpers::ReadsBatchView::new(&batch, false)?;
        Ok((view.pore_type_dict(), view.end_reason_dict()))
    }

    /// Get the total number of reads.
    ///
    /// The reads-table Arrow IPC footer does not carry row counts, so the
    /// plain answer sums each batch's own message header — O(num_batches)
    /// scattered touches, which is what a network filesystem charges for.
    /// When a `.p5s` sidecar bound to this POD5 records the count, it is used
    /// instead, but **checked, not believed**: identity binding only proves
    /// the sidecar belongs to this file, so the claim must also equal what the
    /// table's first and last batch headers predict (two touches, not N) —
    /// see [`crate::arrow_ipc::ArrowIpcFooter::parse_confirming_total`]. A
    /// claim that does not hold up is ignored and the walk runs.
    pub fn read_count(&self) -> Result<usize> {
        if let Some(&count) = self.read_count.get() {
            return Ok(count);
        }
        // Compute outside the lock — may race with another thread, but
        // get_or_init will discard the extra copy. Mirrors `read_index`.
        let bytes = self.reads_table_bytes()?;
        let confirmed = match self.sidecar_metadata().and_then(|m| m.read_count) {
            Some(claimed) => {
                crate::arrow_ipc::ArrowIpcFooter::parse_confirming_total(bytes, claimed)?
            }
            None => None,
        };
        let footer = match confirmed {
            Some(f) => f,
            None => crate::arrow_ipc::ArrowIpcFooter::parse(bytes)?,
        };
        let count = footer.total_rows as usize;
        Ok(*self.read_count.get_or_init(|| count))
    }

    /// Raw bytes of the reads table (Arrow IPC stream slice into the mmap).
    pub(crate) fn reads_table_bytes(&self) -> Result<&[u8]> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        let start = embedded.offset as usize;
        let end = start + embedded.length as usize;
        if end > self.mmap.len() {
            return Err(Error::InvalidFooter(format!(
                "Reads table extends beyond file: {}..{} > {}",
                start,
                end,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start..end])
    }

    /// The file this reader came from, for error messages.
    fn source_label(&self) -> String {
        self.file_path
            .as_ref()
            .map_or_else(|| "<unknown POD5>".to_string(), |p| p.display().to_string())
    }

    /// Get signal data for a read.
    ///
    /// The `signal_rows` parameter should be the signal row indices from the
    /// read record. Slices each row's compressed bytes directly out of the
    /// mmap via the cached signal footer and VBZ-decodes only that row — it
    /// never deserializes the surrounding batch. Thread-safe and lock-free:
    /// the same primitive backs the parallel [`SignalExtractor`].
    pub fn get_signal(&self, signal_rows: &[u64]) -> Result<Vec<i16>> {
        self.get_signal_prefix(signal_rows, usize::MAX)
    }

    /// [`Self::get_signal`] into a caller-owned buffer.
    ///
    /// `out` is cleared and then filled with the read's samples, exactly the
    /// values [`Self::get_signal`] returns. When `out.capacity()` is already at
    /// least the read's sample count the call performs **no heap allocation**:
    /// each row's compressed bytes are sliced out of the mmap, inflated through
    /// the per-thread ZSTD scratch (warm after the first decode on a thread)
    /// and SVB16-decoded straight into `out`. A consumer decoding read after
    /// read therefore keeps one buffer that grows to its longest read and stays
    /// there, instead of one `Vec` per read.
    ///
    /// Chunks must agree on their `read_id`, as in [`Self::get_signal`]. On
    /// error `out` is left empty.
    ///
    /// ```no_run
    /// # use escapepod_pod5::Reader;
    /// let reader = Reader::open("reads.pod5")?;
    /// let mut signal = Vec::new();
    /// for read in reader.reads()? {
    ///     reader.get_signal_into(&read?.signal_rows, &mut signal)?;
    ///     // ... use `signal`; its allocation is reused for the next read.
    /// }
    /// # Ok::<(), escapepod_pod5::Error>(())
    /// ```
    pub fn get_signal_into(&self, signal_rows: &[u64], out: &mut Vec<i16>) -> Result<()> {
        let Some(footer) = self.signal_ipc_footer() else {
            // No parseable signal footer: Arrow's own IPC reader, which owns
            // its output. Rare enough that the copy is not worth avoiding.
            let all = self.get_signal_fallback(signal_rows)?;
            out.clear();
            out.extend_from_slice(&all);
            return Ok(());
        };
        super::signal_extractor::decode_rows_into(
            footer,
            self.signal_table_bytes()?,
            signal_rows,
            || self.source_label(),
            out,
        )
    }

    /// Drop this process's mapping of the pages that hold `signal_rows`'
    /// compressed bytes, so a single pass over a large file does not leave the
    /// whole file in the resident set.
    ///
    /// The reader maps the entire file, and a mapped page stays counted in
    /// `VmRSS` (as `RssFile`) after its last touch until the mapping goes away
    /// or the kernel needs the memory. `MADV_SEQUENTIAL`, set at open, widens
    /// readahead but never drops anything behind the read position, so a
    /// front-to-back pass ends with the file's size resident. Call this once a
    /// read's signal has been decoded to keep the resident share to what is
    /// still in use.
    ///
    /// This is advice about *this process's page tables* only. The page cache
    /// and the file are untouched, bytes already borrowed from the reader stay
    /// valid, and reading a released row again simply faults it back in, so it
    /// is always safe to call, merely wasteful for a row that is read again. A
    /// page shared with a neighbouring read is released too and re-faulted if
    /// that read is decoded later. Rows are rounded outward to whole pages.
    ///
    /// A no-op off Unix, and for a file with no parseable signal footer.
    ///
    /// ```no_run
    /// # use escapepod_pod5::Reader;
    /// let reader = Reader::open("reads.pod5")?;
    /// let mut signal = Vec::new();
    /// for read in reader.reads()? {
    ///     let read = read?;
    ///     reader.get_signal_into(&read.signal_rows, &mut signal)?;
    ///     reader.release_signal_rows(&read.signal_rows)?;
    /// }
    /// # Ok::<(), escapepod_pod5::Error>(())
    /// ```
    pub fn release_signal_rows(&self, signal_rows: &[u64]) -> Result<()> {
        #[cfg(unix)]
        {
            let Some(footer) = self.signal_ipc_footer() else {
                return Ok(());
            };
            let table = self.signal_table_bytes()?;
            let base = self.mmap.as_ptr() as usize;
            for &row in signal_rows {
                let chunk = footer.extract_signal_row(row, table)?;
                // `chunk.signal` borrows from `table`, which borrows from the
                // mapping, so this is an offset into the mapping.
                let start = chunk.signal.as_ptr() as usize - base;
                let len = chunk.signal.len();
                if len == 0 {
                    continue;
                }
                // SAFETY: the mapping is read-only and file-backed, so
                // `MADV_DONTNEED` only discards this process's page-table
                // entries for it; the next access faults the same bytes back
                // in from the page cache. No data is lost and no reference
                // into the mapping is invalidated. The range lies inside the
                // mapping (it is a slice of it), and memmap2 rounds the start
                // down to a page boundary itself.
                unsafe {
                    self.mmap.unchecked_advise_range(
                        memmap2::UncheckedAdvice::DontNeed,
                        start,
                        len,
                    )?;
                }
            }
        }
        #[cfg(not(unix))]
        let _ = signal_rows;
        Ok(())
    }

    /// Like [`Self::get_signal`] but decodes at most the first `max_samples`
    /// samples of the read — identical to `get_signal(..)[..max_samples]`, and
    /// shorter when the read is.
    ///
    /// For a consumer that already knows its boundary (adapter detection,
    /// fingerprinting, barcode windows) this skips the SVB16 decode of the
    /// unread tail, plus whole 128 KiB ZSTD blocks once a read is long enough
    /// to span several. It cannot skip a partial ZSTD block, so a read that
    /// fits in one — anything up to ~110k samples — saves the SVB16 stage only.
    pub fn get_signal_prefix(&self, signal_rows: &[u64], max_samples: usize) -> Result<Vec<i16>> {
        self.get_signal_impl(None, signal_rows, max_samples)
    }

    /// [`Self::get_signal`] that also verifies each chunk's `read_id` against
    /// `read_id` and errors, naming file, read and row, on a mismatch. Prefer
    /// it whenever the read's id is at hand: the reads-table locator is
    /// verified on lookup, this is the matching check on the signal side.
    pub fn get_signal_checked(&self, read_id: Uuid, signal_rows: &[u64]) -> Result<Vec<i16>> {
        self.get_signal_impl(Some(read_id), signal_rows, usize::MAX)
    }

    /// [`Self::get_signal_prefix`] with the `read_id` check of
    /// [`Self::get_signal_checked`].
    pub fn get_signal_prefix_checked(
        &self,
        read_id: Uuid,
        signal_rows: &[u64],
        max_samples: usize,
    ) -> Result<Vec<i16>> {
        self.get_signal_impl(Some(read_id), signal_rows, max_samples)
    }

    fn get_signal_impl(
        &self,
        expected: Option<Uuid>,
        signal_rows: &[u64],
        max_samples: usize,
    ) -> Result<Vec<i16>> {
        let Some(footer) = self.signal_ipc_footer() else {
            // No parseable signal footer (missing table / edge case): fall back
            // to Arrow's own IPC reader, which has no prefix path of its own.
            let mut all = self.get_signal_fallback(signal_rows)?;
            all.truncate(max_samples);
            return Ok(all);
        };

        let signal_bytes = self.signal_table_bytes()?;
        let raw_chunks = footer.extract_signal_rows(signal_rows, signal_bytes)?;
        super::signal_extractor::verify_chunk_ids(
            &raw_chunks,
            signal_rows,
            expected,
            &self.source_label(),
        )?;
        super::signal_extractor::decode_chunks(&raw_chunks, max_samples)
    }

    /// Fallback signal retrieval for edge cases (no signal metadata).
    fn get_signal_fallback(&self, signal_rows: &[u64]) -> Result<Vec<i16>> {
        let embedded = self
            .footer
            .signal_table()
            .ok_or_else(|| Error::MissingField("signal table".to_string()))?;

        let reader = self.create_arrow_reader(embedded)?;
        let mut all_samples = Vec::new();

        // Load all batches (original behavior)
        let mut signal_batches: Vec<RecordBatch> = Vec::new();
        for batch_result in reader {
            signal_batches.push(batch_result?);
        }

        for &row_idx in signal_rows {
            // Find which batch contains this row
            let mut cumulative_rows = 0u64;
            for batch in &signal_batches {
                let batch_rows = batch.num_rows() as u64;
                if row_idx < cumulative_rows + batch_rows {
                    let local_row = (row_idx - cumulative_rows) as usize;
                    let samples = self.extract_signal_from_batch(batch, local_row)?;
                    all_samples.extend(samples);
                    break;
                }
                cumulative_rows += batch_rows;
            }
        }

        Ok(all_samples)
    }

    /// Get all compressed signal chunks without decompressing.
    /// This is efficient for block-level copying during merge/filter operations.
    pub fn get_all_signal_compressed(&self) -> Result<Vec<CompressedSignalChunk>> {
        let embedded = self
            .footer
            .signal_table()
            .ok_or_else(|| Error::MissingField("signal table".to_string()))?;

        let reader = self.create_arrow_reader(embedded)?;
        let mut all_chunks = Vec::new();

        for batch_result in reader {
            let batch = batch_result?;
            self.extract_compressed_signal_from_batch(&batch, &mut all_chunks)?;
        }

        Ok(all_chunks)
    }

    /// Get signal batches as Arrow RecordBatches for direct batch-level copying.
    /// This is the fastest method for merge operations - copies batches without unpacking.
    /// Row count of every signal batch, straight from the Arrow IPC footer.
    ///
    /// O(number of batches) and no signal decode — the footer already carries
    /// the descriptors. Empty when the file has no signal table.
    pub fn signal_batch_row_counts(&self) -> Vec<u64> {
        self.signal_ipc_footer()
            .map(|f| f.record_batches.iter().map(|b| b.row_count).collect())
            .unwrap_or_default()
    }

    /// The first non-final signal batch whose row count differs from the
    /// first batch's, if the file has one.
    ///
    /// This crate reads signal by walking cumulative per-batch row counts, so a
    /// file like this reads back correctly HERE. Other readers — including the
    /// official `pod5` library and dorado — resolve a read's global signal
    /// index by assuming a constant batch stride, and for them one oversized
    /// batch shifts every index after it. So this is a **portability** fault,
    /// not a corruption we cannot handle, and the distinction matters: such a
    /// file looks perfect to `escpod` and silently loses reads in dorado.
    ///
    /// The final batch is exempt — it is legitimately short.
    pub fn nonuniform_signal_batch(&self) -> Option<NonUniformSignalBatch> {
        first_nonuniform_batch(&self.signal_batch_row_counts())
    }

    pub fn signal_batches(&self) -> Result<Vec<RecordBatch>> {
        let embedded = self
            .footer
            .signal_table()
            .ok_or_else(|| Error::MissingField("signal table".to_string()))?;

        let reader = self.create_arrow_reader(embedded)?;
        let mut batches = Vec::new();

        for batch_result in reader {
            batches.push(batch_result?);
        }

        Ok(batches)
    }

    /// Get raw bytes of the signal table for direct byte-level copying.
    /// This returns a slice into the memory-mapped file containing the complete
    /// Arrow IPC stream for the signal table.
    pub fn signal_table_bytes(&self) -> Result<&[u8]> {
        let embedded = self
            .footer
            .signal_table()
            .ok_or_else(|| Error::MissingField("signal table".to_string()))?;

        let start = embedded.offset as usize;
        let end = start + embedded.length as usize;

        if end > self.mmap.len() {
            return Err(Error::InvalidFooter(format!(
                "Signal table extends beyond file: {}..{} > {}",
                start,
                end,
                self.mmap.len()
            )));
        }

        Ok(&self.mmap[start..end])
    }

    /// Bulk extract decompressed signal for multiple reads.
    ///
    /// Takes a slice of `(key, signal_rows)` pairs and returns a Vec of
    /// `(key, Vec<i16>)` with the decompressed signal for each. Uses the fast
    /// raw byte extraction path (batch-grouped, no Arrow deserialization),
    /// which is much faster than calling `get_signal` per read.
    pub fn get_signal_bulk<K: Clone + Send>(
        &self,
        reads: &[(K, Vec<u64>)],
    ) -> Result<Vec<(K, Vec<i16>)>> {
        self.get_signal_bulk_prefix(reads, usize::MAX)
    }

    /// Like [`Self::get_signal_bulk`] but decodes at most the first
    /// `max_samples` samples of each read. See [`Self::get_signal_prefix`] for
    /// what a prefix does and does not save.
    pub fn get_signal_bulk_prefix<K: Clone + Send>(
        &self,
        reads: &[(K, Vec<u64>)],
        max_samples: usize,
    ) -> Result<Vec<(K, Vec<i16>)>> {
        use rayon::prelude::*;

        let signal_bytes = self.signal_table_bytes()?;
        let signal_footer = self.signal_footer_for_bulk(signal_bytes)?;

        // Flatten every read's rows into one list so the extraction is a single
        // batch-grouped, ascending-order sweep (see `get_compressed_signal_bulk`
        // for why that matters on a cold network filesystem).
        let row_indices: Vec<u64> = reads
            .iter()
            .flat_map(|(_key, rows)| rows.iter().copied())
            .collect();
        let raw_chunks = signal_footer.extract_signal_rows(&row_indices, signal_bytes)?;
        if raw_chunks.len() != row_indices.len() {
            // A requested row was out of bounds, so the returned chunks no
            // longer line up positionally with the reads that asked for them.
            return Err(Error::InvalidFooter(format!(
                "signal table returned {} chunks for {} requested rows",
                raw_chunks.len(),
                row_indices.len()
            )));
        }

        // Re-slice the flat chunk list back into per-read runs — the extraction
        // preserved input order, so each read's chunks are contiguous and in
        // the order its `signal_rows` listed them.
        let mut per_read: Vec<&[crate::arrow_ipc::RawSignalChunk<'_>]> =
            Vec::with_capacity(reads.len());
        let mut offset = 0usize;
        let source = self.source_label();
        for (_key, rows) in reads {
            let chunks = &raw_chunks[offset..offset + rows.len()];
            // A read's chunks must agree on their read_id (only the key, not
            // the id, is known here).
            super::signal_extractor::verify_chunk_ids(chunks, rows, None, &source)?;
            per_read.push(chunks);
            offset += rows.len();
        }

        // Decompress in parallel; VBZ decode is CPU-bound and reads are
        // independent. One read per task, so the per-read prefix budget stays
        // local to the task that spends it.
        let decoded: Vec<Result<Vec<i16>>> = per_read
            .par_iter()
            .map(|chunks| super::signal_extractor::decode_chunks(chunks, max_samples))
            .collect();

        reads
            .iter()
            .zip(decoded)
            .map(|((key, _), signal)| Ok((key.clone(), signal?)))
            .collect()
    }

    /// Bulk-extract **compressed** signal chunks for many reads in one pass.
    ///
    /// Like [`Self::get_signal_bulk`] but returns the raw VBZ bytes without
    /// decompressing — the primitive a demux/scan front-end wants when it will
    /// decompress on its own worker threads.
    ///
    /// Crucially, this uses the batch-grouped raw-byte path
    /// ([`ArrowIpcFooter::extract_signal_rows`]): every requested row is grouped
    /// by batch and each batch's bytes are read exactly once, in **ascending
    /// file order**. On a cold network filesystem that turns the scattered,
    /// per-read page faults of [`Self::get_compressed_signal_for_rows`] (which
    /// defeat kernel readahead) into a single sequential sweep. Doing one bulk
    /// call per worker chunk — instead of N parallel single-read calls — is the
    /// difference between single-digit MB/s and near-disk bandwidth on BeeGFS.
    pub fn get_compressed_signal_bulk<K: Clone>(
        &self,
        reads: &[(K, Vec<u64>)],
    ) -> Result<Vec<(K, Vec<CompressedSignalChunk>)>> {
        let signal_bytes = self.signal_table_bytes()?;
        let footer = self.signal_footer_for_bulk(signal_bytes)?;

        // Flatten to a single row list, keeping a back-reference to which read
        // and which position-within-read each row came from.
        let mut back_refs: Vec<(usize, usize)> = Vec::new();
        let mut row_indices: Vec<u64> = Vec::new();
        for (read_idx, (_key, rows)) in reads.iter().enumerate() {
            for (chunk_idx, &row) in rows.iter().enumerate() {
                back_refs.push((read_idx, chunk_idx));
                row_indices.push(row);
            }
        }

        // One batch-grouped, ascending-order sweep over the signal table.
        let raw_chunks = footer.extract_signal_rows(&row_indices, signal_bytes)?;
        if raw_chunks.len() != row_indices.len() {
            // A requested row was out of bounds; positional alignment with
            // `back_refs` would be wrong. Fall back to the per-read path.
            return reads
                .iter()
                .map(|(k, rows)| {
                    self.get_compressed_signal_for_rows(rows)
                        .map(|c| (k.clone(), c))
                })
                .collect();
        }

        // Reassemble per read, preserving chunk order within each read.
        let mut per_read: Vec<Vec<(usize, CompressedSignalChunk)>> = vec![Vec::new(); reads.len()];
        for (i, raw) in raw_chunks.iter().enumerate() {
            let (read_idx, chunk_idx) = back_refs[i];
            per_read[read_idx].push((
                chunk_idx,
                CompressedSignalChunk {
                    read_id: Uuid::from_bytes(raw.read_id),
                    samples: raw.samples,
                    data: Arc::from(raw.vbz_bytes()?),
                },
            ));
        }

        let mut results = Vec::with_capacity(reads.len());
        for ((key, _), mut chunks) in reads.iter().zip(per_read) {
            chunks.sort_by_key(|(idx, _)| *idx);
            let v: Vec<CompressedSignalChunk> = chunks.into_iter().map(|(_, c)| c).collect();
            results.push((key.clone(), v));
        }

        Ok(results)
    }

    /// Create a thread-safe `SignalExtractor` for parallel per-read signal extraction.
    ///
    /// The returned extractor borrows the memory-mapped signal table and can be
    /// shared across rayon threads (`Send + Sync`). Each thread can call
    /// `extractor.get_signal(&signal_rows)` independently without contention.
    pub fn signal_extractor(&self) -> Result<SignalExtractor<'_>> {
        let signal_bytes = self.signal_table_bytes()?;
        let footer = self.signal_footer_for_bulk(signal_bytes)?;

        Ok(SignalExtractor {
            signal_bytes,
            source: self.source_label(),
            footer,
        })
    }

    /// Prefetch signal table pages using madvise (if supported).
    /// This hints to the OS to read pages ahead, improving sequential read performance.
    pub fn prefetch_signal(&self) {
        if let Some(embedded) = self.footer.signal_table() {
            let start = embedded.offset as usize;
            let end = (start + embedded.length as usize).min(self.mmap.len());
            // Use madvise to hint sequential access
            #[cfg(unix)]
            {
                let _ = self.mmap.advise_range(
                    memmap2::Advice::WillNeed,
                    start,
                    end.saturating_sub(start),
                );
            }
            // Fallback for non-unix: touch pages manually
            #[cfg(not(unix))]
            {
                let signal_bytes = &self.mmap[start..end];
                let _ = signal_bytes
                    .iter()
                    .step_by(4096)
                    .fold(0u8, |acc, &b| acc.wrapping_add(b));
            }
        }
    }

    /// Get the total number of signal rows across all batches.
    pub fn signal_row_count(&self) -> Result<u64> {
        let embedded = match self.footer.signal_table() {
            Some(e) => e,
            None => return Ok(0),
        };

        let reader = self.create_arrow_reader(embedded)?;
        let mut count = 0u64;

        for batch_result in reader {
            count += batch_result?.num_rows() as u64;
        }

        Ok(count)
    }

    /// Get compressed signal chunks for specific row indices only.
    /// This is more efficient than get_all_signal_compressed() when only a subset
    /// of reads are needed (e.g., for filter operations).
    ///
    /// Slices each requested row's compressed bytes directly out of the mmap via
    /// the cached signal footer — no whole-batch Arrow deserialization. For many
    /// rows in one call, prefer [`Self::get_compressed_signal_bulk`], which reads
    /// batches in ascending file order for sequential I/O.
    pub fn get_compressed_signal_for_rows(
        &self,
        signal_rows: &[u64],
    ) -> Result<Vec<CompressedSignalChunk>> {
        let Some(footer) = self.signal_ipc_footer() else {
            // Fallback: load all and filter (less efficient)
            let all_signal = self.get_all_signal_compressed()?;
            let mut result = Vec::with_capacity(signal_rows.len());
            for &idx in signal_rows {
                if let Some(chunk) = all_signal.get(idx as usize) {
                    result.push(chunk.clone());
                }
            }
            return Ok(result);
        };

        let signal_bytes = self.signal_table_bytes()?;
        let raw_chunks = footer.extract_signal_rows(signal_rows, signal_bytes)?;
        raw_chunks
            .iter()
            .map(|raw| {
                Ok(CompressedSignalChunk {
                    read_id: Uuid::from_bytes(raw.read_id),
                    samples: raw.samples,
                    data: Arc::from(raw.vbz_bytes()?),
                })
            })
            .collect::<Result<Vec<_>>>()
    }

    /// Extract compressed signal chunks from a batch.
    fn extract_compressed_signal_from_batch(
        &self,
        batch: &RecordBatch,
        chunks: &mut Vec<CompressedSignalChunk>,
    ) -> Result<()> {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;

        let read_id_col = batch
            .column_by_name("read_id")
            .ok_or_else(|| Error::MissingField("read_id column".to_string()))?;
        let signal_col = batch
            .column_by_name("signal")
            .ok_or_else(|| Error::MissingField("signal column".to_string()))?;
        let samples_col = batch
            .column_by_name("samples")
            .ok_or_else(|| Error::MissingField("samples column".to_string()))?;

        let read_id_array =
            read_id_col
                .as_fixed_size_binary_opt()
                .ok_or_else(|| Error::InvalidField {
                    field: "read_id".to_string(),
                    message: "Expected FixedSizeBinaryArray".to_string(),
                })?;

        let signal_array = signal_col.as_binary_opt::<i64>();
        let signal_list = signal_col.as_list_opt::<i64>();
        if signal_array.is_none() && signal_list.is_none() {
            return Err(Error::InvalidField {
                field: "signal".to_string(),
                message: "Expected LargeBinaryArray or LargeListArray<Int16>".to_string(),
            });
        }

        let samples_array = samples_col
            .as_primitive_opt::<UInt32Type>()
            .ok_or_else(|| Error::InvalidField {
                field: "samples".to_string(),
                message: "Expected UInt32Array".to_string(),
            })?;

        for row in 0..batch.num_rows() {
            let read_id_bytes = read_id_array.value(row);
            let read_id =
                Uuid::from_slice(read_id_bytes).map_err(|e| Error::InvalidUuid(e.to_string()))?;
            let samples = samples_array.value(row);
            let data: Arc<[u8]> = match (signal_array, signal_list) {
                (Some(a), _) => Arc::from(a.value(row)),
                (None, Some(l)) => {
                    // Uncompressed table: block-copy consumers expect VBZ.
                    let raw = Self::list_row_i16(l, row)?;
                    Arc::from(compression::compress_signal(&raw)?)
                }
                (None, None) => unreachable!("checked above"),
            };

            chunks.push(CompressedSignalChunk {
                read_id,
                samples,
                data,
            });
        }

        Ok(())
    }

    /// One row of an uncompressed (`LargeList<Int16>`) signal column.
    fn list_row_i16(list: &arrow::array::LargeListArray, row: usize) -> Result<Vec<i16>> {
        use arrow::array::AsArray;
        use arrow::datatypes::Int16Type;

        let values = list.value(row);
        let ints = values
            .as_primitive_opt::<Int16Type>()
            .ok_or_else(|| Error::InvalidField {
                field: "signal".to_string(),
                message: "Expected Int16 list values".to_string(),
            })?;
        Ok(ints.values().to_vec())
    }

    /// Extract signal samples from a signal table batch row.
    fn extract_signal_from_batch(&self, batch: &RecordBatch, row: usize) -> Result<Vec<i16>> {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt32Type;

        // Get signal column (LargeBinary with VBZ data)
        let signal_col = batch
            .column_by_name("signal")
            .ok_or_else(|| Error::MissingField("signal column".to_string()))?;

        // Get samples column for count
        let samples_col = batch
            .column_by_name("samples")
            .ok_or_else(|| Error::MissingField("samples column".to_string()))?;

        let samples_array = samples_col
            .as_primitive_opt::<UInt32Type>()
            .ok_or_else(|| Error::InvalidField {
                field: "samples".to_string(),
                message: "Expected UInt32Array".to_string(),
            })?;

        let sample_count = samples_array.value(row) as usize;

        // Uncompressed table (`LargeList<Int16>`): the samples are stored as-is.
        if let Some(list) = signal_col.as_list_opt::<i64>() {
            return Self::list_row_i16(list, row);
        }

        // Handle signal data (LargeBinary for VBZ)
        let signal_array =
            signal_col
                .as_binary_opt::<i64>()
                .ok_or_else(|| Error::InvalidField {
                    field: "signal".to_string(),
                    message: "Expected LargeBinaryArray or LargeListArray<Int16>".to_string(),
                })?;

        let compressed_data = signal_array.value(row);

        // Decompress VBZ data
        compression::decompress_signal(compressed_data, sample_count)
    }

    /// Extract a read from a record batch at the given row.
    ///
    /// This is useful for batch-level parallel processing where you want to
    /// process batches in parallel using rayon.
    pub fn read_from_batch(batch: &RecordBatch, row: usize) -> Result<ReadData> {
        extract_read_from_batch(batch, row, true)
    }

    /// Get all read IDs from the file efficiently (reads only the read_id column).
    ///
    /// This is much faster than iterating over all reads when you only need the IDs,
    /// as it uses Arrow column projection to avoid loading other columns.
    pub fn read_ids(&self) -> Result<Vec<Uuid>> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        // Create reader with projection for just the read_id column (index 0)
        let reader = self.create_arrow_reader_with_projection(embedded, Some(vec![0]))?;

        let mut read_ids = Vec::new();
        for batch_result in reader {
            Self::extract_uuids_from_batch(&batch_result?, &mut read_ids);
        }

        Ok(read_ids)
    }

    /// Append every valid read-id UUID from column 0 (a `FixedSizeBinaryArray`)
    /// of a read_id-projected reads batch to `out`. Rows that don't parse as a
    /// UUID are skipped; a non-binary column 0 contributes nothing.
    fn extract_uuids_from_batch(batch: &RecordBatch, out: &mut Vec<Uuid>) {
        use arrow::array::{Array, AsArray};
        if let Some(col) = batch.column(0).as_fixed_size_binary_opt() {
            out.reserve(col.len());
            for row in 0..col.len() {
                if let Ok(uuid) = Uuid::from_slice(col.value(row)) {
                    out.push(uuid);
                }
            }
        }
    }

    /// Get read IDs from a specific batch efficiently (reads only the read_id column).
    pub fn read_ids_from_batch(&self, batch_idx: usize) -> Result<Vec<Uuid>> {
        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        // Create reader with projection for just the read_id column (index 0)
        let mut reader = self.create_arrow_reader_with_projection(embedded, Some(vec![0]))?;

        if batch_idx >= reader.num_batches() {
            return Err(Error::BatchIndexOutOfBounds {
                index: batch_idx,
                max: reader.num_batches(),
            });
        }

        // Seek directly to the batch via the IPC footer's block offsets (O(1))
        // instead of decoding every preceding batch.
        reader.set_index(batch_idx)?;

        let batch = reader.next().ok_or_else(|| Error::BatchIndexOutOfBounds {
            index: batch_idx,
            max: reader.num_batches(),
        })??;

        let mut read_ids = Vec::new();
        Self::extract_uuids_from_batch(&batch, &mut read_ids);

        Ok(read_ids)
    }

    // ------------------------------------------------------------------
    // Read index: cached UUID → (batch_idx, row) mapping
    // ------------------------------------------------------------------

    /// Get the path to the `.p5s` sidecar file for this POD5.
    fn p5s_path(&self) -> Option<PathBuf> {
        self.file_path.as_ref().map(crate::sidecar::sidecar_path)
    }

    /// The identity a `.p5s` sidecar for this file must be bound to.
    pub fn sidecar_identity(&self) -> Result<crate::sidecar::Pod5Identity> {
        let file_id = Uuid::parse_str(self.file_identifier())
            .map_err(|e| Error::InvalidUuid(e.to_string()))?;
        Ok(crate::sidecar::Pod5Identity {
            file_id,
            size: self.mmap.len() as u64,
        })
    }

    /// Build the read index from a column-projected scan of the reads table.
    ///
    /// Projects only column 0 (read_id) to avoid parsing all 22 columns.
    pub(crate) fn build_read_index_from_scan(&self) -> Result<ReadIndex> {
        use arrow::array::{Array, AsArray};

        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;

        let started = std::time::Instant::now();
        let reader = self.create_arrow_reader_with_projection(embedded, Some(vec![0]))?;

        let mut batches = 0usize;
        let mut entries = Vec::new();
        for (batch_idx, batch_result) in reader.enumerate() {
            let batch = batch_result?;
            let col =
                batch
                    .column(0)
                    .as_fixed_size_binary_opt()
                    .ok_or_else(|| Error::InvalidField {
                        field: "read_id".to_string(),
                        message: "Expected FixedSizeBinaryArray".to_string(),
                    })?;
            batches += 1;
            entries.reserve(col.len());
            for row in 0..col.len() {
                let bytes = col.value(row);
                if bytes.len() == 16 {
                    let uuid_bytes: [u8; 16] = bytes.try_into().unwrap();
                    entries.push((uuid_bytes, batch_idx as u32, row as u32));
                }
            }
        }
        entries.sort_unstable_by_key(|e| e.0);
        tracing::debug!(
            reads = entries.len(),
            batches,
            elapsed_ms = started.elapsed().as_millis(),
            "read index built from a projected scan"
        );
        Ok(ReadIndex { entries })
    }

    /// Try to load the read index from the `.p5s` sidecar.
    ///
    /// Returns `Ok(None)` if no sidecar exists.
    /// Returns `Err` if one exists but is invalid or stale.
    fn load_sidecar_index(&self) -> Result<Option<ReadIndex>> {
        let p5s_path = match self.p5s_path() {
            Some(p) => p,
            None => return Ok(None),
        };
        // Entries only. The full reader would also materialise every
        // annotation column — one `String` per read per label column — which
        // an index lookup never looks at.
        let entries =
            match crate::sidecar::read_sidecar_entries(&p5s_path, &self.sidecar_identity()?)? {
                Some(e) => e,
                None => return Ok(None),
            };
        // Sidecar entries are already UUID-sorted.
        Ok(Some(ReadIndex { entries }))
    }

    /// The read index **if it is already resident**, without building one.
    ///
    /// The non-committing half of [`Self::read_index`]: it never loads a
    /// sidecar and never scans, so it is the only way to ask whether this
    /// reader is warm without making it warm. [`crate::ReaderCache`] warms the
    /// index before a reader is shared; this is how that ordering is
    /// observable (and testable) at all.
    pub fn read_index_if_built(&self) -> Option<&ReadIndex> {
        self.read_index.get()
    }

    /// Is there a `.p5s` sidecar on disk that this reader could take its read
    /// index from?
    ///
    /// Schema metadata only — it never decodes the (potentially
    /// multi-million-row) index, so a command may ask before deciding whether
    /// to tell the user about `escpod sidecar index`.
    ///
    /// A sidecar that exists but does not load — wrong version, bound to a
    /// different POD5 — answers `false` here. That is a hint, not the ruling:
    /// [`Self::read_index`] is where such a sidecar is an *error* rather than
    /// a reason to fall back, and it stays that way. This predicate exists so
    /// that "you have no index" can be said before the lookup starts, not to
    /// classify why.
    pub fn has_sidecar_index(&self) -> bool {
        self.sidecar_metadata().is_some()
    }

    /// Get or lazily build the read UUID index.
    ///
    /// Checks for a `.p5s` sidecar first and falls back to a column-projected
    /// scan of the reads table. Either way the result is cached on the reader,
    /// so the cost is paid once per `Reader`, not once per lookup — and once
    /// per *file* if readers are shared through [`crate::ReaderCache`].
    ///
    /// A sidecar that exists but is bound to another POD5 is an **error**, not
    /// a reason to fall back: it is never silently stepped over in favour of a
    /// scan that would have worked, because that would turn a stale index into
    /// a slow success instead of a loud failure.
    pub fn read_index(&self) -> Result<&ReadIndex> {
        if let Some(idx) = self.read_index.get() {
            return Ok(idx);
        }
        // Build outside the lock — may race with another thread, but
        // get_or_init will discard the extra copy.
        let index = match self.load_sidecar_index()? {
            Some(index) => index,
            None => {
                // Loud above the threshold, because a build of that size is
                // worth knowing about — but still a build. Falling back to a
                // scan here is the bug this replaced (escapepod-rs#251).
                let reads = self.read_count().unwrap_or(0);
                if reads > autoindex_max() {
                    tracing::warn!(
                        file = ?self.file_path,
                        reads,
                        "no .p5s sidecar; building an in-memory read index for a \
                         large file — run `escpod sidecar index` to persist it and skip \
                         this on every future open"
                    );
                } else {
                    tracing::debug!(
                        file = ?self.file_path,
                        reads,
                        "no .p5s sidecar; building the read index in memory \
                         (`escpod sidecar index` persists it across processes)"
                    );
                }
                self.build_read_index_from_scan()?
            }
        };
        Ok(self.read_index.get_or_init(|| index))
    }

    /// Measure the signal table's per-batch row counts by actually reading
    /// every batch header, ignoring any cached geometry.
    ///
    /// This is the expensive walk itself. Only `escpod sidecar index` should want it:
    /// its whole job is to pay a cost once so that later opens do not, and a
    /// command that *writes* the cache must not seed it from the cache.
    fn measure_signal_batch_rows(&self) -> Vec<u64> {
        let Some(embedded) = self.footer.signal_table() else {
            return Vec::new();
        };
        let start = embedded.offset as usize;
        let end = start + embedded.length as usize;
        let Some(slice) = self.mmap.get(start..end) else {
            return Vec::new();
        };
        match ArrowIpcFooter::parse_with_row_counts(slice, None) {
            Ok(footer) => footer.record_batches.iter().map(|b| b.row_count).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Build the read index and write it to the `.p5s` sidecar.
    ///
    /// Annotations in a valid existing sidecar are preserved; a stale or
    /// unreadable sidecar is replaced outright (its contents were bound to
    /// a different file and unusable anyway). This is called by the
    /// `escpod sidecar index` CLI command.
    ///
    /// Also records the signal table's batch geometry, which is the other
    /// per-file constant a reader would otherwise rediscover the hard way —
    /// see [`crate::sidecar::P5S_SIGNAL_BATCH_ROWS_KEY`]. Measured here rather
    /// than carried over, because this is the command that exists to measure.
    pub fn build_and_write_index<P: AsRef<Path>>(&self, output: P) -> Result<usize> {
        use crate::sidecar::{SidecarLoad, SidecarStamp, load_sidecar_for_write};

        let identity = self.sidecar_identity()?;
        // Fingerprint first, so the guard covers the scan and the walk below
        // rather than just the instant before the rename.
        let stamp = SidecarStamp::of(output.as_ref());

        let index = self.build_read_index_from_scan()?;
        let count = index.len();

        let started = std::time::Instant::now();
        let batch_rows = self.measure_signal_batch_rows();
        tracing::debug!(
            batches = batch_rows.len(),
            elapsed_ms = started.elapsed().as_millis(),
            "measured signal batch geometry"
        );

        // Which failures justify starting from an empty sidecar is the whole
        // question here. `Err(_) => Sidecar::default()` used to answer "all of
        // them", which quietly turned a transient read error — or a version
        // this build does not know — into the permanent loss of barcode and
        // score columns that a demux run spent hours producing. Only an absent
        // sidecar, or one proven to describe a different POD5, is safe to
        // replace.
        let mut sidecar = match load_sidecar_for_write(output.as_ref(), &identity) {
            SidecarLoad::Loaded(existing) => *existing,
            SidecarLoad::Absent => crate::sidecar::Sidecar::default(),
            SidecarLoad::Foreign(e) => {
                tracing::warn!(
                    "{e} — rebuilding; any annotations or scores it held described \
                     another file and are discarded"
                );
                crate::sidecar::Sidecar::default()
            }
            SidecarLoad::Unreadable(e) => return Err(e),
        };
        sidecar.set_entries(index.entries.clone());
        // Empty means the measure failed, and `set_signal_batch_rows` declines
        // it rather than erasing what a previous run recorded.
        sidecar.set_signal_batch_rows(batch_rows);
        crate::sidecar::write_sidecar_file_checked(
            output.as_ref(),
            &identity,
            &sidecar,
            stamp.as_ref(),
        )?;
        Ok(count)
    }

    /// Write `sidecar` next to this POD5, recording the signal batch geometry
    /// if it does not already carry it.
    ///
    /// **The funnel every sidecar write should go through.** The geometry is a
    /// per-file constant that costs a scattered read of every batch header to
    /// recover (see [`crate::sidecar::P5S_SIGNAL_BATCH_ROWS_KEY`]), so a
    /// sidecar that omits it condemns every later open to pay again. It used
    /// to be recorded only by [`Self::build_and_write_index`], which meant the
    /// sidecars real workflows actually produce — `demux --annotate`,
    /// `escpod sidecar annotate` — never had it, and re-measured on every run.
    /// Routing the writes through here is what makes that impossible to
    /// forget in a path added later.
    ///
    /// Costs nothing when the sidecar already carries a geometry: identity
    /// binding has already proved the POD5 is the same file, so a recorded
    /// value cannot have gone stale under it. Otherwise this is
    /// [`Self::signal_batch_row_counts`], which is free if the footer is
    /// already parsed on this reader and a full walk if it is not.
    ///
    /// [`Self::build_and_write_index`] deliberately does **not** use this: it
    /// is the command whose job is to rebuild the cache, so it re-measures
    /// even when a value is present.
    /// `stamp` is the fingerprint the caller took when it *read* the sidecar it
    /// is now writing back; the write is refused if the file changed since.
    /// Pass `None` only when writing a sidecar that was not read first.
    pub fn write_sidecar<P: AsRef<Path>>(
        &self,
        output: P,
        sidecar: &mut crate::sidecar::Sidecar,
        stamp: Option<&crate::sidecar::SidecarStamp>,
    ) -> Result<()> {
        let identity = self.sidecar_identity()?;
        if sidecar.signal_batch_rows().is_none() {
            let started = std::time::Instant::now();
            let batch_rows = self.signal_batch_row_counts();
            tracing::debug!(
                batches = batch_rows.len(),
                elapsed_ms = started.elapsed().as_millis(),
                "recording signal batch geometry in a sidecar that lacked it"
            );
            sidecar.set_signal_batch_rows(batch_rows);
        }
        crate::sidecar::write_sidecar_file_checked(output.as_ref(), &identity, sidecar, stamp)
    }

    /// Add the signal batch geometry to an existing sidecar, touching nothing
    /// else.
    ///
    /// The safe way to complete a sidecar that has a read index but no
    /// geometry — which is every sidecar `demux --annotate` wrote before the
    /// geometry existed. The alternative, [`Self::build_and_write_index`],
    /// re-scans the reads table and rewrites every column, and a rebuild is a
    /// bad trade when the only thing missing is a cache: the columns it would
    /// pass through are barcode assignments and scores that took hours to
    /// compute and exist nowhere else. This loads, sets one metadata key, and
    /// writes.
    ///
    /// Returns whether anything was written — `false` when the sidecar already
    /// had a geometry, or when there is no sidecar to complete.
    pub fn complete_sidecar_geometry<P: AsRef<Path>>(&self, output: P) -> Result<bool> {
        use crate::sidecar::{SidecarLoad, SidecarStamp, load_sidecar_for_write};

        let identity = self.sidecar_identity()?;
        let stamp = SidecarStamp::of(output.as_ref());
        let mut sidecar = match load_sidecar_for_write(output.as_ref(), &identity) {
            SidecarLoad::Loaded(sc) => *sc,
            // Nothing to complete, and nothing to lose either way. Building a
            // sidecar from scratch is `build_and_write_index`'s job, not this
            // one's — this exists precisely to avoid doing that by accident.
            SidecarLoad::Absent => return Ok(false),
            SidecarLoad::Foreign(e) | SidecarLoad::Unreadable(e) => return Err(e),
        };
        if sidecar.signal_batch_rows().is_some() {
            return Ok(false);
        }
        self.write_sidecar(output.as_ref(), &mut sidecar, stamp.as_ref())?;
        Ok(true)
    }

    // ------------------------------------------------------------------
    // Targeted batch access — indexed or single-pass
    // ------------------------------------------------------------------

    /// Look up signal rows for a set of target UUIDs.
    ///
    /// Goes through the read index, which is built on first use and cached
    /// (see [`Self::read_index`]), so only batches holding a target are
    /// touched. See [`Self::reads_by_ids`] for why this is preferred to a
    /// scan even on the first call.
    pub fn find_signal_rows_by_ids(
        &self,
        target_ids: &HashSet<Uuid>,
    ) -> Result<Vec<(Uuid, Vec<u64>)>> {
        self.find_signal_rows_indexed(target_ids)
    }

    /// Look up signal rows and calibration data for a set of target UUIDs.
    ///
    /// Same strategy as [`Self::find_signal_rows_by_ids`], and the same
    /// reasoning as [`Self::reads_by_ids`] for why it indexes rather than
    /// scans — but projected to the five columns a signal fetch actually
    /// needs, so it is the lookup a classifier wants: it never materialises
    /// the read strings or the twelve per-read scalars that a `ReadData`
    /// carries.
    pub fn find_signal_rows_with_calibration_by_ids(
        &self,
        target_ids: &HashSet<Uuid>,
    ) -> Result<Vec<SignalCalibration>> {
        self.find_signal_rows_with_calibration_indexed(target_ids)
    }

    /// Retrieve full `ReadData` for a set of target UUIDs.
    ///
    /// Groups targets by batch through the read index, opens a full-column
    /// reader, and seeks directly to each target batch — only batches that
    /// contain a target UUID are deserialized.
    ///
    /// This always goes through [`Self::read_index`], building the index on
    /// the first call when no `.p5s` sidecar exists, rather than falling back
    /// to a scan. Building is not the more expensive option even for a single
    /// call: the index *is* a scan, projected to the `read_id` column, so it
    /// moves strictly fewer bytes than one execution of the full 22-column
    /// scan it replaces — and it is cached on the reader, so every later
    /// lookup is a seek instead of another pass over the file.
    ///
    /// The early exit a scan offers ("stop once all targets are found") does
    /// not rescue it in the access pattern that matters: targets typically
    /// arrive in BAM order, which is unrelated to POD5 storage order, so the
    /// last one sits near EOF and the scan runs to the end of the file anyway.
    ///
    /// Persist the index with `escpod sidecar index` to skip the build entirely.
    pub fn reads_by_ids(&self, target_ids: &HashSet<Uuid>) -> Result<Vec<ReadData>> {
        if target_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.reads_by_ids_indexed(target_ids)
    }

    fn reads_by_ids_indexed(&self, target_ids: &HashSet<Uuid>) -> Result<Vec<ReadData>> {
        let index = self.read_index()?;

        let mut batch_targets: BTreeMap<usize, Vec<(Uuid, usize)>> = BTreeMap::new();
        for uuid in target_ids {
            if let Some((batch_idx, row_idx)) = index.get(uuid) {
                batch_targets
                    .entry(batch_idx)
                    .or_default()
                    .push((*uuid, row_idx));
            }
        }

        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        let mut reader = self.create_arrow_reader(embedded)?;

        let mut results = Vec::with_capacity(target_ids.len());
        for (batch_idx, targets) in batch_targets {
            reader.set_index(batch_idx)?;
            let batch = reader.next().ok_or_else(|| Error::BatchIndexOutOfBounds {
                index: batch_idx,
                max: reader.num_batches(),
            })??;
            // Resolve columns once per batch, then loop targets.
            let view = ReadsBatchView::new(&batch, true)?;
            for (uuid, row) in targets {
                view.verify_row(uuid, batch_idx, row)?;
                results.push(view.read(row)?);
            }
        }
        Ok(results)
    }

    // ---- Indexed path (two-pass: index lookup → targeted batch fetch) ----

    fn find_signal_rows_indexed(
        &self,
        target_ids: &HashSet<Uuid>,
    ) -> Result<Vec<(Uuid, Vec<u64>)>> {
        use arrow::array::AsArray;
        use arrow::datatypes::UInt64Type;

        let index = self.read_index()?;

        let mut batch_targets: BTreeMap<usize, Vec<(Uuid, usize)>> = BTreeMap::new();
        for uuid in target_ids {
            if let Some((batch_idx, row_idx)) = index.get(uuid) {
                batch_targets
                    .entry(batch_idx)
                    .or_default()
                    .push((*uuid, row_idx));
            }
        }

        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        let projection = Self::column_indices(
            &self.create_arrow_reader(embedded)?.schema(),
            &["read_id", "signal"],
        )?;
        let mut reader = self.create_arrow_reader_with_projection(embedded, Some(projection))?;

        let mut results = Vec::with_capacity(target_ids.len());
        for (batch_idx, targets) in batch_targets {
            reader.set_index(batch_idx)?;
            let batch = reader.next().ok_or_else(|| Error::BatchIndexOutOfBounds {
                index: batch_idx,
                max: reader.num_batches(),
            })??;
            let signal_col = batch
                .column_by_name("signal")
                .ok_or_else(|| Error::MissingField("signal".to_string()))?
                .as_list_opt::<i32>()
                .ok_or_else(|| Error::InvalidField {
                    field: "signal".to_string(),
                    message: "Expected ListArray".to_string(),
                })?;
            // read_id is already in the projection; without this the returned
            // signal would carry the *queried* UUID whatever row it came from.
            let read_ids = crate::arrow_helpers::read_id_column(&batch)?;
            for (uuid, row) in targets {
                crate::arrow_helpers::verify_index_row(read_ids, uuid, batch_idx, row)?;
                let values = signal_col.value(row);
                let u64_arr =
                    values
                        .as_primitive_opt::<UInt64Type>()
                        .ok_or_else(|| Error::InvalidField {
                            field: "signal".to_string(),
                            message: "Expected UInt64Array values".to_string(),
                        })?;
                results.push((uuid, u64_arr.values().to_vec()));
            }
        }
        Ok(results)
    }

    /// Positions of `names` in `schema`, in the order given.
    pub(crate) fn column_indices(
        schema: &arrow::datatypes::Schema,
        names: &[&str],
    ) -> Result<Vec<usize>> {
        names
            .iter()
            .map(|name| {
                schema
                    .index_of(name)
                    .map_err(|_| Error::MissingField((*name).to_string()))
            })
            .collect()
    }

    fn find_signal_rows_with_calibration_indexed(
        &self,
        target_ids: &HashSet<Uuid>,
    ) -> Result<Vec<SignalCalibration>> {
        use arrow::array::AsArray;
        use arrow::datatypes::{Float32Type, Int16Type, UInt64Type};

        let index = self.read_index()?;

        let mut batch_targets: BTreeMap<usize, Vec<(Uuid, usize)>> = BTreeMap::new();
        for uuid in target_ids {
            if let Some((batch_idx, row_idx)) = index.get(uuid) {
                batch_targets
                    .entry(batch_idx)
                    .or_default()
                    .push((*uuid, row_idx));
            }
        }

        // A dataset asks every file about every id, so most calls own nothing.
        if batch_targets.is_empty() {
            return Ok(Vec::new());
        }

        let embedded = self
            .footer
            .reads_table()
            .ok_or_else(|| Error::MissingField("reads table".to_string()))?;
        // Resolved by name: a schema that inserts a column ahead of these
        // would otherwise shift a hardcoded index onto the wrong data.
        let projection = Self::column_indices(
            &self.create_arrow_reader(embedded)?.schema(),
            &[
                "read_id",
                "signal",
                "calibration_offset",
                "calibration_scale",
                "run_info",
            ],
        )?;
        let mut reader = self.create_arrow_reader_with_projection(embedded, Some(projection))?;

        let mut results = Vec::with_capacity(target_ids.len());
        for (batch_idx, targets) in batch_targets {
            reader.set_index(batch_idx)?;
            let batch = reader.next().ok_or_else(|| Error::BatchIndexOutOfBounds {
                index: batch_idx,
                max: reader.num_batches(),
            })??;
            let signal_col = batch
                .column_by_name("signal")
                .ok_or_else(|| Error::MissingField("signal".to_string()))?
                .as_list_opt::<i32>()
                .ok_or_else(|| Error::InvalidField {
                    field: "signal".to_string(),
                    message: "Expected ListArray".to_string(),
                })?;
            let cal_offset_col = batch
                .column_by_name("calibration_offset")
                .ok_or_else(|| Error::MissingField("calibration_offset".to_string()))?
                .as_primitive_opt::<Float32Type>()
                .ok_or_else(|| Error::InvalidField {
                    field: "calibration_offset".to_string(),
                    message: "Expected Float32Array".to_string(),
                })?;
            let cal_scale_col = batch
                .column_by_name("calibration_scale")
                .ok_or_else(|| Error::MissingField("calibration_scale".to_string()))?
                .as_primitive_opt::<Float32Type>()
                .ok_or_else(|| Error::InvalidField {
                    field: "calibration_scale".to_string(),
                    message: "Expected Float32Array".to_string(),
                })?;
            let run_info_keys = batch
                .column_by_name("run_info")
                .ok_or_else(|| Error::MissingField("run_info".to_string()))?
                .as_dictionary_opt::<Int16Type>()
                .ok_or_else(|| Error::InvalidField {
                    field: "run_info".to_string(),
                    message: "Expected DictionaryArray<Int16>".to_string(),
                })?
                .keys();
            // read_id is already in the projection; without this the returned
            // signal and calibration would carry the *queried* UUID whatever
            // row they came from.
            let read_ids = crate::arrow_helpers::read_id_column(&batch)?;
            for (uuid, row) in targets {
                crate::arrow_helpers::verify_index_row(read_ids, uuid, batch_idx, row)?;
                let values = signal_col.value(row);
                let u64_arr =
                    values
                        .as_primitive_opt::<UInt64Type>()
                        .ok_or_else(|| Error::InvalidField {
                            field: "signal".to_string(),
                            message: "Expected UInt64Array values".to_string(),
                        })?;
                results.push(SignalCalibration {
                    read_id: uuid,
                    signal_rows: u64_arr.values().to_vec(),
                    calibration_offset: cal_offset_col.value(row),
                    calibration_scale: cal_scale_col.value(row),
                    run_info_index: run_info_keys.value(row) as u32,
                });
            }
        }
        Ok(results)
    }

    // ---- Single-pass path (no index — column-projected scan with inline filter) ----

    /// Create an Arrow IPC file reader for an embedded file.
    fn create_arrow_reader(
        &self,
        embedded: &crate::footer::EmbeddedFile,
    ) -> Result<ArrowFileReader<Cursor<&[u8]>>> {
        self.create_arrow_reader_with_projection(embedded, None)
    }

    /// Create an Arrow IPC file reader with optional column projection.
    fn create_arrow_reader_with_projection(
        &self,
        embedded: &crate::footer::EmbeddedFile,
        projection: Option<Vec<usize>>,
    ) -> Result<ArrowFileReader<Cursor<&[u8]>>> {
        let start = embedded.offset as usize;
        let end = start + embedded.length as usize;

        if end > self.mmap.len() {
            return Err(Error::InvalidFooter(format!(
                "Embedded file extends beyond file end: {} + {} > {}",
                start,
                embedded.length,
                self.mmap.len()
            )));
        }

        let slice = &self.mmap[start..end];
        let cursor = Cursor::new(slice);
        ArrowFileReader::try_new(cursor, projection).map_err(Error::from)
    }

    /// Load run info from the run info table.
    fn load_run_info(mmap: &Mmap, footer: &Footer) -> Result<Vec<RunInfoData>> {
        let embedded = match footer.run_info_table() {
            Some(e) => e,
            None => return Ok(Vec::new()),
        };

        let start = embedded.offset as usize;
        let end = start + embedded.length as usize;

        if end > mmap.len() {
            return Err(Error::InvalidFooter(
                "Run info table extends beyond file".to_string(),
            ));
        }

        let slice = &mmap[start..end];
        let cursor = Cursor::new(slice);
        let reader = ArrowFileReader::try_new(cursor, None)?;

        let mut run_infos = Vec::new();
        for batch_result in reader {
            let batch = batch_result?;
            for row in 0..batch.num_rows() {
                run_infos.push(Self::run_info_from_batch(&batch, row)?);
            }
        }

        Ok(run_infos)
    }

    /// Extract RunInfoData from a batch row.
    fn run_info_from_batch(batch: &RecordBatch, row: usize) -> Result<RunInfoData> {
        let ext = BatchFieldExtractor::new(batch, row);

        // Parse context_tags map if present
        let context_tags = Self::parse_map_column(batch, "context_tags", row);

        // Parse tracking_id map if present
        let tracking_id = Self::parse_map_column(batch, "tracking_id", row);

        Ok(RunInfoData {
            acquisition_id: ext.get_string("acquisition_id")?,
            acquisition_start_time: ext.get_timestamp("acquisition_start_time")?,
            adc_max: ext.get_i16("adc_max")?,
            adc_min: ext.get_i16("adc_min")?,
            context_tags,
            experiment_name: ext.get_string("experiment_name").unwrap_or_default(),
            flow_cell_id: ext.get_string("flow_cell_id").unwrap_or_default(),
            flow_cell_product_code: ext.get_string("flow_cell_product_code").unwrap_or_default(),
            protocol_name: ext.get_string("protocol_name").unwrap_or_default(),
            protocol_run_id: ext.get_string("protocol_run_id").unwrap_or_default(),
            protocol_start_time: ext.get_timestamp("protocol_start_time").unwrap_or(0),
            sample_id: ext.get_string("sample_id").unwrap_or_default(),
            sample_rate: ext.get_u16("sample_rate")?,
            sequencing_kit: ext.get_string("sequencing_kit").unwrap_or_default(),
            sequencer_position: ext.get_string("sequencer_position").unwrap_or_default(),
            sequencer_position_type: ext
                .get_string("sequencer_position_type")
                .unwrap_or_default(),
            software: ext.get_string("software").unwrap_or_default(),
            system_name: ext.get_string("system_name").unwrap_or_default(),
            system_type: ext.get_string("system_type").unwrap_or_default(),
            tracking_id,
        })
    }

    /// Parse a Map column into a HashMap.
    fn parse_map_column(batch: &RecordBatch, name: &str, row: usize) -> HashMap<String, String> {
        use arrow::array::{Array, AsArray};

        let Some(col) = batch.column_by_name(name) else {
            return HashMap::new();
        };

        let Some(map_array) = col.as_map_opt() else {
            return HashMap::new();
        };

        let mut result = HashMap::new();

        // Get the entries for this row as a StructArray. `MapArray::value`
        // already yields a concrete `StructArray`, so no downcast is needed.
        let struct_array = map_array.value(row);

        if struct_array.num_columns() >= 2
            && let (Some(keys), Some(values)) = (
                struct_array.column(0).as_string_opt::<i32>(),
                struct_array.column(1).as_string_opt::<i32>(),
            )
        {
            for i in 0..struct_array.len() {
                if !keys.is_null(i) && !values.is_null(i) {
                    result.insert(keys.value(i).to_string(), values.value(i).to_string());
                }
            }
        }

        result
    }
}

#[cfg(test)]
mod uniformity_tests {
    use super::*;

    #[test]
    fn uniform_and_short_files_are_clean() {
        // The last batch is legitimately short.
        assert_eq!(first_nonuniform_batch(&[1000, 1000, 1000, 373]), None);
        assert_eq!(first_nonuniform_batch(&[1000, 1000, 1000, 1000]), None);
        // Too few batches for a stride to be contradicted.
        assert_eq!(first_nonuniform_batch(&[]), None);
        assert_eq!(first_nonuniform_batch(&[7]), None);
        assert_eq!(first_nonuniform_batch(&[1000, 42]), None);
    }

    #[test]
    fn oversized_batch_is_reported_with_its_position() {
        // The shape of the real production failure: 57x1000, one 1003, short
        // last (barcode_nbc15.pod5, escapepod-rs#195).
        let mut counts = vec![1000u64; 58];
        counts[1] = 1003;
        counts.push(410);
        let bad = first_nonuniform_batch(&counts).expect("must be flagged");
        assert_eq!(bad.index, 1);
        assert_eq!(bad.rows, 1003);
        assert_eq!(bad.expected, 1000);
    }

    #[test]
    fn an_undersized_middle_batch_counts_too() {
        // Short is just as index-shifting as long; only the FINAL batch is
        // allowed to be short.
        let bad = first_nonuniform_batch(&[100, 100, 99, 100, 50]).expect("must be flagged");
        assert_eq!((bad.index, bad.rows, bad.expected), (2, 99, 100));
    }

    #[test]
    fn the_first_offender_is_the_one_reported() {
        let bad = first_nonuniform_batch(&[10, 12, 10, 15, 3]).expect("must be flagged");
        assert_eq!(
            bad.index, 1,
            "report the earliest divergence, not the worst"
        );
    }
}

#[cfg(test)]
mod projection_tests {
    use super::Reader;
    use arrow::datatypes::{DataType, Field, Schema};

    /// The projection is a function of the schema's names, not of where a
    /// column happened to sit when the constants were written.
    #[test]
    fn projection_resolves_by_name() {
        let schema = Schema::new(vec![
            Field::new("read_id", DataType::Utf8, false),
            Field::new("inserted_later", DataType::Utf8, false),
            Field::new("signal", DataType::Utf8, false),
            Field::new("calibration_offset", DataType::Float32, false),
            Field::new("calibration_scale", DataType::Float32, false),
        ]);
        let got = Reader::column_indices(
            &schema,
            &[
                "read_id",
                "signal",
                "calibration_offset",
                "calibration_scale",
            ],
        )
        .unwrap();
        assert_eq!(got, vec![0, 2, 3, 4], "an inserted column shifts positions");
        assert!(Reader::column_indices(&schema, &["no_such_column"]).is_err());
    }
}
