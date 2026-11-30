//! Utility functions for the CLI.

use escapepod_signal::pod5::Reader;
use noodles_bam as bam;
#[cfg(feature = "experimental")]
use noodles_csi::BinningIndex;
#[cfg(feature = "experimental")]
use noodles_csi::binning_index::ReferenceSequence as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use tracing::{info, warn};

use crate::style;

/// Resolve an on-disk cache directory.
///
/// Precedence: `$<var>` → `$XDG_CACHE_HOME/escapepod/<subdir>` →
/// `$HOME/.cache/escapepod/<subdir>`. Per the XDG spec, an empty
/// `XDG_CACHE_HOME` is treated as unset (and so is an empty `$<var>`).
pub fn cache_dir(var: &str, subdir: &str) -> anyhow::Result<PathBuf> {
    // `*_CACHE` path variables (and the standard XDG_CACHE_HOME/HOME they
    // fall back to) are a different shape from a flag/knob and keep their
    // own parse (root CLAUDE.md's env-switch table).
    #[allow(clippy::disallowed_methods)]
    if let Some(d) = std::env::var_os(var).filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    #[allow(clippy::disallowed_methods)]
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d).join("escapepod").join(subdir));
    }
    #[allow(clippy::disallowed_methods)]
    if let Some(h) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        return Ok(PathBuf::from(h)
            .join(".cache")
            .join("escapepod")
            .join(subdir));
    }
    anyhow::bail!("cannot determine cache directory: set {var}, XDG_CACHE_HOME, or HOME");
}

/// Lowercase-hex sha256 of a byte slice.
#[cfg(feature = "model-fetch")]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Resolve input path to a list of POD5 files.
///
/// - If path is a file, return it as a single-element vector
/// - If path is a directory, find all *.pod5 files recursively
pub fn resolve_pod5_inputs(path: &Path) -> anyhow::Result<Vec<PathBuf>> {
    resolve_inputs(path, &["pod5"], "POD5")
}

/// [`resolve_pod5_inputs`] for any set of extensions; `what` names the format
/// in the "none found" error.
pub fn resolve_inputs(path: &Path, exts: &[&str], what: &str) -> anyhow::Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }

    if path.is_dir() {
        let mut files = Vec::new();
        for entry in WalkDir::new(path).into_iter().filter_map(|e| e.ok()) {
            let p = entry.path();
            if p.is_file() && p.extension().is_some_and(|e| exts.iter().any(|x| e == *x)) {
                files.push(p.to_path_buf());
            }
        }

        if files.is_empty() {
            anyhow::bail!("No {what} files found in directory: {}", path.display());
        }

        files.sort();
        return Ok(files);
    }

    // Unquoted shell glob that didn't expand leaks through as a literal path
    // (e.g. `*.pod5` when nullglob is off). Detect and explain.
    if path_looks_like_glob(path) {
        anyhow::bail!(
            "No files matched the pattern: {}. \
             If the pattern is quoted or your shell didn't expand it, \
             check the directory contents or pass a directory instead.",
            path.display()
        );
    }

    anyhow::bail!("Path does not exist: {}", path.display())
}

/// Warn that an input only escapepod can read correctly.
///
/// A POD5 whose signal batches break stride resolves fine here — this crate
/// walks cumulative per-batch row counts — and mis-resolves in the official
/// `pod5` library and dorado, which assume a constant stride. That asymmetry is
/// why such a file passes every escpod check and then silently loses reads in
/// the basecaller (escapepod-rs#195), so it has to be said out loud at the
/// point the file is used, not only when someone runs `inspect`.
///
/// Takes the finding rather than a path: the command already holds an open
/// reader whose signal footer has been walked, and re-opening every input to
/// ask the same question was a second serial cold walk (rnabioco/escapepod-rs#465).
/// Never fails the run: the data is readable here, it is the downstream tool
/// that will suffer.
pub fn warn_not_portable(f: &Path, bad: &escapepod_signal::pod5::NonUniformSignalBatch) {
    tracing::warn!(
        "{}: signal batch {} has {} rows, expected {} — this file reads \
         correctly here, but the official pod5 library and dorado assume \
         a constant batch stride and will mis-resolve every signal index \
         after it (silently, in dorado's case). {} before basecalling.",
        f.display(),
        bad.index,
        bad.rows,
        bad.expected,
        REWRITE_HINT,
    );
}

/// How to fix a non-uniform signal-batch stride. `escpod repack` only exists
/// in builds with the `experimental` feature, which release artifacts do not
/// have, so only name it where it is runnable.
pub const REWRITE_HINT: &str = if cfg!(feature = "experimental") {
    "Rewrite it with `escpod repack`"
} else {
    "Rewrite it with the official `pod5 repack` (or an escpod build with \
     `--features experimental`, which has `escpod repack`)"
};

/// Heuristic: does this path look like an unexpanded shell glob?
fn path_looks_like_glob(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.contains('*') || s.contains('?') || s.contains('['))
        .unwrap_or(false)
}

/// Validate that we can write to `output` before running a long operation.
///
/// Fails if the parent directory is missing, or if the file already exists
/// and `force` is false. Call this before the expensive work so users don't
/// have to wait for a merge/filter to finish just to hit a write error.
pub fn check_output_writable(output: &Path, force: bool) -> anyhow::Result<()> {
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        anyhow::bail!("Output directory does not exist: {}", parent.display());
    }
    if output.exists() && !force {
        anyhow::bail!(
            "Output file {} already exists. Use --force to overwrite.",
            output.display()
        );
    }
    Ok(())
}

/// Stable identity for a path that may not exist yet.
///
/// An output path usually has no file to canonicalize, so resolve its parent
/// and re-attach the filename. Returns `None` when even the parent is
/// unresolvable, in which case the caller should not claim a collision.
fn resolve_for_compare(path: &Path) -> Option<PathBuf> {
    if let Ok(resolved) = std::fs::canonicalize(path) {
        return Some(resolved);
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path.file_name()?;
    std::fs::canonicalize(parent).ok().map(|p| p.join(name))
}

/// Reject an output path that is also one of the inputs.
///
/// Writing over an input is survivable — output is staged and renamed, so the
/// inputs stay readable on their original inode for the whole run — but it
/// consumes a source file the user probably meant to keep, and it is almost
/// always a typo or an over-broad glob rather than an intent.
pub fn check_output_not_input(output: &Path, inputs: &[PathBuf]) -> anyhow::Result<()> {
    let Some(resolved_output) = resolve_for_compare(output) else {
        return Ok(());
    };
    for input in inputs {
        if resolve_for_compare(input).as_deref() == Some(resolved_output.as_path()) {
            anyhow::bail!(
                "Output {} is also an input. Choose a different output path \
                 (or drop it from the inputs) so the source file is not replaced.",
                output.display()
            );
        }
    }
    Ok(())
}

/// Resolve multiple input paths to a flat list of POD5 files.
///
/// Each input can be a file or directory. Directories are expanded recursively.
/// Returns an error if no POD5 files are found.
pub fn collect_pod5_inputs(inputs: &[PathBuf]) -> anyhow::Result<Vec<PathBuf>> {
    collect_inputs(inputs, &["pod5"], "POD5")
}

/// [`collect_pod5_inputs`] for any set of extensions (directories expand to
/// files with one of `exts`).
pub fn collect_inputs(
    inputs: &[PathBuf],
    exts: &[&str],
    what: &str,
) -> anyhow::Result<Vec<PathBuf>> {
    if inputs.is_empty() {
        anyhow::bail!("No input files specified");
    }

    let mut all_files = Vec::new();
    for input in inputs {
        all_files.extend(resolve_inputs(input, exts, what)?);
    }

    if all_files.is_empty() {
        anyhow::bail!("No {what} files found in specified inputs");
    }

    // Dedupe, preserving the order the caller gave. Inputs are allowed to
    // overlap (a directory plus a file inside it, or the same path twice), and
    // processing a read twice is a silent duplication rather than an error
    // anyone would notice downstream.
    //
    // Deliberately NOT sorted: `merge`, `repack` and `index` already take this
    // path, and argument order is the order their output is written in. Sorting
    // would quietly reorder existing callers' output to fix a problem they do
    // not have.
    let mut seen = std::collections::HashSet::new();
    all_files.retain(|p| seen.insert(p.clone()));

    Ok(all_files)
}

/// Open a text file for reading, gunzipping it when it starts with the gzip
/// magic (`1f 8b`) — whatever it is called.
///
/// Sniffed rather than keyed on a `.gz` extension: a table copied out of a
/// pipeline keeps whatever name it was given, and the bytes are the truth. The
/// decoder is `MultiGzDecoder`, **never** `GzDecoder`: a bgzipped or
/// concatenated file is several gzip members, and `GzDecoder` stops quietly
/// after the first — for a table of read calls that turns every call past the
/// first member into "no call" without an error (#409).
pub fn open_maybe_gzip(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
    use anyhow::Context as _;

    let file =
        std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let gzipped = reader
        .fill_buf()
        .with_context(|| format!("cannot read {}", path.display()))?
        .starts_with(&[0x1f, 0x8b]);
    Ok(if gzipped {
        Box::new(BufReader::new(flate2::read::MultiGzDecoder::new(reader)))
    } else {
        Box::new(reader)
    })
}

/// Format a byte count as a human-readable string (e.g., "1.2 GB").
pub fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    const TB: u64 = GB * 1024;

    if bytes >= TB {
        format!("{:.1} TB", bytes as f64 / TB as f64)
    } else if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

/// Format a number with thousands separators.
pub fn format_number(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();

    // Use rchunks to group digits from the right
    bytes
        .rchunks(3)
        .rev()
        .map(|chunk| std::str::from_utf8(chunk).unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

/// Format duration in hours from sample count and sample rate.
pub fn format_duration_hours(samples: u64, sample_rate: u16) -> String {
    if sample_rate == 0 {
        return "N/A".to_string();
    }
    let seconds = samples as f64 / sample_rate as f64;
    let hours = seconds / 3600.0;
    format!("{:.1} hrs", hours)
}

/// Result of opening a POD5 file, with handling for directory mode.
pub enum OpenResult<T> {
    /// Successfully opened.
    Ok(T),
    /// Failed but should continue (directory mode).
    Skip,
    /// Failed and should abort.
    Err(anyhow::Error),
}

/// Open a POD5 file with appropriate error handling for directory mode.
///
/// In directory mode, file open errors result in a warning and `Skip`.
/// In single-file mode, errors are propagated.
pub fn open_reader_with_warning(file_path: &PathBuf, is_directory: bool) -> OpenResult<Reader> {
    match Reader::open(file_path) {
        Ok(r) => OpenResult::Ok(r),
        Err(e) => {
            if is_directory {
                warn!(
                    "skipping {} ({})",
                    file_path.file_name().unwrap_or_default().to_string_lossy(),
                    e
                );
                OpenResult::Skip
            } else {
                OpenResult::Err(e.into())
            }
        }
    }
}

/// Load the BAI index for `bam_path`, building it in memory if none exists.
///
/// An existing `<name>.bam.bai` or `<name>.bai` is read and used as-is. When
/// neither exists the index is built from the BAM and then written beside it
/// as a cache for the next run; if that write fails (a read-only directory is
/// the usual cause) the in-memory index is still returned, so a read-only BAM
/// location never makes a command fail.
pub fn load_bai_index(bam_path: &Path) -> anyhow::Result<bam::bai::Index> {
    // noodles' default location is path.bam.bai; path.bai is the other
    // common convention.
    let bai_path = bam_path.with_extension("bam.bai");
    let alt_bai_path = bam_path.with_extension("bai");

    for existing in [&bai_path, &alt_bai_path] {
        if existing.exists() {
            return Ok(bam::bai::fs::read(existing)?);
        }
    }

    info!(
        "BAI index not found, building it from {}...",
        style::path(bam_path.display())
    );
    let bai = match bam::fs::index(bam_path)? {
        bam::Index::Bai(bai) => bai,
        bam::Index::Csi(_) => anyhow::bail!("indexer produced a CSI index, expected BAI"),
    };

    match bam::bai::fs::write(&bai_path, &bai) {
        Ok(()) => info!("created BAI index: {}", style::path(bai_path.display())),
        Err(e) => warn!(
            "could not write {} ({e}); using the index in memory only",
            style::path(bai_path.display())
        ),
    }
    Ok(bai)
}

/// Count total records in a BAM file using its BAI index.
///
/// Builds the index in memory if it does not already exist.
/// Returns the total number of records (mapped + unmapped).
#[cfg(feature = "experimental")]
pub fn count_bam_records(bam_path: &Path) -> anyhow::Result<u64> {
    let index = load_bai_index(bam_path)?;

    let mut total: u64 = 0;
    for ref_seq in index.reference_sequences() {
        if let Some(metadata) = ref_seq.metadata() {
            total += metadata.mapped_record_count();
            total += metadata.unmapped_record_count();
        }
    }
    if let Some(count) = index.unplaced_unmapped_record_count() {
        total += count;
    }

    Ok(total)
}

/// Get a reads iterator with appropriate error handling for directory mode.
pub fn get_reads_iter_with_warning<'a>(
    reader: &'a Reader,
    file_path: &Path,
    is_directory: bool,
) -> OpenResult<
    impl Iterator<Item = escapepod_signal::pod5::Result<escapepod_signal::pod5::ReadData>> + 'a,
> {
    match reader.reads() {
        Ok(iter) => OpenResult::Ok(iter),
        Err(e) => {
            if is_directory {
                warn!(
                    "cannot read {} ({})",
                    file_path.file_name().unwrap_or_default().to_string_lossy(),
                    e
                );
                OpenResult::Skip
            } else {
                OpenResult::Err(e.into())
            }
        }
    }
}
