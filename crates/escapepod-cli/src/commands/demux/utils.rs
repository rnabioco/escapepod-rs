//! Shared utilities for demux subcommands.

use escapepod_demux::{BarcodeFingerprint, ReadBoundaries};
use escapepod_signal::dtw::NormMethod;
use escapepod_signal::pod5::{CompressedSignalChunk, ReadData, Reader, ReadsBatchView};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Parse a normalization method string into a NormMethod enum.
///
/// Valid values: "zscore", "minmax", "median", "none"
pub fn parse_norm_method(s: &str) -> anyhow::Result<NormMethod> {
    match s.to_lowercase().as_str() {
        "zscore" => Ok(NormMethod::ZScore),
        "minmax" => Ok(NormMethod::MinMax),
        "median" => Ok(NormMethod::Median),
        "mean" => Ok(NormMethod::Mean),
        "none" => Ok(NormMethod::None),
        _ => anyhow::bail!(
            "Invalid normalization method: {}. Use zscore, minmax, median, mean, or none",
            s
        ),
    }
}

/// Parse a boundaries CSV file into a map of read_id -> ReadBoundaries.
///
/// Auto-detects the format by examining the header line:
/// - escapepod format: `read_id,num_samples,adapter_start,adapter_end`
/// - WarpDemuX format: `read_id,signal_len,...,adapter_start,adapter_end,...` (55+ columns)
///
/// Supports both plain CSV and gzip-compressed (.gz) files.
pub fn parse_boundaries_csv(path: &Path) -> anyhow::Result<HashMap<Uuid, ReadBoundaries>> {
    let reader: Box<dyn BufRead> = open_csv_reader(path)?;
    let mut lines = reader.lines();

    // Read header to detect format
    let header = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("Empty boundaries file"))??;

    // Skip WarpDemuX comment header (starts with #)
    let header = header
        .strip_prefix('#')
        .map(|s| s.to_string())
        .unwrap_or(header);

    let columns: Vec<&str> = header.split(',').collect();

    // Detect format by finding column indices
    let (read_id_col, num_samples_col, adapter_start_col, adapter_end_col) =
        detect_boundary_columns(&columns)?;

    let mut boundaries_map = HashMap::new();

    for line in lines {
        let line = line?;
        // Skip comment lines
        if line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split(',').collect();
        let max_col = [
            read_id_col,
            num_samples_col,
            adapter_start_col,
            adapter_end_col,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);

        if parts.len() > max_col
            && let Ok(read_id) = Uuid::parse_str(parts[read_id_col])
        {
            let num_samples = parts[num_samples_col].parse::<u64>().unwrap_or(0);
            let adapter_start = parts[adapter_start_col]
                .parse::<f64>()
                .map(|v| v as usize)
                .unwrap_or(0);
            let adapter_end = parts[adapter_end_col]
                .parse::<f64>()
                .map(|v| v as usize)
                .unwrap_or(0);

            let boundaries = ReadBoundaries {
                read_id,
                num_samples,
                adapter_start,
                adapter_end,
            };

            if boundaries.has_valid_adapter() {
                boundaries_map.insert(read_id, boundaries);
            }
        }
    }

    Ok(boundaries_map)
}

/// Open a CSV file, auto-detecting gzip compression from the file's magic
/// bytes (see [`crate::util::open_maybe_gzip`]).
fn open_csv_reader(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
    crate::util::open_maybe_gzip(path)
}

/// Detect column indices for boundary fields by examining the CSV header.
///
/// Returns (read_id_col, num_samples_col, adapter_start_col, adapter_end_col).
fn detect_boundary_columns(columns: &[&str]) -> anyhow::Result<(usize, usize, usize, usize)> {
    // Try to find columns by name
    let find_col = |names: &[&str]| -> Option<usize> {
        for name in names {
            if let Some(idx) = columns.iter().position(|c| c.trim() == *name) {
                return Some(idx);
            }
        }
        None
    };

    let read_id_col = find_col(&["read_id"])
        .ok_or_else(|| anyhow::anyhow!("No 'read_id' column found in boundaries CSV"))?;

    let num_samples_col = find_col(&["num_samples", "signal_len"]).unwrap_or(1);

    let adapter_start_col = find_col(&["adapter_start"])
        .ok_or_else(|| anyhow::anyhow!("No 'adapter_start' column found in boundaries CSV"))?;

    let adapter_end_col = find_col(&["adapter_end"])
        .ok_or_else(|| anyhow::anyhow!("No 'adapter_end' column found in boundaries CSV"))?;

    Ok((
        read_id_col,
        num_samples_col,
        adapter_start_col,
        adapter_end_col,
    ))
}

/// Parse a reference fingerprints CSV into barcode fingerprints.
pub fn parse_reference_csv(path: &PathBuf) -> anyhow::Result<Vec<BarcodeFingerprint>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut fingerprints = Vec::new();
    let mut header_seen = false;

    for line in reader.lines() {
        let line = line?;
        if !header_seen {
            header_seen = true;
            continue;
        }

        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 2 {
            let barcode_name = parts[0].to_string();
            let values: Vec<f32> = parts[1..]
                .iter()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if !values.is_empty() {
                fingerprints.push(BarcodeFingerprint::new(barcode_name, values));
            }
        }
    }

    Ok(fingerprints)
}

/// Leading samples decoded for the LLR detector, per read.
///
/// LLR normalizes over what it is given and searches all of it, so its cost is
/// proportional to read length — and a MinKNOW run's read-length tail is not
/// where its adapters are. On one RNA004 file, 2.7% of reads (those over 100k
/// samples, up to 11.3M) held 62% of all samples and half the pipeline's CPU
/// time; every one of them is a stalled pore, not a molecule with a barcode
/// 200,000 samples in. Bounding the decode caps that cost at 50 seconds of
/// signal per read, twenty times the longest tRNA read, while leaving 98% of
/// reads on this file decoded whole and therefore bit-identical.
///
/// Deliberately generous: ADAPTed's own LLR sees only `max_obs_trace`
/// (16,000) samples, so a bound there would be the parity-improving choice,
/// but it would also renormalize most real reads and needs a validation run
/// against WarpDemuX calls before it is the default.
pub(super) const LLR_DECODE_BOUND: usize = 200_000;

/// `view.read(row)` for a batch walk, warning about a row that does not
/// decode instead of dropping it silently.
///
/// Every demux stage used `filter_map(|row| view.read(row).ok())`, so a read
/// with a malformed record vanished from the output: not routed, not counted,
/// exit 0. Such rows are rare enough that one warning each is the right
/// volume, and a run whose input is corrupt should say so somewhere.
pub(super) fn read_row_or_warn(view: &ReadsBatchView, row: usize) -> Option<ReadData> {
    match view.read(row) {
        Ok(r) => Some(r),
        Err(e) => {
            tracing::warn!("skipping reads-table row {row}: {e}");
            None
        }
    }
}

/// Sum of reads across a list of POD5 files (metadata-only scan, no signal I/O).
///
/// `Reader::read_count` only touches the reads Arrow table, so this is cheap
/// enough to run up-front to size a progress bar.
pub fn total_read_count(input_files: &[PathBuf]) -> usize {
    use rayon::prelude::*;
    input_files
        .par_iter()
        .map(|p| Reader::open(p).and_then(|r| r.read_count()).unwrap_or(0))
        .sum()
}

/// Decode (decompress) a read's in-memory compressed signal chunks into a
/// single sample buffer, concatenated in chunk order.
pub(super) fn decode_chunks(chunks: &[CompressedSignalChunk]) -> Option<Vec<i16>> {
    // The overwhelmingly common case is one chunk per read; hand back its
    // buffer directly instead of allocating a second one and memcpy'ing.
    if let [only] = chunks {
        return escapepod_signal::pod5::compression::decompress_signal(
            &only.data,
            only.samples as usize,
        )
        .ok();
    }
    let total: usize = chunks.iter().map(|c| c.samples as usize).sum();
    let mut signal = Vec::with_capacity(total);
    for c in chunks {
        let decoded =
            escapepod_signal::pod5::compression::decompress_signal(&c.data, c.samples as usize)
                .ok()?;
        signal.extend_from_slice(&decoded);
    }
    Some(signal)
}

/// Like [`decode_chunks`] but, when `decode_to` is `Some(max)`, decompresses
/// only the first `max` samples — decoding just the needed prefix of the chunk
/// that crosses the boundary (the rest of the ZSTD stream is skipped). For long
/// reads (mRNA) where the adapter detector only looks at the first
/// `max_obs_trace` samples, this avoids decompressing the whole transcript.
/// `None` decodes the full signal (e.g. LLR, which normalizes over the read).
pub(super) fn decode_chunks_to(
    chunks: &[CompressedSignalChunk],
    decode_to: Option<usize>,
) -> Option<Vec<i16>> {
    let Some(max) = decode_to else {
        return decode_chunks(chunks);
    };
    let mut signal = Vec::with_capacity(max);
    let mut remaining = max;
    for c in chunks {
        if remaining == 0 {
            break;
        }
        let cs = c.samples as usize;
        let take = cs.min(remaining);
        let decoded = if take == cs {
            escapepod_signal::pod5::compression::decompress_signal(&c.data, cs).ok()?
        } else {
            escapepod_signal::pod5::compression::decompress_signal_prefix(&c.data, cs, take).ok()?
        };
        signal.extend_from_slice(&decoded);
        remaining -= take;
    }
    Some(signal)
}

/// Stream every read of every input file through `process`, one Arrow
/// record-batch at a time.
///
/// Each batch does a single sequential, ascending-order sweep of the signal
/// table (`get_compressed_signal_bulk`) and only then fans decode + the user
/// closure across rayon workers. This is the #72 access pattern, and it is the
/// point of this function: the previous implementation issued a separate
/// `get_signal` per read from N workers at once, which on a network filesystem
/// degenerates into N concurrent demand-paging streams — measured at 0.3 MB/s
/// cold versus 288 MB/s for one sequential sweep. It also re-parsed the Arrow
/// batch metadata once per *read* instead of once per batch.
///
/// Peak signal RAM is one batch (~1000 reads), not the whole file.
///
/// `decode_bound`: when `Some(max)`, only the first `max` signal samples per
/// read are decompressed (the ZSTD tail of the boundary chunk is skipped). Use
/// this for consumers that look at a fixed leading window — e.g. CNN adapter
/// detection only needs `max_obs_trace` samples regardless of read length, which
/// matters for long mRNA transcripts. `None` decodes the full read.
///
/// Results come back in file order, then read order within each file.
pub fn process_reads_par<F, T>(
    input_files: &[PathBuf],
    progress: Option<&indicatif::ProgressBar>,
    decode_bound: Option<usize>,
    process: F,
) -> anyhow::Result<Vec<T>>
where
    F: Fn(Uuid, u64, &[i16]) -> T + Send + Sync,
    T: Send,
{
    use rayon::prelude::*;

    let mut out: Vec<T> = Vec::new();

    for path in input_files {
        let reader = Reader::open(path)?;
        for batch in reader.read_batches()? {
            let batch = batch?;
            let view = ReadsBatchView::new(&batch, false)?;
            let reads: Vec<ReadData> = (0..view.num_rows())
                .filter_map(|row| read_row_or_warn(&view, row))
                .filter(|r| !r.signal_rows.is_empty())
                .collect();
            if reads.is_empty() {
                continue;
            }

            let keyed: Vec<(usize, Vec<u64>)> = reads
                .iter()
                .enumerate()
                .map(|(i, r)| (i, r.signal_rows.clone()))
                .collect();
            let bulk = reader.get_compressed_signal_bulk(&keyed)?;
            // Single forward pass: the bytes are copied out, so drop the
            // mapped pages behind us rather than end with the file resident.
            for (_, rows) in &keyed {
                let _ = reader.release_signal_rows(rows);
            }

            // Decode + process in parallel, tagging each result with its
            // read index so the output keeps input order regardless of the
            // order `get_compressed_signal_bulk` returns rows in.
            let mut tagged: Vec<(usize, T)> = bulk
                .par_iter()
                .filter_map(|(i, chunks)| {
                    let signal = decode_chunks_to(chunks, decode_bound)?;
                    let r = &reads[*i];
                    Some((*i, process(r.read_id, r.num_samples, &signal)))
                })
                .collect();
            tagged.sort_by_key(|(i, _)| *i);
            out.extend(tagged.into_iter().map(|(_, t)| t));

            if let Some(pb) = progress {
                // One batched update per Arrow batch rather than a contended
                // atomic add per read. Count reads *attempted*, so the bar
                // reflects work done even when signals fail to decompress.
                pb.inc(reads.len() as u64);
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_parse_norm_method_valid() {
        assert!(matches!(
            parse_norm_method("zscore").unwrap(),
            NormMethod::ZScore
        ));
        assert!(matches!(
            parse_norm_method("ZSCORE").unwrap(),
            NormMethod::ZScore
        ));
        assert!(matches!(
            parse_norm_method("minmax").unwrap(),
            NormMethod::MinMax
        ));
        assert!(matches!(
            parse_norm_method("median").unwrap(),
            NormMethod::Median
        ));
        assert!(matches!(
            parse_norm_method("mean").unwrap(),
            NormMethod::Mean
        ));
        assert!(matches!(
            parse_norm_method("none").unwrap(),
            NormMethod::None
        ));
    }

    #[test]
    fn test_parse_norm_method_invalid() {
        assert!(parse_norm_method("invalid").is_err());
        assert!(parse_norm_method("").is_err());
    }

    #[test]
    fn test_parse_boundaries_csv_valid() {
        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "read_id,num_samples,adapter_start,adapter_end").unwrap();
        writeln!(
            temp_file,
            "a1b2c3d4-e5f6-7890-abcd-ef1234567890,1000,100,500"
        )
        .unwrap();
        writeln!(
            temp_file,
            "b2c3d4e5-f6a7-8901-bcde-f12345678901,2000,200,600"
        )
        .unwrap();
        temp_file.flush().unwrap();

        let result = parse_boundaries_csv(temp_file.path()).unwrap();

        assert_eq!(result.len(), 2);

        let uuid1 = Uuid::parse_str("a1b2c3d4-e5f6-7890-abcd-ef1234567890").unwrap();
        assert!(result.contains_key(&uuid1));
        let b1 = result.get(&uuid1).unwrap();
        assert_eq!(b1.num_samples, 1000);
        assert_eq!(b1.adapter_start, 100);
        assert_eq!(b1.adapter_end, 500);
    }

    #[test]
    fn test_parse_boundaries_csv_skips_invalid_adapter() {
        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "read_id,num_samples,adapter_start,adapter_end").unwrap();
        // Invalid: adapter_end <= adapter_start
        writeln!(
            temp_file,
            "a1b2c3d4-e5f6-7890-abcd-ef1234567890,1000,500,100"
        )
        .unwrap();
        temp_file.flush().unwrap();

        let result = parse_boundaries_csv(temp_file.path()).unwrap();
        assert_eq!(result.len(), 0);
    }

    /// A `.gz` boundaries CSV is not necessarily a single gzip member — a
    /// bgzipped or concatenated file is several. `GzDecoder` stops after the
    /// first, silently truncating the file; `MultiGzDecoder` reads every
    /// member (rnabioco/escapepod-rs#409).
    #[test]
    fn test_parse_boundaries_csv_reads_every_gzip_member() {
        use flate2::Compression;
        use flate2::write::GzEncoder;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boundaries.csv.gz");

        let mut bytes = Vec::new();
        let mut enc = GzEncoder::new(&mut bytes, Compression::default());
        enc.write_all(b"read_id,num_samples,adapter_start,adapter_end\n")
            .unwrap();
        enc.write_all(b"a1b2c3d4-e5f6-7890-abcd-ef1234567890,1000,100,500\n")
            .unwrap();
        enc.finish().unwrap();
        let mut enc = GzEncoder::new(&mut bytes, Compression::default());
        enc.write_all(b"b2c3d4e5-f6a7-8901-bcde-f12345678901,2000,200,600\n")
            .unwrap();
        enc.finish().unwrap();
        std::fs::write(&path, &bytes).unwrap();

        let result =
            parse_boundaries_csv(&path).expect("both gzip members should be read as one file");
        assert_eq!(result.len(), 2, "second gzip member was not read");

        let uuid2 = Uuid::parse_str("b2c3d4e5-f6a7-8901-bcde-f12345678901").unwrap();
        let b2 = result
            .get(&uuid2)
            .expect("read from the second gzip member");
        assert_eq!(b2.num_samples, 2000);
        assert_eq!(b2.adapter_start, 200);
        assert_eq!(b2.adapter_end, 600);
    }

    #[test]
    fn test_parse_reference_csv_valid() {
        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "barcode,fp_0,fp_1,fp_2").unwrap();
        writeln!(temp_file, "BC01,0.1,0.2,0.3").unwrap();
        writeln!(temp_file, "BC02,0.4,0.5,0.6").unwrap();
        temp_file.flush().unwrap();

        let result = parse_reference_csv(&temp_file.path().to_path_buf()).unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].barcode, "BC01");
        assert_eq!(result[0].values, vec![0.1, 0.2, 0.3]);
        assert_eq!(result[1].barcode, "BC02");
        assert_eq!(result[1].values, vec![0.4, 0.5, 0.6]);
    }
}
