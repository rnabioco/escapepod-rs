//! Streaming conversion between POD5 and SLOW5/BLOW5.
//!
//! Each conversion is a three-stage pipeline in `std::thread::scope` with
//! bounded `sync_channel(2)` hand-offs: one thread reads the source
//! sequentially (the I/O stays a single stream; parallel demand paging is
//! slow on network filesystems), the calling thread fans the CPU work out over
//! rayon, and one thread owns the writer. Output order equals input order. The
//! first error in any stage aborts the run; the writers stage through an
//! atomic file, so no partial output is left.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use escapepod_pod5::compression::{compress_signal, decompress_signal};
use escapepod_pod5::utils::deduplicate_run_infos;
use escapepod_pod5::{
    CompressedSignalChunk, Durability, PoreType, PredefinedDictionaries, ReadData, Reader,
    ReadsBatchView, RecordBatch, RunInfoData, Uuid, Writer, WriterOptions,
};
use rayon::prelude::*;

use crate::ascii::{AsciiReader, AsciiWriter, RawLine, format_record_line, parse_record_line};
use crate::blow5::{
    Blow5Reader, Blow5Writer, DecodeScratch, EncodeScratch, RawRecord, WriterOpts, decode_record,
    encode_record,
};
use crate::codec::{RecordCompression, SignalCompression};
use crate::error::{Error, Result};
use crate::header::Slow5Header;
use crate::mapping::{
    AuxMap, END_REASON_LABELS, RunSpec, Warnings, finalize_run_info, header_for_pod5,
    read_from_record, record_from_pod5, runs_from_header,
};
use crate::record::Slow5Record;

/// POD5 side window: reads and samples.
const POD5_WINDOW_READS: usize = 4096;
const POD5_WINDOW_SAMPLES: u64 = 32 << 20;
/// Fewest reads per parallel signal fetch within a window.
const POD5_FETCH_MIN_READS: usize = 64;
/// SLOW5 side window: records and raw bytes.
const SLOW5_WINDOW_RECORDS: usize = 4096;
const SLOW5_WINDOW_BYTES: usize = 64 << 20;

/// Options for a conversion. The codec fields only matter for BLOW5 output.
#[derive(Debug, Clone, Copy)]
pub struct ConvertOptions {
    pub record: RecordCompression,
    pub signal: SignalCompression,
    /// Also write `<output>.idx` (BLOW5 output).
    pub index: bool,
    pub durability: Durability,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            record: RecordCompression::Zstd,
            signal: SignalCompression::SvbZd,
            index: false,
            durability: Durability::default(),
        }
    }
}

/// What a conversion did.
#[derive(Debug, Clone, Default)]
pub struct ConvertReport {
    pub reads_written: u64,
    pub duplicates_skipped: u64,
    /// Distinct warnings with their counts.
    pub warnings: Vec<(String, u64)>,
}

/// `.slow5` is ASCII SLOW5; anything else is read as BLOW5.
fn is_ascii(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "slow5")
}

/// One undecoded record of either format.
enum Raw {
    Blow5(RawRecord),
    Ascii(RawLine),
}

impl Raw {
    fn offset(&self) -> u64 {
        match self {
            Raw::Blow5(r) => r.offset,
            Raw::Ascii(l) => l.offset,
        }
    }

    /// Bytes this record occupies in the file (its progress contribution).
    fn size(&self) -> u64 {
        match self {
            Raw::Blow5(r) => r.bytes.len() as u64 + 8,
            Raw::Ascii(l) => l.bytes.len() as u64 + 1,
        }
    }
}

/// A sequential SLOW5 source of either format.
enum Source {
    Blow5(Blow5Reader),
    Ascii(AsciiReader),
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        Ok(if is_ascii(path) {
            Source::Ascii(AsciiReader::open(path)?)
        } else {
            Source::Blow5(Blow5Reader::open(path)?)
        })
    }

    fn path(&self) -> &Path {
        match self {
            Source::Blow5(r) => r.path(),
            Source::Ascii(r) => r.path(),
        }
    }

    fn header(&self) -> &Slow5Header {
        match self {
            Source::Blow5(r) => r.header(),
            Source::Ascii(r) => r.header(),
        }
    }

    /// Record and signal compression (meaningless, and `None`, for ASCII).
    fn codecs(&self) -> (RecordCompression, SignalCompression) {
        match self {
            Source::Blow5(r) => r.compression(),
            Source::Ascii(_) => (RecordCompression::None, SignalCompression::None),
        }
    }

    /// The next window of records; empty at the end of the file.
    fn next_window(&mut self) -> Result<Vec<Raw>> {
        match self {
            Source::Blow5(r) => Ok(r
                .next_raw_batch(SLOW5_WINDOW_RECORDS, SLOW5_WINDOW_BYTES)?
                .into_iter()
                .map(Raw::Blow5)
                .collect()),
            Source::Ascii(r) => {
                let mut out: Vec<Raw> = Vec::new();
                let mut bytes = 0usize;
                while out.len() < SLOW5_WINDOW_RECORDS && bytes < SLOW5_WINDOW_BYTES {
                    let lines = r.next_lines(64)?;
                    if lines.is_empty() {
                        break;
                    }
                    for l in lines {
                        bytes += l.bytes.len() + 1;
                        out.push(Raw::Ascii(l));
                    }
                }
                Ok(out)
            }
        }
    }
}

fn decode_raw(
    raw: &Raw,
    h: &Slow5Header,
    codecs: (RecordCompression, SignalCompression),
    scratch: &mut DecodeScratch,
) -> Result<Slow5Record> {
    match raw {
        Raw::Blow5(r) => decode_record(r, h, codecs.0, codecs.1, scratch),
        Raw::Ascii(l) => parse_record_line(l, h),
    }
}

/// How records are serialised for the output format.
#[derive(Clone, Copy)]
struct Encoder {
    ascii: bool,
    record: RecordCompression,
    signal: SignalCompression,
}

impl Encoder {
    fn new(out: &Path, o: &ConvertOptions) -> Self {
        Self {
            ascii: is_ascii(out),
            record: o.record,
            signal: o.signal,
        }
    }

    /// One encoded record (BLOW5: with its size prefix; ASCII: one line).
    fn encode(
        &self,
        rec: &Slow5Record,
        h: &Slow5Header,
        scratch: &mut EncodeScratch,
    ) -> Result<Vec<u8>> {
        if self.ascii {
            let mut buf = Vec::new();
            format_record_line(rec, h, &mut buf)?;
            Ok(buf)
        } else {
            encode_record(rec, h, self.record, self.signal, scratch)
        }
    }
}

/// A SLOW5 output of either format.
enum Sink {
    Blow5(Blow5Writer),
    Ascii(AsciiWriter),
}

impl Sink {
    fn create(out: &Path, header: &Slow5Header, o: &ConvertOptions) -> Result<Self> {
        let opts = WriterOpts {
            index: o.index,
            durability: o.durability,
        };
        Ok(if is_ascii(out) {
            Sink::Ascii(AsciiWriter::create(out, header, opts)?)
        } else {
            Sink::Blow5(Blow5Writer::create(out, header, o.record, o.signal, opts)?)
        })
    }

    fn write(&mut self, read_id: &str, bytes: &[u8]) -> Result<()> {
        match self {
            Sink::Blow5(w) => w.write_encoded(read_id, bytes),
            Sink::Ascii(w) => w.write_line(read_id, bytes),
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Sink::Blow5(w) => w.finish(),
            Sink::Ascii(w) => w.finish(),
        }
    }
}

/// Run `produce -> process -> sink` as three pipelined stages and return the
/// sink's final state. `process` runs on the calling thread (so it may use
/// rayon freely); the first error from any stage wins, in the order process,
/// sink, produce.
fn pipeline<S, W, E>(
    state: S,
    produce: impl FnOnce(&mut dyn FnMut(W) -> bool) -> Result<()> + Send,
    process: impl Fn(W) -> Result<E>,
    sink: impl Fn(&mut S, E) -> Result<()> + Send,
) -> Result<S>
where
    S: Send,
    W: Send,
    E: Send,
{
    let start = Instant::now();
    std::thread::scope(|scope| {
        let (tx1, rx1) = sync_channel::<W>(2);
        let (tx2, rx2) = sync_channel::<E>(2);
        let prod = scope.spawn(move || {
            // Time spent blocked handing a window on: the rest is producing.
            let t0 = Instant::now();
            let mut blocked = Duration::ZERO;
            let mut emit = |w: W| {
                let t = Instant::now();
                let ok = tx1.send(w).is_ok();
                blocked += t.elapsed();
                ok
            };
            let res = produce(&mut emit);
            (res, t0.elapsed().saturating_sub(blocked), blocked)
        });
        let snk = scope.spawn(move || {
            let mut st = state;
            let (mut waited, mut busy) = (Duration::ZERO, Duration::ZERO);
            loop {
                let t = Instant::now();
                let Ok(e) = rx2.recv() else { break };
                let t2 = Instant::now();
                waited += t2 - t;
                sink(&mut st, e)?;
                busy += t2.elapsed();
            }
            Ok::<_, Error>((st, waited, busy))
        });

        let mut main_res: Result<()> = Ok(());
        let (mut starved, mut busy, mut blocked) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        loop {
            let t = Instant::now();
            let Ok(w) = rx1.recv() else { break };
            let t2 = Instant::now();
            starved += t2 - t;
            let res = process(w);
            let t3 = Instant::now();
            busy += t3 - t2;
            match res {
                Ok(e) => {
                    let sent = tx2.send(e).is_ok();
                    blocked += t3.elapsed();
                    if !sent {
                        break;
                    }
                }
                Err(e) => {
                    main_res = Err(e);
                    break;
                }
            }
        }
        drop(rx1);
        drop(tx2);
        let snk_res = snk.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
        let (prod_res, prod_busy, prod_blocked) =
            prod.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
        main_res?;
        let (st, sink_waited, sink_busy) = snk_res?;
        prod_res?;
        // Which stage set the pace: the one that was busy while the others
        // waited on it.
        let wall = start.elapsed();
        tracing::debug!(
            "convert pipeline {:.2}s: read {:.2}s (blocked on a full queue {:.2}s); \
             encode {:.2}s (starved {:.2}s, blocked {:.2}s); write {:.2}s (starved {:.2}s)",
            wall.as_secs_f64(),
            prod_busy.as_secs_f64(),
            prod_blocked.as_secs_f64(),
            busy.as_secs_f64(),
            starved.as_secs_f64(),
            blocked.as_secs_f64(),
            sink_busy.as_secs_f64(),
            sink_waited.as_secs_f64(),
        );
        Ok(st)
    })
}

// ---------------------------------------------------------------------------
// POD5 -> SLOW5
// ---------------------------------------------------------------------------

struct Pod5Input {
    path: PathBuf,
    reader: Reader,
    /// Per `run_info_index`, the read group of each pore type.
    rg_by_run: Vec<HashMap<PoreType, u32>>,
}

struct Pod5Item {
    file: usize,
    read: ReadData,
    rg: u32,
    chunks: Vec<CompressedSignalChunk>,
}

type Batches<'a> = Box<dyn Iterator<Item = escapepod_pod5::Result<RecordBatch>> + 'a>;

/// The reads-table batches of a POD5. A file written with no reads has no
/// reads table at all, which is zero batches rather than an error.
fn reads_batches(reader: &Reader) -> Result<Batches<'_>> {
    match reader.read_batches() {
        Ok(it) => Ok(Box::new(it)),
        Err(escapepod_pod5::Error::MissingField(f)) if f == "reads table" => {
            Ok(Box::new(std::iter::empty()))
        }
        Err(e) => Err(e.into()),
    }
}

/// `(acquisition_id, pore type)` pairs a file uses, in first-appearance order
/// (or, for a file with at most one run and one pore type, their product).
fn pod5_pairs(path: &Path, reader: &Reader) -> Result<Vec<(u32, PoreType)>> {
    let runs = reader.run_infos().len();
    let mut pores = match reads_batches(reader)?.next() {
        None => Vec::new(),
        Some(b) => ReadsBatchView::new(&b?, false)?.pore_type_dict(),
    };
    if pores.is_empty() {
        // No reads to say; the group still has to carry the run.
        pores.push("not_set".to_string());
    }
    if runs <= 1 && pores.len() <= 1 {
        return Ok((0..runs as u32)
            .flat_map(|r| pores.iter().map(move |p| (r, PoreType::from(p.as_str()))))
            .collect());
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for batch in reads_batches(reader)? {
        let batch = batch?;
        let view = ReadsBatchView::new(&batch, false)?;
        for row in 0..view.num_rows() {
            let r = view.read(row)?;
            if r.run_info_index as usize >= runs {
                return Err(Error::Invalid(format!(
                    "{}: read {} refers to run info {} but the file has {runs}",
                    path.display(),
                    r.read_id,
                    r.run_info_index
                )));
            }
            if seen.insert((r.run_info_index, r.pore_type.clone())) {
                out.push((r.run_info_index, r.pore_type));
            }
        }
    }
    Ok(out)
}

/// Convert POD5 files to one SLOW5/BLOW5 file (by extension), reads in input order.
pub fn pod5_to_slow5(
    inputs: &[PathBuf],
    out: &Path,
    o: &ConvertOptions,
    progress: &(dyn Fn(u64) + Sync),
) -> Result<ConvertReport> {
    let w = Warnings::new();

    // Pre-pass: runs and pore types, which define the read groups.
    let mut groups: Vec<(RunInfoData, PoreType)> = Vec::new();
    let mut group_of: HashMap<(String, PoreType), u32> = HashMap::new();
    let mut files: Vec<Pod5Input> = Vec::new();
    for path in inputs {
        let reader = Reader::open(path)?;
        let pairs = pod5_pairs(path, &reader)?;
        let runs = reader.run_infos();
        let mut rg_by_run: Vec<HashMap<PoreType, u32>> = vec![HashMap::new(); runs.len()];
        for (run_idx, pore) in pairs {
            let run = &runs[run_idx as usize];
            let key = (run.acquisition_id.clone(), pore.clone());
            let rg = *group_of.entry(key).or_insert_with(|| {
                groups.push((run.clone(), pore.clone()));
                (groups.len() - 1) as u32
            });
            rg_by_run[run_idx as usize].insert(pore, rg);
        }
        files.push(Pod5Input {
            path: path.clone(),
            reader,
            rg_by_run,
        });
    }
    let header = header_for_pod5(&groups, &w)?;
    let writer = Sink::create(out, &header, o)?;

    let paths: Vec<PathBuf> = files.iter().map(|f| f.path.clone()).collect();
    let enc = Encoder::new(out, o);

    struct St {
        writer: Sink,
        seen: HashSet<Uuid>,
        written: u64,
        dups: u64,
    }
    let sink_state = St {
        writer,
        seen: HashSet::new(),
        written: 0,
        dups: 0,
    };

    let produce = move |emit: &mut dyn FnMut(Vec<Pod5Item>) -> bool| -> Result<()> {
        for (fi, inp) in files.iter().enumerate() {
            let mut pending: Vec<(ReadData, u32)> = Vec::new();
            let mut samples = 0u64;
            let flush = |pending: &mut Vec<(ReadData, u32)>,
                         emit: &mut dyn FnMut(Vec<Pod5Item>) -> bool|
             -> Result<bool> {
                if pending.is_empty() {
                    return Ok(true);
                }
                let mut batch = std::mem::take(pending);
                let req: Vec<(usize, Vec<u64>)> = batch
                    .iter_mut()
                    .enumerate()
                    .map(|(i, (r, _))| (i, std::mem::take(&mut r.signal_rows)))
                    .collect();
                // One bulk call per slice of the window, the slices fetched
                // in parallel: a single call demand-pages the signal one
                // fault at a time, which on a network filesystem paced the
                // whole conversion (~250 MB/s with every encoder idle).
                // Each slice is still one ascending sweep.
                //
                // The reader parses the signal footer lazily, inside a
                // `OnceLock` whose initialiser itself fans out over rayon. Hit
                // first from several pool tasks at once, a worker waiting in
                // that initialiser can steal a sibling slice that then blocks
                // on the same `OnceLock`: a deadlock. So the first slice is
                // fetched here, serially, before any fan-out.
                let first = req.len().min(POD5_FETCH_MIN_READS);
                let mut chunks = inp.reader.get_compressed_signal_bulk(&req[..first])?;
                let req = &req[first..];
                let per = req
                    .len()
                    .div_ceil(2 * rayon::current_num_threads())
                    .max(POD5_FETCH_MIN_READS);
                chunks.extend(
                    req.par_chunks(per)
                        .map(|part| inp.reader.get_compressed_signal_bulk(part))
                        .collect::<escapepod_pod5::Result<Vec<_>>>()?
                        .into_iter()
                        .flatten(),
                );
                let items = batch
                    .into_iter()
                    .zip(chunks)
                    .map(|((read, rg), (_, chunks))| Pod5Item {
                        file: fi,
                        read,
                        rg,
                        chunks,
                    })
                    .collect();
                Ok(emit(items))
            };
            for batch in reads_batches(&inp.reader)? {
                let batch = batch?;
                let view = ReadsBatchView::new(&batch, false)?;
                for row in 0..view.num_rows() {
                    let read = view.read(row)?;
                    let rg = inp
                        .rg_by_run
                        .get(read.run_info_index as usize)
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "{}: read {} refers to run info {} but the file has {}",
                                inp.path.display(),
                                read.read_id,
                                read.run_info_index,
                                inp.rg_by_run.len()
                            ))
                        })?
                        .get(&read.pore_type)
                        .copied()
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "{}: read {} has pore type {:?} that the read-group scan missed",
                                inp.path.display(),
                                read.read_id,
                                read.pore_type.as_str()
                            ))
                        })?;
                    samples += read.num_samples;
                    pending.push((read, rg));
                    if pending.len() >= POD5_WINDOW_READS || samples >= POD5_WINDOW_SAMPLES {
                        samples = 0;
                        if !flush(&mut pending, emit)? {
                            return Ok(());
                        }
                    }
                }
            }
            if !flush(&mut pending, emit)? {
                return Ok(());
            }
        }
        Ok(())
    };

    let groups_ref = &groups;
    let header_ref = &header;
    let paths_ref = &paths;
    let process = move |items: Vec<Pod5Item>| -> Result<Vec<(Uuid, Vec<u8>)>> {
        items
            .into_par_iter()
            .map_init(
                || (EncodeScratch::default(), Vec::<i16>::new()),
                |(scratch, signal), item| {
                    let path = &paths_ref[item.file];
                    let id = item.read.read_id;
                    let ctx = |e: &dyn std::fmt::Display| {
                        Error::Invalid(format!("{}: read {id}: {e}", path.display()))
                    };
                    signal.clear();
                    for c in &item.chunks {
                        let s =
                            decompress_signal(&c.data, c.samples as usize).map_err(|e| ctx(&e))?;
                        signal.extend_from_slice(&s);
                    }
                    if signal.len() as u64 != item.read.num_samples {
                        return Err(ctx(&format!(
                            "signal decodes to {} samples but the reads table says {}",
                            signal.len(),
                            item.read.num_samples
                        )));
                    }
                    let run = &groups_ref[item.rg as usize].0;
                    let rec = record_from_pod5(&item.read, std::mem::take(signal), item.rg, run)
                        .map_err(|e| e.with_path(path))?;
                    let bytes = enc
                        .encode(&rec, header_ref, scratch)
                        .map_err(|e| e.with_path(path))?;
                    *signal = rec.signal;
                    Ok((id, bytes))
                },
            )
            .collect()
    };

    let sink = move |st: &mut St, batch: Vec<(Uuid, Vec<u8>)>| -> Result<()> {
        let n = batch.len() as u64;
        for (id, bytes) in batch {
            if !st.seen.insert(id) {
                st.dups += 1;
                continue;
            }
            let mut buf = Uuid::encode_buffer();
            let s = id.hyphenated().encode_lower(&mut buf);
            st.writer.write(s, &bytes)?;
            st.written += 1;
        }
        progress(n);
        Ok(())
    };

    let st = pipeline(sink_state, produce, process, sink)?;
    if st.dups > 0 {
        w.warn(format!(
            "{} duplicate read ids skipped (first occurrence kept)",
            st.dups
        ));
    }
    st.writer.finish()?;
    Ok(ConvertReport {
        reads_written: st.written,
        duplicates_skipped: st.dups,
        warnings: w.into_vec(),
    })
}

// ---------------------------------------------------------------------------
// SLOW5 -> POD5
// ---------------------------------------------------------------------------

struct SrcFile {
    reader: Source,
    header: Slow5Header,
    codecs: (RecordCompression, SignalCompression),
    aux: AuxMap,
    specs: Vec<RunSpec>,
    /// Run index per read group.
    run_of_group: Vec<usize>,
}

struct SrcWindow {
    file: usize,
    raws: Vec<Raw>,
}

struct Slow5Item {
    file: usize,
    offset: u64,
    rg: u32,
    digitisation: f64,
    sampling_rate: f64,
    read: ReadData,
    chunks: Vec<CompressedSignalChunk>,
    bytes: u64,
}

/// Convert SLOW5/BLOW5 files to one POD5 file, reads in input order.
pub fn slow5_to_pod5(
    inputs: &[PathBuf],
    out: &Path,
    o: &ConvertOptions,
    progress: &(dyn Fn(u64) + Sync),
) -> Result<ConvertReport> {
    let w = Warnings::new();

    // Pre-pass: headers, runs (deduplicated by acquisition_id, first wins).
    let mut files: Vec<SrcFile> = Vec::new();
    for path in inputs {
        let reader = Source::open(path)?;
        let header = reader.header().clone();
        let codecs = reader.codecs();
        let aux = AuxMap::new(&header, path, &w);
        let specs = runs_from_header(&header, path, &w)?;
        files.push(SrcFile {
            reader,
            header,
            codecs,
            aux,
            specs,
            run_of_group: Vec::new(),
        });
    }
    let per_file: Vec<Vec<RunInfoData>> = files
        .iter()
        .map(|f| f.specs.iter().map(|s| s.info.clone()).collect())
        .collect();
    let per_file_refs: Vec<&[RunInfoData]> = per_file.iter().map(Vec::as_slice).collect();
    let (run_infos, run_map) = deduplicate_run_infos(&per_file_refs);
    // The spec that defines each run: the first group that names it.
    let mut run_specs: Vec<Option<(RunSpec, usize)>> = vec![None; run_infos.len()];
    for (fi, f) in files.iter_mut().enumerate() {
        f.run_of_group = f
            .specs
            .iter()
            .map(|s| run_map[&s.info.acquisition_id] as usize)
            .collect();
        for (g, s) in f.specs.iter().enumerate() {
            let slot = &mut run_specs[f.run_of_group[g]];
            if slot.is_none() {
                *slot = Some((s.clone(), fi));
            }
        }
    }
    let run_specs: Vec<(RunSpec, usize)> = run_specs.into_iter().flatten().collect();

    let mut pore_types: Vec<String> = Vec::new();
    for f in &files {
        for s in &f.specs {
            if !pore_types.iter().any(|p| p == s.pore_type.as_str()) {
                pore_types.push(s.pore_type.as_str().to_string());
            }
        }
    }
    let opts = WriterOptions {
        predefined_dictionaries: Some(PredefinedDictionaries {
            pore_types: Some(pore_types),
            end_reasons: Some(END_REASON_LABELS.iter().map(|s| s.to_string()).collect()),
            run_infos: Some(run_infos.iter().map(|r| r.acquisition_id.clone()).collect()),
        }),
        durability: o.durability,
        ..WriterOptions::default()
    };
    let chunk_size = opts.max_signal_chunk_size as usize;
    let mut writer = Writer::create(out, opts)?;
    // Table order must equal dictionary order: register every run now.
    for (i, (spec, _)) in run_specs.iter().enumerate() {
        let mut info = run_infos[i].clone();
        if let Some(sr) = spec.sample_rate
            && sr.fract() == 0.0
            && (0.0..=65535.0).contains(&sr)
        {
            info.sample_rate = sr as u16;
        }
        writer.add_run_info(info)?;
    }

    let paths: Vec<PathBuf> = files
        .iter()
        .map(|f| f.reader.path().to_path_buf())
        .collect();
    type Meta = (
        Slow5Header,
        (RecordCompression, SignalCompression),
        AuxMap,
        Vec<RunSpec>,
    );
    let meta: Vec<Meta> = files
        .iter()
        .map(|f| (f.header.clone(), f.codecs, f.aux.clone(), f.specs.clone()))
        .collect();
    let run_of_group: Vec<Vec<usize>> = files.iter().map(|f| f.run_of_group.clone()).collect();

    struct PodSink<'a> {
        writer: Writer,
        seen: HashSet<Uuid>,
        state: Vec<Option<(f64, f64)>>,
        written: u64,
        dups: u64,
        paths: &'a [PathBuf],
        run_specs: &'a [(RunSpec, usize)],
        run_of_group: &'a [Vec<usize>],
        w: &'a Warnings,
    }
    let sink_state = PodSink {
        writer,
        seen: HashSet::new(),
        state: vec![None; run_specs.len()],
        written: 0,
        dups: 0,
        paths: &paths,
        run_specs: &run_specs,
        run_of_group: &run_of_group,
        w: &w,
    };

    let produce = move |emit: &mut dyn FnMut(SrcWindow) -> bool| -> Result<()> {
        for (fi, f) in files.iter_mut().enumerate() {
            loop {
                let raws = f.reader.next_window()?;
                if raws.is_empty() {
                    break;
                }
                if !emit(SrcWindow { file: fi, raws }) {
                    return Ok(());
                }
            }
        }
        Ok(())
    };

    let wref = &w;
    let meta_ref = &meta;
    let paths_ref = &paths;
    let process = move |win: SrcWindow| -> Result<Vec<Slow5Item>> {
        let (header, codecs, aux, specs) = &meta_ref[win.file];
        let path = &paths_ref[win.file];
        win.raws
            .into_par_iter()
            .map_init(DecodeScratch::default, |scratch, raw| {
                let rec =
                    decode_raw(&raw, header, *codecs, scratch).map_err(|e| e.with_path(path))?;
                let mut read = read_from_record(&rec, aux, path, wref)?;
                read.pore_type = specs[rec.read_group as usize].pore_type.clone();
                let chunks = rec
                    .signal
                    .chunks(chunk_size)
                    .map(|c| {
                        Ok(CompressedSignalChunk {
                            read_id: read.read_id,
                            samples: c.len() as u32,
                            data: Arc::from(compress_signal(c)?),
                        })
                    })
                    .collect::<Result<Vec<_>>>()
                    .map_err(|e: Error| e.with_path(path))?;
                Ok(Slow5Item {
                    file: win.file,
                    offset: raw.offset(),
                    rg: rec.read_group,
                    digitisation: rec.digitisation,
                    sampling_rate: rec.sampling_rate,
                    read,
                    chunks,
                    bytes: raw.size(),
                })
            })
            .collect()
    };

    let sink = move |st: &mut PodSink<'_>, items: Vec<Slow5Item>| -> Result<()> {
        let mut bytes = 0u64;
        for item in items {
            bytes += item.bytes;
            let id = item.read.read_id;
            if !st.seen.insert(id) {
                st.dups += 1;
                continue;
            }
            let path = &st.paths[item.file];
            let run = st.run_of_group[item.file][item.rg as usize];
            match st.state[run] {
                None => {
                    let (spec, _) = &st.run_specs[run];
                    let info = finalize_run_info(
                        spec,
                        item.digitisation,
                        item.sampling_rate,
                        path,
                        &id.to_string(),
                        st.w,
                    )?;
                    st.writer.replace_run_info(run as u32, info)?;
                    st.state[run] = Some((item.digitisation, item.sampling_rate));
                }
                Some((d, sr)) => {
                    if d != item.digitisation || sr != item.sampling_rate {
                        return Err(Error::Invalid(format!(
                            "{}: read {id} (byte {}): digitisation {} / sampling_rate {} differ from {d} / {sr} earlier in run {}",
                            path.display(),
                            item.offset,
                            item.digitisation,
                            item.sampling_rate,
                            st.run_specs[run].0.info.acquisition_id
                        )));
                    }
                }
            }
            let mut read = item.read;
            read.run_info_index = run as u32;
            st.writer
                .add_read_with_compressed_signal(read, &item.chunks)?;
            st.written += 1;
        }
        progress(bytes);
        Ok(())
    };

    let st = pipeline(sink_state, produce, process, sink)?;
    if st.dups > 0 {
        w.warn(format!(
            "{} duplicate read ids skipped (first occurrence kept)",
            st.dups
        ));
    }
    let (written, dups) = (st.written, st.dups);
    if st.writer.current_signal_row() == 0 {
        // The POD5 writer cannot produce a file without a signal table.
        return Err(Error::Invalid(format!(
            "no signal to write: {} contains no reads with samples, and a POD5 file needs at least one",
            paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    st.writer.finish()?;
    Ok(ConvertReport {
        reads_written: written,
        duplicates_skipped: dups,
        warnings: w.into_vec(),
    })
}

// ---------------------------------------------------------------------------
// SLOW5 -> SLOW5
// ---------------------------------------------------------------------------

/// One window re-encoded: source bytes consumed and `(read id, encoded)`.
type Recoded = (u64, Vec<(String, Vec<u8>)>);

/// Re-encode one SLOW5/BLOW5 file (codecs apply to BLOW5 output). The header passes through
/// with its version set to what we write (0.2.0).
pub fn slow5_to_slow5(
    input: &Path,
    out: &Path,
    o: &ConvertOptions,
    progress: &(dyn Fn(u64) + Sync),
) -> Result<ConvertReport> {
    let mut reader = Source::open(input)?;
    let header = reader.header().clone();
    let codecs = reader.codecs();
    let writer = Sink::create(out, &header, o)?;
    let enc = Encoder::new(out, o);

    struct St {
        writer: Sink,
        written: u64,
    }
    let produce = move |emit: &mut dyn FnMut(Vec<Raw>) -> bool| -> Result<()> {
        loop {
            let raws = reader.next_window()?;
            if raws.is_empty() || !emit(raws) {
                return Ok(());
            }
        }
    };
    let header_ref = &header;
    let process = move |raws: Vec<Raw>| -> Result<Recoded> {
        let bytes = raws.iter().map(Raw::size).sum();
        let recs = raws
            .into_par_iter()
            .map_init(
                || (DecodeScratch::default(), EncodeScratch::default()),
                |(d, e), raw| {
                    let rec =
                        decode_raw(&raw, header_ref, codecs, d).map_err(|e| e.with_path(input))?;
                    let bytes = enc
                        .encode(&rec, header_ref, e)
                        .map_err(|e| e.with_path(input))?;
                    Ok((rec.read_id, bytes))
                },
            )
            .collect::<Result<Vec<_>>>()?;
        Ok((bytes, recs))
    };
    let sink = move |st: &mut St, (bytes, recs): Recoded| -> Result<()> {
        for (id, enc) in recs {
            st.writer.write(&id, &enc)?;
            st.written += 1;
        }
        progress(bytes);
        Ok(())
    };
    let st = pipeline(St { writer, written: 0 }, produce, process, sink)?;
    let written = st.written;
    st.writer.finish()?;
    Ok(ConvertReport {
        reads_written: written,
        duplicates_skipped: 0,
        warnings: Vec::new(),
    })
}
