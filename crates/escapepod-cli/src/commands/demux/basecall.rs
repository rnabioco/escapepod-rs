//! Basecall subcommand — CTC-CRF barcode basecalling from detected boundaries.
//!
//! Consumes `escpod demux detect`'s boundaries CSV and emits one row per read
//! with the decoded barcode-region sequence. That is the step the Stage-1
//! hybrid pipeline (rnabioco/escapepod-models#27) had to drop into Python for:
//!
//! ```text
//! escpod demux detect --method cnn   ->  boundaries.csv
//! escpod demux basecall --barcodes   ->  classifications.csv   <- this command
//! escpod demux split --classifications ...
//! ```
//!
//! With `--barcodes` the output carries `read_id`/`barcode`, which is exactly
//! what `escpod demux split` reads, so the pipeline runs end to end with no
//! Python in the middle. Without it, only decoded sequences are emitted — useful
//! when the references are not settled, or for QC on the decode alone.
//!
//! Confidence is the edit-distance margin to the second-best reference, which
//! is the definition the model's published precision-at-recovery numbers were
//! computed with.

use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use escapepod_demux::crf::{
    BarcodeMatch, BarcodeRefs, CrfEncoder, CrfScratch, RefChains, ScoredDecode,
};
use escapepod_signal::pod5::{Reader, ReadsBatchView};
use rayon::prelude::*;
use tracing::{info, warn};

use super::utils::{decode_chunks_to, parse_boundaries_csv};
use crate::progress::create_progress_bar;
use crate::style;

/// Arguments for the basecall subcommand.
#[derive(Debug, clap::Args)]
pub struct BasecallArgs {
    /// Input POD5 file(s) or directory
    #[arg(required = true, value_name = "FILES")]
    pub input: Vec<PathBuf>,

    /// Detected boundaries CSV (from `escpod demux detect`)
    #[arg(long, required = true, value_name = "FILE")]
    pub boundaries: PathBuf,

    /// CRF encoder bundle directory (`metadata.json` + the ONNX graph it names)
    #[arg(long, required = true, value_name = "DIR")]
    pub model: PathBuf,

    /// Output CSV of decoded sequences
    #[arg(short, long, required = true, value_name = "FILE")]
    pub output: PathBuf,

    /// Barcode reference CSV (`name,sequence` columns). Given this, each read
    /// is assigned to its closest reference by edit distance and the output
    /// gains `barcode`/`confidence` columns that `escpod demux split` consumes
    /// directly. Without it, only decoded sequences are emitted.
    #[arg(long, value_name = "FILE")]
    pub barcodes: Option<PathBuf>,

    /// Call a read `unclassified` when its edit-distance margin to the
    /// second-best reference is below this. 0 keeps every call, including
    /// outright ties; gate downstream instead if you want the raw margins.
    #[arg(long, default_value = "0", value_name = "N", requires = "barcodes")]
    pub min_margin: u32,

    /// Also score every reference against the lattice itself, adding
    /// `crf_logp`, `crf_margin`, `crf_best` and `mean_logpost` columns.
    ///
    /// `crf_logp` is `log P(called barcode | signal)` — a real probability,
    /// unlike `confidence`, which is an edit distance between two strings and
    /// on a designed panel measures how far apart the references are rather
    /// than how sure the model is (#241). `crf_margin` is the called barcode's
    /// log-odds in nats against its best alternative, so it goes negative when
    /// the lattice prefers something else; `crf_best` names what that is.
    ///
    /// Measured at +7.6% on this command over 20k RNA004 reads. Off by default
    /// anyway: the columns are an output change, and on the GPU it costs more
    /// than that — the constrained scan needs the raw scores, so the decode
    /// comes back to the host while the encoder stays on the device.
    #[arg(long, requires = "barcodes")]
    pub ref_scores: bool,

    /// Call a read `unclassified` when the lattice's log-odds for the called
    /// barcode against its best alternative are below this, in nats
    /// (implies `--ref-scores`).
    ///
    /// The gate `--min-margin` cannot be. Edit distance to a designed panel
    /// takes a handful of values — over one production flowcell, 99% of reads
    /// land on three of them — so `--min-margin` is a cliff, not a dial. This
    /// is continuous, and because the margin is measured against the *called*
    /// barcode it is negative whenever the lattice prefers a different one, so
    /// any positive threshold also drops those.
    ///
    /// Rough scale: 0.7 nats is 2:1 odds, 2.3 is 10:1, 4.6 is 100:1.
    #[arg(long, value_name = "NATS", requires = "barcodes")]
    pub min_crf_margin: Option<f32>,

    /// Call a read `unclassified` when `P(called barcode | signal)` is below
    /// this (implies `--ref-scores`).
    ///
    /// A different question from `--min-crf-margin`: this asks whether the
    /// model is confident in absolute terms, rather than whether it can tell
    /// the call apart from the next reference. A read can be certain it is
    /// *not* the other 15 barcodes and still put only half its mass on any
    /// reference at all.
    #[arg(long, value_name = "P", requires = "barcodes")]
    pub min_crf_prob: Option<f32>,

    /// Overrule the bundle's declared `boundary.margin` for this run.
    ///
    /// Reads below the threshold emit an empty sequence rather than a poor one,
    /// so a run full of `decoded_len=0` means the gate, not the decode. See
    /// `escpod demux --help`; prefer fixing the bundle's declaration.
    #[arg(long, value_name = "N", help_heading = "Advanced Options")]
    pub boundary_margin: Option<usize>,

    /// Overrule the bundle's declared `boundary.clamp_max_shift`: decode a read
    /// whose adapter ends before the model's `chunk` from `[0, chunk]`, provided
    /// `chunk - adapter_end` is at most N. 0 disables it.
    ///
    /// Reaches reads `--boundary-margin` cannot: their window would start before
    /// sample 0. Measured against an independent label those reads are mostly
    /// not callable (28% design-consistent at shifts up to 300 against 85% for
    /// full-window reads; #323) — see `escpod demux --help` before turning it
    /// on, and check the calls it adds against something the decode cannot
    /// influence.
    #[arg(long, value_name = "N", help_heading = "Advanced Options")]
    pub clamp_max_shift: Option<usize>,

    /// Where encoder inference runs. `auto` (the default) prefers the GPU —
    /// the encoder is ~91% of this command's CPU cost. The lattice decode's own
    /// placement is the encoder's business either way.
    #[command(flatten)]
    pub device: crate::device::DeviceArgs,

    /// Number of threads for parallel processing
    #[arg(short = 't', long, visible_short_alias = 'j', value_name = "N")]
    pub threads: Option<usize>,
}

/// Where encoder inference runs. The lattice decode is on the CPU in both
/// cases — see `escapepod_demux::crf::encoder_gpu` for why.
enum Basecaller {
    Cpu(Box<CrfEncoder>),
    #[cfg(feature = "gpu")]
    Gpu(Box<escapepod_demux::crf::CrfEncoderGpu>),
}

impl Basecaller {
    fn metadata(&self) -> &escapepod_demux::crf::CrfMetadata {
        match self {
            Self::Cpu(e) => e.metadata(),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.metadata(),
        }
    }

    fn set_boundary_margin(&mut self, margin: usize) {
        match self {
            Self::Cpu(e) => e.set_boundary_margin(margin),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.set_boundary_margin(margin),
        }
    }

    fn set_clamp_max_shift(&mut self, shift: usize) {
        match self {
            Self::Cpu(e) => e.set_clamp_max_shift(shift),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.set_clamp_max_shift(shift),
        }
    }

    /// Wait for the GPU encoder's in-flight parity checks (#448); a strict
    /// (`--device gpu`) failure becomes the command's error.
    fn finish_parity(&self) -> anyhow::Result<()> {
        match self {
            Self::Cpu(_) => Ok(()),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => Ok(e.finish_parity()?),
        }
    }

    fn layout(&self) -> &escapepod_demux::crf::CrfLayout {
        match self {
            Self::Cpu(e) => e.layout(),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.layout(),
        }
    }

    /// Basecall a batch of already-prepped windows (`None` = no usable window).
    ///
    /// The CPU path runs one read per rayon worker, because tract has no
    /// efficient batched LSTM; the GPU path submits the whole batch in one
    /// onnxruntime call and then fans the decode back out across workers.
    fn basecall_prepped(
        &self,
        prepped: &[Option<Vec<f32>>],
    ) -> anyhow::Result<Vec<Option<String>>> {
        match self {
            Self::Cpu(encoder) => Ok(prepped
                .par_iter()
                .map_init(CrfScratch::new, |scratch, w| {
                    let w = w.as_ref()?;
                    encoder
                        .basecall_prepped(w, scratch)
                        .inspect_err(|e| warn!("encoder: {e}"))
                        .ok()
                })
                .collect()),
            #[cfg(feature = "gpu")]
            Self::Gpu(encoder) => Ok(encoder.basecall_batch(prepped)?),
        }
    }

    fn ref_chains(&self, seqs: &[&[u8]]) -> anyhow::Result<RefChains> {
        Ok(match self {
            Self::Cpu(e) => e.ref_chains(seqs)?,
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.ref_chains(seqs)?,
        })
    }

    /// [`Self::basecall_prepped`], additionally scoring every reference in
    /// `chains` against the lattice — see `--ref-scores`.
    fn basecall_prepped_scored(
        &self,
        prepped: &[Option<Vec<f32>>],
        chains: &RefChains,
    ) -> anyhow::Result<Vec<Option<ScoredDecode>>> {
        match self {
            Self::Cpu(encoder) => Ok(prepped
                .par_iter()
                .map_init(CrfScratch::new, |scratch, w| {
                    let w = w.as_ref()?;
                    encoder
                        .basecall_prepped_with_refs(w, scratch, chains)
                        .inspect_err(|e| warn!("encoder: {e}"))
                        .ok()
                })
                .collect()),
            #[cfg(feature = "gpu")]
            Self::Gpu(encoder) => Ok(encoder.basecall_batch_with_refs(prepped, chains)?),
        }
    }
}

/// One read's result. `sequence` is `None` when the read had no usable window.
struct Decoded {
    read_id: uuid::Uuid,
    adapter_end: usize,
    sequence: Option<String>,
    call: Option<BarcodeMatch>,
    /// The lattice's own view of the panel, under `--ref-scores`.
    scored: Option<ScoredDecode>,
}

/// escpod's own sentinel for a read that could not be placed (`demux/run.rs`).
const UNCLASSIFIED: &str = escapepod_signal::pod5::sidecar::UNCLASSIFIED_LABEL;

/// The thresholds that can turn a matched read into `unclassified`.
///
/// Grouped rather than passed loose because they compose: a read has to clear
/// all of them, and which ones are set is a property of the run, not of the row
/// being written.
struct Gates {
    min_margin: u32,
    min_crf_margin: Option<f32>,
    min_crf_prob: Option<f32>,
}

impl Gates {
    /// Whether `call` survives every gate.
    ///
    /// A reference with no runner-up passes the margin gates rather than
    /// failing them: with nothing to compare against there is no margin to
    /// test, which is not the same as a margin of zero. Both the edit-distance
    /// and the lattice margin treat it that way, so `--min-margin` and
    /// `--min-crf-margin` cannot disagree about a single-reference panel.
    fn passes(&self, call: &BarcodeMatch, scored: Option<&ScoredDecode>) -> bool {
        if !call.margin.is_none_or(|m| m >= self.min_margin) {
            return false;
        }
        // The CRF gates are `requires = "barcodes"`, not `ref_scores` — but
        // setting either also flips `want_scores` on (see below), so a run
        // that sets one always has the scores to test it against.
        let Some((logp, margin)) = scored.and_then(|s| s.call(call.index)) else {
            return true;
        };
        if let Some(t) = self.min_crf_margin
            && margin.is_some_and(|m| m < t)
        {
            return false;
        }
        if let Some(t) = self.min_crf_prob
            && logp.exp() < t
        {
            return false;
        }
        true
    }
}

/// Write one row, in whichever of the two column sets is in effect.
///
/// Every read that reached the decoder gets a row, including ones that could
/// not be decoded — they are emitted as `unclassified` rather than dropped, so
/// `escpod demux split` cannot silently lose reads and the output row count
/// stays reconcilable against the boundaries file.
fn write_row(
    out: &mut impl Write,
    d: &Decoded,
    refs: Option<&BarcodeRefs>,
    gates: &Gates,
) -> std::io::Result<()> {
    let seq = d.sequence.as_deref().unwrap_or("");
    let Some(refs) = refs else {
        return writeln!(out, "{},{},{},{}", d.read_id, d.adapter_end, seq.len(), seq);
    };
    let dist = |v: Option<u32>| v.map(|v| v.to_string()).unwrap_or_default();
    let (barcode, best, second, margin) = match &d.call {
        Some(c) => (
            if gates.passes(c, d.scored.as_ref()) {
                refs.name(c.index)
            } else {
                UNCLASSIFIED
            },
            c.best_dist.to_string(),
            dist(c.second_best_dist),
            dist(c.margin),
        ),
        None => (UNCLASSIFIED, String::new(), String::new(), String::new()),
    };
    write!(
        out,
        "{},{},{},{},{},{},{},{}",
        d.read_id,
        barcode,
        margin,
        best,
        second,
        d.adapter_end,
        seq.len(),
        seq
    )?;
    let Some(scored) = &d.scored else {
        return writeln!(out);
    };
    // These describe the barcode the edit distance matched, whether or not a
    // gate then rejected it: a row that reads `unclassified` should say what it
    // was rejected for, the same way `best_dist` stays populated on a row
    // `--min-margin` dropped.
    let (logp, call_margin) = d.call.as_ref().and_then(|c| scored.call(c.index)).map_or(
        (String::new(), String::new()),
        |(l, m)| {
            (
                format!("{l:.4}"),
                m.map(|m| format!("{m:.4}")).unwrap_or_default(),
            )
        },
    );
    writeln!(
        out,
        ",{},{},{},{:.4}",
        logp,
        call_margin,
        scored.best().map(|(i, _, _)| refs.name(i)).unwrap_or(""),
        scored.mean_logpost,
    )
}

/// Run the basecall subcommand.
/// One batch handed from the reader to the encoder: per-read `(id, adapter_end)`
/// and the prepped windows, in the same order and the same length.
type Block = (Vec<uuid::Uuid>, Vec<usize>, Vec<Option<Vec<f32>>>);

/// The reader half of the pipeline: one sequential sweep of the inputs, prepping
/// each Arrow batch and handing it off.
///
/// The sweep is single-streamed on purpose — fanning per-read signal reads across
/// workers collapses throughput on a network filesystem (#72), which is why this
/// has the same shape as `fingerprint`. Only the *handoff* is concurrent, so the
/// encoder can run batch N while this reads batch N+1.
///
/// Every failure here is fatal rather than skipped. Inputs are already resolved
/// to existing `.pod5` files (see `super::run`), so an open that fails means a
/// truncated or corrupt file, and a batch that fails to decode drops ~1000 reads
/// — either way the old warn-and-continue wrote a short, or header-only,
/// classifications CSV and exited 0, which is indistinguishable downstream from
/// a run where no read passed the gates (escapepod-rs#293).
fn produce_blocks(
    inputs: &[PathBuf],
    boundaries: &std::collections::HashMap<uuid::Uuid, escapepod_demux::ReadBoundaries>,
    meta: &escapepod_demux::crf::CrfMetadata,
    tx: &std::sync::mpsc::SyncSender<Block>,
) -> anyhow::Result<()> {
    for path in inputs {
        let reader = Reader::open(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let batches = reader
            .read_batches()
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        for batch_result in batches {
            let batch = batch_result?;
            let view = ReadsBatchView::new(&batch, false)?;
            let reads: Vec<_> = (0..view.num_rows())
                .filter_map(|row| super::utils::read_row_or_warn(&view, row))
                .filter(|r| !r.signal_rows.is_empty() && boundaries.contains_key(&r.read_id))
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

            // Signal decompression, calibration and standardisation are all
            // CPU work and independent per read, so they fan out here; the
            // encoder then sees a ready batch (which is what lets the GPU path
            // submit one call per Arrow batch).
            let prepped: Vec<(uuid::Uuid, usize, Option<Vec<f32>>)> = bulk
                .par_iter()
                .map(|(i, chunks)| {
                    let read = &reads[*i];
                    let adapter_end = boundaries
                        .get(&read.read_id)
                        .map(|b| b.adapter_end)
                        .unwrap_or(0);
                    let window = (|| {
                        // Only the window ending at the adapter is ever read,
                        // so decode that prefix rather than a whole transcript
                        // — and calibrate only the window, not the prefix.
                        //
                        // Under clamping the window can extend PAST the adapter,
                        // to `[0, chunk]`, so the prefix has to reach `chunk` or
                        // the read arrives one sample short of its own window and
                        // is refused for a reason that looks like geometry.
                        //
                        // A read-end model wants the *suffix* instead, and any
                        // prefix bound would relocate the end it anchors on — so
                        // it gets the whole read and ignores `adapter_end`.
                        let need = if meta.needs_full_read() {
                            None
                        } else if meta.clamp_max_shift() > 0 {
                            Some(adapter_end.max(meta.signal.chunk))
                        } else {
                            Some(adapter_end)
                        };
                        let adc = decode_chunks_to(chunks, need)?;
                        let mut w = Vec::new();
                        meta.prep_adc_into(
                            &adc,
                            adapter_end,
                            read.calibration_offset,
                            read.calibration_scale,
                            &mut w,
                        )
                        .ok()
                        .map(|()| w)
                    })();
                    (read.read_id, adapter_end, window)
                })
                .collect();

            // Split rather than clone: the encoder wants the windows by
            // themselves, and they are the large half of the block.
            let mut ids = Vec::with_capacity(prepped.len());
            let mut ends = Vec::with_capacity(prepped.len());
            let mut windows = Vec::with_capacity(prepped.len());
            for (id, adapter_end, window) in prepped {
                ids.push(id);
                ends.push(adapter_end);
                windows.push(window);
            }
            if tx.send((ids, ends, windows)).is_err() {
                // Consumer stopped early; its own error is the one worth
                // reporting, so end quietly and let that one surface.
                return Ok(());
            }
        }
    }
    Ok(())
}

pub fn run(args: BasecallArgs) -> anyhow::Result<()> {
    info!("{} barcode regions", style::action("Basecalling"));
    info!(
        "{} {} POD5 file(s)",
        style::label("Input:"),
        style::count(args.input.len())
    );
    info!(
        "{} {}",
        style::label("Model:"),
        style::path(args.model.display())
    );

    // Placed (and reported) before the bundle is opened, so a CPU encoder
    // announces its ~4x cost at second one rather than after the run.
    let use_gpu =
        crate::device::place_and_report(args.device.resolve(), crate::device::Stage::CrfEncoder)?
            .is_gpu();

    #[cfg(feature = "gpu")]
    let encoder = if use_gpu {
        info!(
            "{} GPU (onnxruntime CUDA)",
            style::label("Encoder runs on:")
        );
        let enc = escapepod_demux::crf::CrfEncoderGpu::load_bundle(&args.model)?;
        // Parity failures (#448) stop the run only when the GPU was demanded.
        enc.set_parity_strict(args.device.resolve() == crate::device::Device::Gpu);
        Basecaller::Gpu(Box::new(enc))
    } else {
        Basecaller::Cpu(Box::new(CrfEncoder::load_bundle(&args.model)?))
    };
    #[cfg(not(feature = "gpu"))]
    let encoder = {
        // `use_gpu` cannot be true here — `place_and_report` errors under
        // `--device gpu` and returns CPU under `auto` when `gpu` is absent —
        // but it is still read so the binding is not dead in this build.
        debug_assert!(!use_gpu);
        Basecaller::Cpu(Box::new(CrfEncoder::load_bundle(&args.model)?))
    };
    #[allow(unused_mut)]
    let mut encoder = encoder;
    // Same rule as the fused path: neither knob means anything without a
    // detector, so refuse rather than report a bound that never runs.
    if !encoder.metadata().needs_boundary() {
        for (flag, given) in [
            ("--boundary-margin", args.boundary_margin.is_some()),
            ("--clamp-max-shift", args.clamp_max_shift.is_some()),
        ] {
            if given {
                anyhow::bail!(
                    "{flag} is not applicable: this model anchors its window on the read \
                     end, so no boundary margin or window shift is involved."
                );
            }
        }
        // The CSV still selects which reads to basecall; only its `adapter_end`
        // column goes unused. Say so, because the command is named for it.
        info!(
            "{} anchored on the read end — the boundaries CSV selects reads, and its \
             adapter_end column is not read",
            style::label("Window:")
        );
    }
    if let Some(margin) = args.boundary_margin {
        let was = encoder.metadata().min_adapter_end();
        encoder.set_boundary_margin(margin);
        info!(
            "{} adapter_end >= {} (was {})",
            style::label("Boundary margin:"),
            style::count(encoder.metadata().min_adapter_end()),
            style::count(was),
        );
    }
    if let Some(shift) = args.clamp_max_shift {
        encoder.set_clamp_max_shift(shift);
    }
    let clamp = encoder.metadata().clamp_max_shift();
    if clamp > 0 {
        info!(
            "{} adapter_end down to {} decodes from [0, {}]",
            style::label("Window clamp:"),
            style::count(encoder.metadata().signal.chunk.saturating_sub(clamp)),
            style::count(encoder.metadata().signal.chunk),
        );
    }

    // Keep the ORT session alive past process exit when there is one, for the
    // reason spelled out on `run::LeakIf` (pykeio/ort#609). Applied here, at
    // construction, rather than after the last write: the rest of this function
    // is full of `?`, and a trailing `mem::forget` is skipped on exactly the
    // error paths — where an ordinary failure would then be masked by an
    // exit-134 glibc abort instead of reporting itself.
    #[cfg(feature = "gpu")]
    let leak_ort = matches!(encoder, Basecaller::Gpu(_));
    #[cfg(not(feature = "gpu"))]
    let leak_ort = false;
    let encoder = super::run::LeakIf::new(encoder, leak_ort);

    let meta = encoder.metadata();
    info!(
        "{} chunk={} stride={} t_len={} states={}",
        style::label("Encoder:"),
        style::value(meta.signal.chunk),
        style::value(meta.signal.stride),
        style::value(meta.t_len()),
        style::value(encoder.layout().n_states),
    );
    // Worth surfacing: these come from the sidecar, not config.toml, and using
    // the wrong pair degrades the decode silently.
    info!(
        "{} mean={:.3} stdev={:.3}",
        style::label("Standardisation:"),
        meta.standardisation.mean,
        meta.standardisation.stdev,
    );

    let boundaries = parse_boundaries_csv(&args.boundaries)?;
    info!(
        "{} {} boundary records",
        style::label("Loaded:"),
        style::count(boundaries.len())
    );

    let refs = args
        .barcodes
        .as_ref()
        .map(BarcodeRefs::from_csv)
        .transpose()?;
    if let Some(r) = &refs {
        info!(
            "{} {} barcode references",
            style::label("Loaded:"),
            style::count(r.len())
        );
        // The floor on what any call can mean: a read cannot be resolved to
        // better than half this, so a best_dist above it is a warning sign.
        if let Some(floor) = r.min_pairwise_distance() {
            info!(
                "{} minimum pairwise edit distance {}",
                style::label("References:"),
                style::value(floor)
            );
        }
    }

    let progress = create_progress_bar(boundaries.len() as u64, "Basecalling")?;
    let skipped = AtomicUsize::new(0);
    let mut out = BufWriter::new(std::fs::File::create(&args.output)?);
    // A gate implies the scores it gates on, matching the fused `demux`: the
    // flags are not independent choices, and `--min-crf-margin` silently doing
    // nothing would be the worse failure. Scoring needs the panel, so
    // `--ref-scores` without `--barcodes` is a clap `requires` error.
    let want_scores =
        args.ref_scores || args.min_crf_margin.is_some() || args.min_crf_prob.is_some();
    let chains = match (&refs, want_scores) {
        (Some(r), true) => Some(encoder.ref_chains(&r.sequences())?),
        _ => None,
    };
    if let Some(c) = &chains {
        info!(
            "{} {} references over {} shared lattice cells",
            style::label("Scoring:"),
            style::count(c.len()),
            style::count(c.cells()),
        );
    }
    let gates = Gates {
        min_margin: args.min_margin,
        min_crf_margin: args.min_crf_margin,
        min_crf_prob: args.min_crf_prob,
    };

    writeln!(
        out,
        "{}{}",
        if refs.is_some() {
            "read_id,barcode,confidence,best_dist,second_best_dist,adapter_end,decoded_len,decoded_seq"
        } else {
            "read_id,adapter_end,decoded_len,decoded_seq"
        },
        if chains.is_some() {
            ",crf_logp,crf_margin,crf_best,mean_logpost"
        } else {
            ""
        }
    )?;
    let mut written = 0usize;

    // Read ahead by one batch so the encoder is not idle across the signal read.
    //
    // The read itself is unchanged — still one sequential sweep, for the reason
    // in `produce_blocks` — but it now runs on its own thread, because the two
    // stages alternating in lockstep is what starves the encoder. Measured on a
    // 136 GB / 20-file input (A30, GPU encoder): 62% mean GPU utilisation with
    // 20% of samples below 5%, the dead windows being the reader stalled in a page fault
    // at ~2.4 MB/s while the device had nothing queued.
    //
    // Depth 2 is the whole buffer: one block in flight, one being built, so the
    // extra memory is bounded by a single batch of windows. The CPU encoder gets
    // the same overlap — it wants it for the same reason, and splitting the paths
    // would mean two copies of this loop.
    let (tx, rx) = std::sync::mpsc::sync_channel::<Block>(2);
    let inputs = &args.input;
    let bounds = &boundaries;
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let producer = scope.spawn(move || produce_blocks(inputs, bounds, meta, &tx));

        // Encode, match and write on this thread: `out`/`written` stay plain
        // locals, and blocks arrive in sweep order, so the output is unchanged.
        //
        // Consuming `rx` (rather than `rx.iter()`) is load-bearing on the error
        // path: it moves the receiver into this closure, so an early `?` below
        // drops it, the producer's next `send` fails, and the scope's join can
        // finish. Borrowed from outside, the receiver would outlive the closure
        // and a failed write would deadlock the join against a producer parked
        // on a full channel — turning an I/O error into a hang.
        for (ids, ends, windows) in rx {
            let n = ids.len();
            // Two shapes of the same call: with `--ref-scores` the decode also
            // returns the panel scores, so the reference scan runs inside it
            // rather than over scores nothing kept.
            let results: Vec<(Option<String>, Option<ScoredDecode>)> = match &chains {
                Some(c) => encoder
                    .basecall_prepped_scored(&windows, c)?
                    .into_iter()
                    .map(|s| (s.as_ref().map(|s| s.sequence.clone()), s))
                    .collect(),
                None => encoder
                    .basecall_prepped(&windows)?
                    .into_iter()
                    .map(|s| (s, None))
                    .collect(),
            };
            drop(windows);

            // Matching is independent per read and cheap next to the decode,
            // but 96 references x one alignment each is still worth fanning out.
            let decoded: Vec<Decoded> = ids
                .into_iter()
                .zip(ends)
                .zip(results)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|((read_id, adapter_end), (seq, scored))| {
                    let call = seq
                        .as_ref()
                        .and_then(|s| refs.as_ref().and_then(|r| r.match_sequence(s.as_bytes())));
                    Decoded {
                        read_id,
                        adapter_end,
                        sequence: seq,
                        call,
                        scored,
                    }
                })
                .collect();

            skipped.fetch_add(
                decoded.iter().filter(|d| d.sequence.is_none()).count(),
                Ordering::Relaxed,
            );
            for d in &decoded {
                write_row(&mut out, d, refs.as_ref(), &gates)?;
            }
            written += decoded.len();
            progress.inc(n as u64);
        }

        // The loop above ends only once every sender is gone, i.e. the producer
        // has returned, so this join cannot block. It is what turns an
        // unreadable input into a non-zero exit instead of a short CSV. On the
        // error path a `?` above skips it and the scope joins implicitly,
        // discarding the producer's (secondary) error — the write or encode
        // failure is the one worth reporting.
        producer
            .join()
            .map_err(|e| anyhow::anyhow!("demux reader thread panicked: {e:?}"))??;
        Ok(())
    })?;
    encoder.finish_parity()?;
    out.flush()?;
    progress.finish_and_clear();

    let skipped = skipped.load(Ordering::Relaxed);
    info!(
        "{} {} reads to {}",
        style::action("Wrote"),
        style::count(written),
        style::path(args.output.display())
    );
    if skipped > 0 {
        // Overwhelmingly `adapter_end` below the training window — the detector
        // overloads 0 for "no adapter" / "too short" / "inference failed", and
        // those reads are dropped rather than decoded from a partial window.
        info!(
            "{} {} reads without a usable {}-sample window",
            style::label("Skipped:"),
            style::count(skipped),
            style::value(encoder.metadata().signal.chunk),
        );
    }
    Ok(())
}
