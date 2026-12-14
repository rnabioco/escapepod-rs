//! Fused, streaming demux pipeline: decode each read's signal **once**, run
//! detect → fingerprint → classify in a single pass, and route the read
//! (block-level compressed copy, no re-decode/re-compress) into its barcode's
//! output POD5. No intermediate boundaries/fingerprints/classifications files
//! are written unless explicitly requested (`--classifications`).
//!
//! Pipeline (all stages overlap):
//!   A. rayon pool decodes + detects + fingerprints reads in parallel (per
//!      Arrow batch, bounded memory).
//!   B. classify — CPU per-read (in stage A), or, on the GPU, a dedicated GPU
//!      thread that is continuously fed fingerprint blocks through a bounded
//!      channel (double-buffered, so the GPU isn't idle between batches).
//!   C. one writer thread **per barcode** does the serial block-copy for that
//!      barcode — writes parallelize across barcodes instead of one global
//!      writer being the bottleneck.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::SyncSender;

use crate::progress::create_progress_bar;
use crate::style;
#[cfg(feature = "gpu")]
use escapepod_demux::crf::CrfEncoderGpu;
#[cfg(feature = "crf-decode")]
use escapepod_demux::crf::{
    BarcodeRefs, CrfEncoder, CrfError, CrfMetadata, CrfScratch, RefChains, ScoredDecode,
    WindowRefusal,
};
use escapepod_demux::{
    AnyModel, DtwSvmModel, GbmModel, GbmPredictor, SvmPredictor, SvmWorkspace,
    extract_fingerprint_from_signal, load_any_model,
};
use escapepod_signal::dtw::NormMethod;
use escapepod_signal::pod5::operations::{ABSENT_CODE, ABSENT_SCORE, ColumnValues, ColumnWrite};
use escapepod_signal::pod5::{
    CompressedSignalChunk, PredefinedDictionaries, ReadData, Reader, ReadsBatchView, RunInfoData,
    Uuid, Writer, WriterOptions,
};
use escapepod_signal::segmentation::{detect_adapter, downscale_normalize_into};
use rayon::prelude::*;
use tracing::info;

const UNCLASSIFIED: &str = escapepod_signal::pod5::sidecar::UNCLASSIFIED_LABEL;

/// Arguments for the fused demux pipeline.
#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// Input POD5 file(s) or directory. (Required for the fused pipeline;
    /// validated at runtime so the advanced subcommands aren't forced to
    /// provide it.)
    #[arg(value_name = "FILES")]
    pub input: Vec<PathBuf>,

    /// Trained classifier — a DTW-SVM / GBM JSON (auto-detected by JSON
    /// shape), or a CTC-CRF encoder bundle directory (`metadata.json` + the
    /// ONNX graph it names). A CRF bundle also needs `--barcodes`.
    ///
    /// Repeatable, to call several independent barcode axes in **one** pass
    /// over the POD5 — a dual-indexed library carries a 3' index and a 5' one,
    /// and reading them in two runs decompresses every read twice:
    ///
    ///     escpod demux reads.pod5 --model ldx=ldx32/ --model fdx=fdx4/ --annotate
    ///
    /// With more than one model each must be given as `NAME=PATH`, and `NAME`
    /// becomes that axis's sidecar annotation column — which is what
    /// `escpod sidecar annotate --design` keys a multi-column samplesheet on
    /// (`ldx,fdx -> condition,replicate`). The name is deliberately yours and
    /// not the bundle's: it names the axis in *your* experimental design, and
    /// the same model can serve different axes in different runs.
    ///
    /// Several models require `--annotate` (and/or `--classifications`) rather
    /// than `-d`: splitting POD5 files is single-axis, so do that afterwards
    /// with `demux split --sidecar --annotation <NAME>`. Only CRF bundles can
    /// be combined; see the error for why.
    #[arg(long, value_name = "[NAME=]FILE|DIR", action = clap::ArgAction::Append)]
    pub model: Vec<String>,

    /// Barcode reference CSV (`name,sequence`) for the CTC-CRF head. Required
    /// with a CRF bundle, ignored otherwise: the fingerprint heads carry their
    /// own barcode set in the model JSON, whereas the CRF emits sequence and
    /// has to be told what to match it against.
    ///
    /// These must be the sequences the model actually EMITS, which is not the
    /// training target: `state_len` leading bases only fix the initial CRF
    /// state and are never produced, so a 40-nt target emits 36 nt. Matching
    /// against full-length targets still calls the same barcode, but inflates
    /// every distance and compresses the confidence margin that `--min-margin`
    /// gates on (escapepod-models#36).
    #[cfg(feature = "crf-decode")]
    #[arg(long, value_name = "FILE")]
    pub barcodes: Option<PathBuf>,

    /// Call a read `unclassified` when its edit-distance margin to the
    /// second-best reference is below this (CRF head only). 0 keeps every
    /// call, including outright ties.
    #[cfg(feature = "crf-decode")]
    #[arg(
        long,
        default_value = "0",
        value_name = "N",
        help_heading = "Advanced Options"
    )]
    pub min_margin: u32,

    /// Score every reference against the lattice, giving each read a real
    /// `log P(barcode | signal)` (CRF head only).
    ///
    /// `confidence` is the edit-distance margin to the runner-up, which on a
    /// designed panel measures how far apart the references are, not how sure
    /// the model is: over one production 16-plex flowcell 99% of classified
    /// reads take one of three values, so `--min-margin` cannot trade recall
    /// for precision (#241). This computes what the lattice actually thought,
    /// which is continuous, and adds it to `--classifications`.
    ///
    /// Costs +3.6% on this pipeline; on the GPU more, because the
    /// constrained scan reads the raw scores and so brings the decode back to
    /// the host while the encoder stays on the device.
    #[cfg(feature = "crf-decode")]
    #[arg(long, help_heading = "Advanced Options")]
    pub ref_scores: bool,

    /// Call a read `unclassified` when the lattice's log-odds for the called
    /// barcode against its best alternative are below this, in nats
    /// (implies `--ref-scores`).
    ///
    /// The dial `--min-margin` is not: it is continuous, and it goes negative
    /// when the lattice prefers a different reference, so any positive
    /// threshold drops those too. 0.7 nats is 2:1 odds, 2.3 is 10:1, 4.6 is
    /// 100:1.
    #[cfg(feature = "crf-decode")]
    #[arg(long, value_name = "NATS", help_heading = "Advanced Options")]
    pub min_crf_margin: Option<f32>,

    /// Call a read `unclassified` when `P(called barcode | signal)` is below
    /// this (implies `--ref-scores`).
    ///
    /// Asks whether the model is confident in absolute terms, where
    /// `--min-crf-margin` asks whether it can tell the call from the next
    /// reference. A read can be sure it is not any of the other barcodes and
    /// still put little mass on any reference at all.
    #[cfg(feature = "crf-decode")]
    #[arg(long, value_name = "P", help_heading = "Advanced Options")]
    pub min_crf_prob: Option<f32>,

    /// Overrule the bundle's declared `boundary.margin` — the samples of
    /// `adapter_end` a read needs beyond the model's `chunk` before it decodes
    /// (CRF head only). Unset uses the bundle, which falls back to 200.
    ///
    /// The margin records how the training corpus was FILTERED, not what the
    /// encoder needs: `adapter_end >= chunk` already yields a full window, and
    /// the extra samples exist only because `extract_chunks.py` demanded them.
    /// Reads in `[chunk, chunk + margin)` are therefore dropped undecoded even
    /// though they are decodable. Lowering it decodes them from a window that
    /// reaches into the read's opening samples, which the model never saw in
    /// training — and whether those calls are *right* has to be checked against
    /// a label the decode cannot influence. Measured that way on ldx32 over a
    /// co-barcoded run (#323), the `[chunk, chunk + 200)` band agreed with the
    /// 5' index on the same molecule 55% of the time, against 85% for reads
    /// with a full window; under the bundle's lattice gate it agreed 84% at 56%
    /// yield. Use it under a gate, and prefer declaring the measured value in
    /// the bundle.
    ///
    /// With several models it applies to every head that has a boundary
    /// detector; read-end heads ignore it and are named as doing so. With only
    /// read-end models it is refused. The run summary reports how many reads
    /// each window rule refused, per axis.
    #[cfg(feature = "crf-decode")]
    #[arg(long, value_name = "N", help_heading = "Advanced Options")]
    pub boundary_margin: Option<usize>,

    /// Overrule the bundle's declared `boundary.clamp_max_shift`: decode a read
    /// whose adapter ends before the model's `chunk` from the window `[0,
    /// chunk]`, provided `chunk - adapter_end` is at most N. 0 disables it.
    ///
    /// `--boundary-margin` cannot reach these reads. Their window would start
    /// before sample 0, so there is nothing to relax — the signal genuinely runs
    /// out. Clamping keeps the window width and anchors it at the read start
    /// instead, sliding `chunk - adapter_end` samples of downstream signal into
    /// the tail.
    ///
    /// Measured against an independent per-read label (the 5' index on the same
    /// molecule; ldx32 v0.2.1 over FDX Run1, #323), the reads this reaches are
    /// not merely truncated: at shifts up to 300 the calls agree with the
    /// design 28% of the time against 85% for full-window reads, 45% of them
    /// land on codes absent from the pool, and larger shifts are at chance. The
    /// earlier nbc16 figures (97% within 2 edits of a reference) could not see
    /// this — a window holding no barcode still decodes to a perfect reference.
    /// Leave it at 0 unless a measurement of that kind says otherwise.
    ///
    /// Scoped to the heads with a boundary detector, like `--boundary-margin`.
    #[cfg(feature = "crf-decode")]
    #[arg(long, value_name = "N", help_heading = "Advanced Options")]
    pub clamp_max_shift: Option<usize>,

    /// Describe the model and exit: identity, signal geometry, bundled
    /// references, pinned boundary detector, published metrics, and the exact
    /// command line it needs. Reads no POD5, so it is safe to run against a
    /// model before trusting it.
    #[arg(long)]
    pub info: bool,

    /// Output directory for the per-barcode demultiplexed POD5 files
    /// (optional with --annotate: sidecar-only, no split files written)
    #[arg(short = 'd', long, value_name = "DIR")]
    pub output_dir: Option<PathBuf>,

    /// Record each read's barcode assignment in the input's .p5s sidecar
    /// (`escpod sidecar annotate` format). With no -d/--output-dir this is the only
    /// output: demux without duplicating the POD5, split on demand later
    /// with `demux split --sidecar`
    #[arg(long)]
    pub annotate: bool,

    /// Also write a per-read classifications table (CSV). Off by default —
    /// the pipeline streams in memory and only writes demuxed POD5.
    #[arg(long, value_name = "FILE", help_heading = "Advanced Options")]
    pub classifications: Option<PathBuf>,

    /// Prefix for the per-barcode output filenames (`<prefix>_<barcode>.pod5`)
    #[arg(long, default_value = "barcode", help_heading = "Advanced Options")]
    pub prefix: String,

    /// Adapter detection method: `cnn` or `llr`. **No default** — LLR is
    /// opt-in, never inferred.
    ///
    /// LLR boundaries cost 17.2 points of barcode recall against the same
    /// classifier (0.9928 -> 0.8196, escapepod-models#16) and the failure is
    /// silent: it runs and produces plausible output. So a model bundle that
    /// pins its detector supplies this, and otherwise you have to say which
    /// you want. Passing it explicitly overrides a bundle's choice, except
    /// that a bundle pinning `cnn` refuses to be downgraded to `llr`.
    #[arg(long, value_name = "{cnn,llr}", help_heading = "Advanced Options")]
    pub method: Option<String>,

    /// Path to the ADAPTed CNN ONNX model (only with `--method cnn`).
    #[cfg(feature = "cnn-detect")]
    #[arg(long, value_name = "FILE", help_heading = "Advanced Options")]
    pub cnn_model: Option<PathBuf>,

    /// Minimum observations for the adapter segment (LLR detect).
    #[arg(
        long,
        default_value = "200",
        value_name = "N",
        help_heading = "Advanced Options"
    )]
    pub min_adapter: usize,

    /// Border trim size (LLR detect).
    #[arg(
        long,
        default_value = "50",
        value_name = "N",
        help_heading = "Advanced Options"
    )]
    pub border_trim: usize,

    /// Downscale factor for LLR signal processing. Default 10 is the
    /// WarpDemuX-native mode (~5× faster detect, the dominant prep stage,
    /// with ~98% barcode agreement vs full resolution). Set 1 for
    /// full-resolution detect.
    #[arg(
        long,
        default_value = "10",
        value_name = "N",
        help_heading = "Advanced Options"
    )]
    pub downscale: usize,

    /// Where this pipeline's GPU-capable stages run — `auto` (default), `cpu`,
    /// or `gpu`. CPU prep stays parallel and feeds the device either way.
    ///
    /// Under `auto` the two stages that measurably win go to the GPU when one is
    /// usable: CNN adapter detection with `--method cnn` (~7x) and
    /// CTC-CRF encoder inference (~4x). With a CRF bundle the encoder
    /// is the case that pays off most — it is ~91% of that head's CPU cost
    /// (13.9 ms/read against a 1.19 ms AVX-512 lattice decode), so leaving it on
    /// the CPU leaves the device idle even with `--method cnn` detecting there.
    ///
    /// DTW-SVM classify stays on the **CPU** under `auto` because the CPU
    /// is faster: 113 s on 64 cores vs 132 s on an A30 for 1.22M reads, plus
    /// ~2.2 GB more RSS. `--device gpu` opts into it anyway, which is worth doing
    /// only when cores are scarce. GBM classify has no GPU path at all.
    ///
    /// `--device gpu` is a requirement: a missing Cargo feature, an absent
    /// device, or an onnxruntime that cannot register its CUDA execution
    /// provider all fail the run instead of falling back silently.
    #[command(flatten)]
    pub device: crate::device::DeviceArgs,

    /// Number of threads for parallel processing (default: 16, or all available CPUs if fewer)
    #[arg(short = 't', long, visible_short_alias = 'j', value_name = "N")]
    pub threads: Option<usize>,

    /// Print per-phase timing breakdown after completion
    #[arg(long)]
    pub profile: bool,
}

/// Owns `T` and, when `leak` is set, forgets it at scope exit instead of
/// dropping it.
///
/// Exists for one upstream bug: onnxruntime's CUDA provider reads freed memory
/// during onnxruntime's *own* at-exit teardown (pykeio/ort#609), and glibc
/// aborts on it with "corrupted double-linked list" — measured 5 runs in 10,
/// always after every read had already been written. `release_env_on_exit` calls
/// `ReleaseEnv` only once the last `Arc<Environment>` drops and every live
/// `Session` holds one, so keeping our sessions alive past `main` means the
/// faulty path never runs.
///
/// The reason this is a guard and not a `mem::forget` at the end of the happy
/// path: `run` is full of `?`, so a trailing forget is skipped on precisely the
/// error paths — where an ordinary, reportable failure would then be masked by
/// an exit-134 abort. `Drop` runs on every path.
///
/// Narrow by construction: `leak` is false unless a GPU path actually created
/// ORT sessions, our own destructors elsewhere still run, and the process is
/// exiting anyway, so the kernel reclaims the memory. Drop it once `ort` /
/// onnxruntime ship a fix.
pub(super) struct LeakIf<T> {
    inner: Option<T>,
    leak: bool,
}

impl<T> LeakIf<T> {
    pub(super) fn new(inner: T, leak: bool) -> Self {
        Self {
            inner: Some(inner),
            leak,
        }
    }
}

impl<T> std::ops::Deref for LeakIf<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.inner.as_ref().expect("present until drop")
    }
}

impl<T> Drop for LeakIf<T> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take()
            && self.leak
        {
            std::mem::forget(inner);
        }
    }
}

/// A classified read handed to its barcode's writer thread (block-copy).
struct Routed {
    read: ReadData,
    chunks: Vec<CompressedSignalChunk>,
    run_infos: Arc<Vec<RunInfoData>>,
}

/// Fingerprint parameters (WarpDemuX-compatible — the parity default).
#[derive(Clone, Copy)]
struct FpParams {
    num_segments: usize,
    window_width: usize,
    min_separation: Option<usize>,
    keep_last: Option<usize>,
}

impl Default for FpParams {
    fn default() -> Self {
        Self {
            num_segments: 111,
            window_width: 12,
            min_separation: Some(6),
            keep_last: Some(25),
        }
    }
}

/// Adapter detector — LLR (always available), CPU CNN (`cnn-detect`), or
/// batched GPU CNN (`gpu`). The fused pipeline always detects through
/// [`Detector::detect_batch`] so the GPU variant runs as one onnxruntime call
/// per block instead of per read.
enum DetectorKind {
    /// No detection at all: every head anchors its window on the read end, so
    /// nothing consumes an `adapter_end`.
    ///
    /// A variant rather than an `Option<Detector>` because "there is no
    /// boundary" is a legitimate, fully-specified configuration rather than a
    /// missing one, and because it answers the two questions every producer
    /// asks — `(0, 0)` bounds and *no* decode bound — in the same place the
    /// other variants answer them, instead of at each call site.
    None,
    Llr {
        min_adapter: usize,
        border_trim: usize,
        downscale: usize,
    },
    #[cfg(feature = "cnn-detect")]
    Cnn(Box<escapepod_demux::AdapterCnn>),
    #[cfg(feature = "gpu")]
    CnnGpu(Box<escapepod_demux::AdapterCnnGpu>),
    /// Test double: every read's inference fails with `msg`.
    #[cfg(test)]
    Failing { msg: &'static str },
}

/// `adapter_end` stamped on a read whose detector *errored*, as opposed to `0`,
/// which is the detector's genuine "no adapter / too short" answer (#445).
///
/// `usize::MAX` rather than a new field on every bounds tuple: bounds travel as
/// `(usize, usize)` through five producers, and a value no real read can reach
/// keeps those signatures. Every consumer that reads a bound must go through
/// [`is_detect_error`] first; the CRF window rules and the fingerprint heads do.
const DETECT_ERROR_END: usize = usize::MAX;

fn is_detect_error(adapter_end: usize) -> bool {
    adapter_end == DETECT_ERROR_END
}

/// Run-wide tally of detector failures, shared by every producer through the
/// one [`Detector`] they hold.
#[derive(Default)]
struct DetectHealth {
    reads: std::sync::atomic::AtomicUsize,
    errors: std::sync::atomic::AtomicUsize,
    warned: std::sync::atomic::AtomicBool,
    /// Set (strict runs only) by the first block that saw an error; read by
    /// [`DetectHealth::check`] to stop the run.
    abort: std::sync::Mutex<Option<String>>,
}

/// Error fraction of a block above which the log escalates from `warn!` to
/// `error!`.
const DETECT_ERROR_ESCALATE: f64 = 0.01;

impl DetectHealth {
    /// Account one detected block. `first` is the first error's message, if any.
    fn record_block(&self, reads: usize, errors: usize, first: Option<&str>, strict: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        self.reads.fetch_add(reads, Relaxed);
        if errors == 0 {
            return;
        }
        self.errors.fetch_add(errors, Relaxed);
        let msg = first.unwrap_or("unknown error");
        if !self.warned.swap(true, Relaxed) {
            tracing::warn!(
                "boundary detector failed on a read ({msg}); failed reads are refused as \
                 detector errors, not counted as `no adapter`"
            );
        }
        if errors as f64 > reads as f64 * DETECT_ERROR_ESCALATE {
            tracing::error!(
                "boundary detector failed on {errors} of {reads} reads in one block ({msg}); \
                 results for this run are unreliable"
            );
        }
        if strict {
            let mut slot = self.abort.lock().unwrap_or_else(|e| e.into_inner());
            slot.get_or_insert_with(|| {
                format!(
                    "--device gpu: the boundary detector failed ({msg}); {errors} of {reads} \
                     reads in the block. Aborting rather than writing them as unclassified"
                )
            });
        }
    }

    /// `Err` once a strict run has seen a detector error.
    fn check(&self) -> anyhow::Result<()> {
        match self
            .abort
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
        {
            Some(m) => Err(anyhow::anyhow!("{m}")),
            None => Ok(()),
        }
    }

    fn errors(&self) -> usize {
        self.errors.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// End-of-run summary: one `warn!` with the count when anything failed.
    fn log_summary(&self) {
        let (n, total) = (
            self.errors(),
            self.reads.load(std::sync::atomic::Ordering::Relaxed),
        );
        if n > 0 {
            tracing::warn!(
                "boundary detector errors: {n} of {total} reads were refused as detector \
                 errors (not `no adapter`); see the first warning for the cause"
            );
        }
    }
}

/// The adapter detector plus its failure accounting.
struct Detector {
    kind: DetectorKind,
    health: DetectHealth,
    /// `--device gpu`: any detector error aborts the run.
    strict: bool,
}

/// Map a CNN result to an `adapter_end`. Too-short input is the detector's
/// genuine "no adapter" answer (`0`); anything else is an error.
#[cfg(feature = "cnn-detect")]
fn end_or_error(r: Result<usize, escapepod_demux::AdapterCnnError>) -> Result<usize, String> {
    match r {
        Ok(e) => Ok(e),
        Err(escapepod_demux::AdapterCnnError::SignalTooShort { .. }) => Ok(0),
        Err(e) => Err(e.to_string()),
    }
}

/// Per-worker scratch for the LLR detect prep (normalize + downscale).
#[derive(Default)]
struct DetectScratch {
    prep: escapepod_signal::segmentation::SignalPrepScratch,
    processed: Vec<f32>,
}

impl Detector {
    fn new(kind: DetectorKind, strict: bool) -> Self {
        Self {
            kind,
            health: DetectHealth::default(),
            strict,
        }
    }

    /// Detect `(start, end)` for one read, reusing caller-owned buffers. The
    /// LLR prep otherwise allocates three full-length `f32` buffers per read,
    /// which is a real RSS spike on the long tail of the read-length
    /// distribution (medians of ~8 k samples, maxima in the millions).
    fn detect_with(
        &self,
        signal: &[i16],
        scratch: &mut DetectScratch,
    ) -> Result<(usize, usize), String> {
        Ok(match &self.kind {
            // Not the detector's "no adapter" sentinel reused: no head that
            // runs under this variant reads the value at all.
            DetectorKind::None => (0, 0),
            DetectorKind::Llr {
                min_adapter,
                border_trim,
                downscale: ds,
            } => {
                downscale_normalize_into(signal, *ds, &mut scratch.prep, &mut scratch.processed);
                let scale = if *ds > 1 { *ds } else { 1 };
                let (s, e) = detect_adapter(
                    &scratch.processed,
                    (min_adapter / scale).max(1),
                    (border_trim / scale).max(1),
                );
                (s * scale, e * scale)
            }
            #[cfg(feature = "cnn-detect")]
            DetectorKind::Cnn(cnn) => {
                let sig_f32: Vec<f32> = signal.iter().map(|&s| s as f32).collect();
                (0, end_or_error(cnn.detect_adapter_end(&sig_f32))?)
            }
            // Per-read is a degenerate single-read batch; the producers always go
            // through `detect_batch`, so this is only a correctness fallback.
            #[cfg(feature = "gpu")]
            DetectorKind::CnnGpu(gpu) => {
                let sig_f32: Vec<f32> = signal.iter().map(|&s| s as f32).collect();
                let end = match gpu.detect_adapter_end_batch(&[&sig_f32]).into_iter().next() {
                    Some(r) => end_or_error(r)?,
                    None => return Err("GPU detector returned no result".to_string()),
                };
                (0, end)
            }
            #[cfg(test)]
            DetectorKind::Failing { msg } => return Err((*msg).to_string()),
        })
    }

    /// Per-read `(start, end)` for a whole window of decoded signals (`None` =
    /// decode failed → `(0, 0)`, routed as unclassified). GPU CNN runs as one
    /// batched onnxruntime call (length-grouped); LLR and CPU CNN run per read
    /// in parallel. Bit-identical to calling [`Self::detect_with`] on each signal.
    fn detect_batch(&self, signals: &[Option<Vec<i16>>]) -> Vec<(usize, usize)> {
        self.detect_batch_traced(signals, None)
    }

    /// [`detect_batch`](Self::detect_batch), splitting the GPU-CNN path's cost
    /// into its host and device halves.
    ///
    /// Worth separating because they call for opposite fixes: host-side prep
    /// scales with threads and pipelines against the device, while the batched
    /// onnxruntime call serialises on one session mutex and contends with the
    /// encoder for the same GPU. Detect is this pipeline's bottleneck, and
    /// without this split there is no way to tell which half to attack.
    // `split` is only read by the GPU-CNN branch, so it is unused whenever that
    // branch is compiled out. Plain atomics rather than a `&GpuTrace` so this
    // signature needs no feature gate of its own.
    #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
    fn detect_batch_traced(
        &self,
        signals: &[Option<Vec<i16>>],
        split: Option<(&std::sync::atomic::AtomicU64, &std::sync::atomic::AtomicU64)>,
    ) -> Vec<(usize, usize)> {
        let results = self.detect_results(signals, split);
        let mut errors = 0usize;
        let mut first: Option<String> = None;
        let out: Vec<(usize, usize)> = results
            .into_iter()
            .map(|r| match r {
                Ok(b) => b,
                Err(e) => {
                    errors += 1;
                    first.get_or_insert(e);
                    (0, DETECT_ERROR_END)
                }
            })
            .collect();
        self.health
            .record_block(signals.len(), errors, first.as_deref(), self.strict);
        out
    }

    /// One result per signal: the bounds, or the detector's error message.
    #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
    fn detect_results(
        &self,
        signals: &[Option<Vec<i16>>],
        split: Option<(&std::sync::atomic::AtomicU64, &std::sync::atomic::AtomicU64)>,
    ) -> Vec<Result<(usize, usize), String>> {
        #[cfg(feature = "gpu")]
        if let DetectorKind::CnnGpu(gpu) = &self.kind {
            let cfg = gpu.config();
            let t_prep = std::time::Instant::now();
            let prepped: Vec<Option<escapepod_demux::PreppedWindow>> = signals
                .par_iter()
                .map(|s| {
                    s.as_ref().and_then(|v| {
                        let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
                        cfg.prep(&f)
                    })
                })
                .collect();
            if let Some((prep_ms, _)) = split {
                // Microseconds: these are read back through `GpuTrace`'s
                // accumulator, which counts them.
                prep_ms.fetch_add(
                    t_prep.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            let t_infer = std::time::Instant::now();
            let out: Vec<Result<(usize, usize), String>> = gpu
                .detect_prepped(&prepped)
                .into_iter()
                .map(|r| end_or_error(r).map(|e| (0usize, e)))
                .collect();
            if let Some((_, infer_ms)) = split {
                infer_ms.fetch_add(
                    t_infer.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            return out;
        }
        signals
            .par_iter()
            .map_init(DetectScratch::default, |scratch, s| {
                s.as_ref()
                    .map_or(Ok((0, 0)), |v| self.detect_with(v, scratch))
            })
            .collect()
    }

    /// Leading samples this detector needs decoded (`None` = the whole read),
    /// before any head's own requirement is applied — size a run with
    /// [`decode_bound`], not with this.
    ///
    /// CNN only looks at `[min_obs_adapter:max_obs_trace]`, so long reads (mRNA)
    /// can skip decompressing the rest of the signal. LLR normalizes over what
    /// it sees and scans all of it, so it is bounded too — see
    /// [`LLR_DECODE_BOUND`](super::utils::LLR_DECODE_BOUND) for the number and
    /// what an unbounded decode cost.
    fn signal_decode_bound(&self) -> Option<usize> {
        match &self.kind {
            DetectorKind::None => None,
            DetectorKind::Llr { .. } => Some(super::utils::LLR_DECODE_BOUND),
            #[cfg(feature = "cnn-detect")]
            DetectorKind::Cnn(c) => Some(c.config().max_obs_trace),
            #[cfg(feature = "gpu")]
            DetectorKind::CnnGpu(g) => Some(g.config().max_obs_trace),
            #[cfg(test)]
            DetectorKind::Failing { .. } => Some(super::utils::LLR_DECODE_BOUND),
        }
    }

    /// Whether this detector holds an onnxruntime CUDA session.
    ///
    /// Answerable in every build, unlike `matches!(self, Detector::CnnGpu(_))`,
    /// whose variant does not exist without `gpu` — which is why the
    /// `LeakIf` predicate calls this instead of pattern-matching.
    fn on_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            matches!(self.kind, DetectorKind::CnnGpu(_))
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }
}

fn barcode_label(predicted: i32) -> String {
    // `predicted` is already -1 when the SVM call was below threshold.
    if predicted >= 0 {
        format!("BC{predicted:02}")
    } else {
        UNCLASSIFIED.to_string()
    }
}

/// The set of output barcode labels (model barcodes + unclassified). Takes the
/// raw `label_mapper` so it serves both the SVM and GBM heads.
fn barcode_set(label_mapper: &HashMap<usize, i32>) -> Vec<String> {
    let mut set: Vec<String> = label_mapper
        .values()
        .filter(|&&id| id >= 0)
        .map(|&id| format!("BC{id:02}"))
        .collect();
    set.sort();
    set.dedup();
    set.push(UNCLASSIFIED.to_string());
    set
}

/// Union the pore_type / end_reason dictionaries across all input files.
fn collect_dictionaries(input: &[PathBuf]) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    use std::collections::BTreeSet;
    let mut pores: BTreeSet<String> = BTreeSet::new();
    let mut ends: BTreeSet<String> = BTreeSet::new();
    for path in input {
        let (p, e) = Reader::open(path)?.reads_dictionaries()?;
        pores.extend(p);
        ends.extend(e);
    }
    Ok((pores.into_iter().collect(), ends.into_iter().collect()))
}

/// Channels to the per-barcode writer threads. Cloneable senders are `Sync`,
/// so producers on any thread can route concurrently.
type Routers = HashMap<String, SyncSender<Routed>>;

/// What a head decided about one read.
///
/// One type rather than a widening tuple: every head produces a barcode and a
/// confidence, and the CRF head under `--ref-scores` also produces what the
/// lattice thought, which has to reach the classifications writer through the
/// same channel.
struct Call {
    barcode: String,
    confidence: f64,
    crf: Option<CrfRowScores>,
}

impl Call {
    /// A read no head could place.
    fn unclassified() -> Self {
        Self {
            barcode: UNCLASSIFIED.to_string(),
            confidence: 0.0,
            crf: None,
        }
    }

    /// A call from a head that has no lattice to consult — the two fingerprint
    /// heads, and the CRF head without `--ref-scores`.
    fn scoreless(barcode: String, confidence: f64) -> Self {
        Self {
            barcode,
            confidence,
            crf: None,
        }
    }
}

/// The lattice's opinion of one read, as it reaches the classifications CSV.
///
/// `Copy` and reference *indices* rather than names: this crosses a channel
/// once per read, and at a million reads a per-read `String` for a name the
/// writer can look up is pure allocator traffic.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "crf-decode"), allow(dead_code))]
struct CrfRowScores {
    /// `log P(called barcode | signal)`.
    logp: f32,
    /// The called barcode's log-odds in nats against its best alternative;
    /// `None` with a single reference. Negative when the lattice prefers
    /// something else.
    margin: Option<f32>,
    /// Index of the reference the lattice itself prefers.
    best: u32,
    /// Mean per-timestep log-posterior of the decoded path.
    mean_logpost: f32,
}

/// One read's calls: one per axis, in head order.
///
/// `One` is not a degenerate `Many`. A single-model run is the common one and
/// emits a row per read, so the `Vec` would be a heap allocation per read for
/// a single element — on top of the `String` each [`Call`] already carries.
/// Splitting the case keeps that path allocating exactly what it did before
/// multiple axes existed.
enum Calls {
    One(Call),
    Many(Vec<Call>),
}

impl Calls {
    /// The call that decides POD5 routing, i.e. the first axis.
    ///
    /// `Option` rather than an index, because only a single-axis run has POD5
    /// writers at all (`-d` is refused with several models), so every caller
    /// that needs this is one that has a `One` — and the alternative is an
    /// indexing panic guarded by an invariant stated somewhere else.
    fn primary(&self) -> Option<&Call> {
        match self {
            Calls::One(c) => Some(c),
            Calls::Many(v) => v.first(),
        }
    }

    /// Every axis's call, in head order.
    fn iter(&self) -> std::slice::Iter<'_, Call> {
        match self {
            Calls::One(c) => std::slice::from_ref(c).iter(),
            Calls::Many(v) => v.iter(),
        }
    }
}

/// One classified read on its way to the classifications CSV and the
/// `--annotate` sidecar.
struct ClassRow {
    read_id: Uuid,
    calls: Calls,
    /// The boundary detector's `adapter_end` for this read, so the CSV can say
    /// which window rule a refused read fell under without a second `detect`
    /// pass. 0 where no detector ran (a read-end-only run), and the writer
    /// then omits the column rather than print a number that means nothing.
    adapter_end: usize,
}

/// The classifications channel. Named because it appears in eight producer
/// signatures and widening it once should not mean editing all of them.
type ClassTx = SyncSender<ClassRow>;

/// Route one classified read to its barcode writer + (optionally) the
/// classifications CSV.
fn route(
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    read: ReadData,
    calls: Calls,
    adapter_end: usize,
    chunks: Vec<CompressedSignalChunk>,
    run_infos: Arc<Vec<RunInfoData>>,
) {
    // Resolve the POD5 destination before the row is moved into the channel.
    // Empty `routers` on sidecar-only runs (--annotate without -d), and on
    // every multi-axis run: no POD5 leg, so nothing to resolve.
    let router = calls.primary().and_then(|c| {
        routers
            .get(&c.barcode)
            .or_else(|| routers.get(UNCLASSIFIED))
    });
    if let Some(ctx) = class_tx {
        let _ = ctx.send(ClassRow {
            read_id: read.read_id,
            calls,
            adapter_end,
        });
    }
    if let Some(tx) = router {
        let _ = tx.send(Routed {
            read,
            chunks,
            run_infos,
        });
    }
}

/// Which classifier head the fused pipeline drives.
///
/// The two fingerprint heads (DTW-SVM, with an optional GPU DTW path, and the
/// CPU-only GBM tree walk) share everything up to classify: detect, then a
/// fingerprint of the adapter region, then a model that maps features to a
/// class index.
///
/// The CRF head is a different shape. It does not fingerprint at all — it
/// basecalls the barcode out of the raw pA window `[adapter_end - chunk,
/// adapter_end]` and matches the decoded sequence to a reference set by edit
/// distance. So its barcode set comes from the reference CSV rather than a
/// `label_mapper`, and its confidence is an edit-distance margin rather than a
/// probability.
enum ClassifyModel {
    Svm(DtwSvmModel),
    Gbm(GbmModel),
    #[cfg(feature = "crf-decode")]
    Crf(Box<CrfHead>),
}

/// The CTC-CRF head: encoder bundle plus the references its decodes are matched
/// against.
#[cfg(feature = "crf-decode")]
struct CrfHead {
    encoder: CrfEncoderAny,
    refs: BarcodeRefs,
    min_margin: u32,
    /// The constrained lattices for `refs`, under `--ref-scores`. Built once
    /// per run: the structure depends on the panel and the model geometry, not
    /// on a read.
    chains: Option<RefChains>,
    min_crf_margin: Option<f32>,
    min_crf_prob: Option<f32>,
    /// Why this head's reads went `unclassified`, for the run summary.
    refusals: Refusals,
}

/// Why a CRF head's reads ended up `unclassified`, tallied across the run.
///
/// Six things look identical in the summary — a confidence-0 `unclassified`
/// row — and only one of them is a classifier decision. The rest are window
/// rules (`boundary.margin`, `boundary.clamp_max_shift`, the detector's
/// sentinel, read length) whose counts are exactly what decides whether a
/// bundle's declared values are worth changing; until they were counted here,
/// answering that meant a second `detect` pass and a join by hand (#323).
///
/// Atomics because the producers hold `&CrfHead` across rayon workers and the
/// GPU pool's threads; the counts are read once, after every producer has
/// returned.
#[cfg(feature = "crf-decode")]
#[derive(Default)]
struct Refusals {
    /// Indexed by [`WindowRefusal::index`].
    window: [std::sync::atomic::AtomicUsize; 5],
    /// No signal could be decoded for the read.
    no_signal: std::sync::atomic::AtomicUsize,
    /// The boundary detector errored on the read (#445). Not `NoAdapter`: that
    /// is the detector's answer, this is its failure.
    detector_error: std::sync::atomic::AtomicUsize,
    /// The encoder failed on the read (warned per read as it happened).
    encoder: std::sync::atomic::AtomicUsize,
    /// The decoded sequence matched no reference at all.
    no_match: std::sync::atomic::AtomicUsize,
    /// A gate rejected the call: `--min-margin`, `--min-crf-margin` or
    /// `--min-crf-prob`.
    gated: std::sync::atomic::AtomicUsize,
}

#[cfg(feature = "crf-decode")]
impl Refusals {
    fn window(&self, why: WindowRefusal) {
        Self::bump(&self.window[why.index()]);
    }

    fn bump(counter: &std::sync::atomic::AtomicUsize) {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// `(reason, count)` for every reason that refused at least one read, in
    /// report order: the window rules first, then everything downstream.
    fn report(&self) -> Vec<(String, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut out: Vec<(String, usize)> = WindowRefusal::ALL
            .iter()
            .map(|&why| {
                (
                    why.label().to_string(),
                    self.window[why.index()].load(Relaxed),
                )
            })
            .collect();
        out.push((
            "no signal decoded".to_string(),
            self.no_signal.load(Relaxed),
        ));
        out.push((
            "boundary detector error".to_string(),
            self.detector_error.load(Relaxed),
        ));
        out.push(("encoder error".to_string(), self.encoder.load(Relaxed)));
        out.push((
            "decoded sequence matched no reference".to_string(),
            self.no_match.load(Relaxed),
        ));
        out.push((
            "gated (--min-margin / --min-crf-margin / --min-crf-prob)".to_string(),
            self.gated.load(Relaxed),
        ));
        out.retain(|(_, n)| *n > 0);
        out
    }
}

/// Where CRF encoder inference runs. The lattice decode is on the CPU either
/// way — see `escapepod_demux::crf::encoder_gpu` for why.
///
/// The two variants drive genuinely different producers rather than hiding
/// behind one `basecall` method: tract has no efficient batched LSTM, so the CPU
/// path interleaves prep/encode/match per read inside one rayon pass, while the
/// GPU path has to accumulate a batch before it can submit anything. Collapsing
/// them into a common batched interface would force the CPU path to materialise
/// a whole block of 3000-sample windows it has no use for.
#[cfg(feature = "crf-decode")]
enum CrfEncoderAny {
    Cpu(Box<CrfEncoder>),
    #[cfg(feature = "gpu")]
    Gpu(Box<CrfEncoderGpu>),
}

#[cfg(feature = "crf-decode")]
impl CrfEncoderAny {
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

    fn ref_chains(&self, seqs: &[&[u8]]) -> Result<RefChains, CrfError> {
        match self {
            Self::Cpu(e) => e.ref_chains(seqs),
            #[cfg(feature = "gpu")]
            Self::Gpu(e) => e.ref_chains(seqs),
        }
    }
}

impl ClassifyModel {
    /// The set of output barcode labels, before `unclassified` is added.
    ///
    /// The fingerprint heads name barcodes positionally from the model's
    /// `label_mapper` (`BC00`, `BC01`, ...); the CRF head uses the reference
    /// names, so its output files are `barcode_nbc01.pod5` rather than
    /// `barcode_BC00.pod5`.
    fn barcode_names(&self) -> Vec<String> {
        match self {
            ClassifyModel::Svm(m) => barcode_set(&m.label_mapper),
            ClassifyModel::Gbm(m) => barcode_set(&m.label_mapper),
            #[cfg(feature = "crf-decode")]
            ClassifyModel::Crf(h) => {
                // Reference order is the CSV's, but every label here becomes a
                // router key and an output file, so a duplicate name (or one
                // literally called `unclassified`) would leave a writer thread
                // with no sender. Dedup rather than trusting the CSV.
                let mut v: Vec<String> = Vec::with_capacity(h.refs.len() + 1);
                for n in h.refs.names() {
                    if n != UNCLASSIFIED && !v.iter().any(|s| s == n) {
                        v.push(n.clone());
                    }
                }
                v.push(UNCLASSIFIED.to_string());
                v
            }
        }
    }

    /// Whether this head's window is placed by a boundary detector.
    ///
    /// Only a CRF bundle can say no, and only by anchoring on the read end.
    /// The fingerprint heads take the adapter region itself, so for them the
    /// question does not arise.
    fn needs_boundary(&self) -> bool {
        match self {
            ClassifyModel::Svm(_) | ClassifyModel::Gbm(_) => true,
            #[cfg(feature = "crf-decode")]
            ClassifyModel::Crf(h) => h.encoder.metadata().needs_boundary(),
        }
    }

    /// Whether this head needs each read decoded to its last sample. See
    /// [`decode_bound`] for why this overrides the detector's own bound rather
    /// than combining with it.
    fn needs_full_read(&self) -> bool {
        match self {
            ClassifyModel::Svm(_) | ClassifyModel::Gbm(_) => false,
            #[cfg(feature = "crf-decode")]
            ClassifyModel::Crf(h) => h.encoder.metadata().needs_full_read(),
        }
    }
}

/// One `--model [NAME=]PATH` as given on the command line.
///
/// `name` is the axis's output column, not the model's identity: the bundle
/// cannot know whether the operator calls this axis `ldx`, `index3p` or
/// `plate`, and the same bundle can serve different axes in different runs. So
/// it is required as soon as there is more than one model and there is a real
/// choice to make, and defaults to `barcode` when there is only one — which is
/// what every single-model run wrote before this existed.
#[derive(Debug, Clone)]
struct ModelSpec {
    name: Option<String>,
    path: PathBuf,
}

impl ModelSpec {
    /// Split `NAME=PATH`, preferring an interpretation that names something
    /// that actually exists.
    ///
    /// A path may legitimately contain `=`, so the split cannot be purely
    /// syntactic. Asking the filesystem first makes it decidable: if the whole
    /// argument names something on disk it is a bare path, and only otherwise
    /// is the text before the first `=` read as a name. A typo'd `NAME=PATH`
    /// then still parses as a name plus a missing path, and is reported as
    /// that rather than as one absent file with an `=` in its name.
    fn parse(arg: &str) -> Self {
        let whole = PathBuf::from(arg);
        if whole.exists() {
            return Self {
                name: None,
                path: whole,
            };
        }
        match arg.split_once('=') {
            Some((name, path)) if !name.is_empty() => Self {
                name: Some(name.to_string()),
                path: PathBuf::from(path),
            },
            _ => Self {
                name: None,
                path: whole,
            },
        }
    }
}

/// One loaded barcode axis: a classifier plus the column its calls go to.
struct Head {
    /// Sidecar annotation column and classifications-CSV column for this axis.
    name: String,
    model: ClassifyModel,
    /// The bundle directory a CRF head came from; `None` for the fingerprint
    /// heads. The GPU encoder pool loads its extra sessions from the same
    /// directory, so it has to outlive the load — and only that pool reads it,
    /// which is why a CPU-only build has no use for it.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    bundle_dir: Option<PathBuf>,
}

/// The output column for each `--model`, or why the set is not usable.
///
/// One model keeps the historical default of `barcode`, so every existing
/// invocation and everything reading its sidecar is untouched. Several models
/// must each be named, because there is no defensible way to invent two: the
/// bundle id (`barcode_crf_ldx32_rna004`) is the model's identity rather than
/// the axis's, and guessing from the directory name would make the column
/// depend on where the bundle happens to be unpacked.
fn resolve_head_names(specs: &[ModelSpec]) -> anyhow::Result<Vec<String>> {
    let mut names: Vec<String> = Vec::with_capacity(specs.len());
    for spec in specs {
        let name = match (&spec.name, specs.len()) {
            (Some(n), _) => n.clone(),
            (None, 1) => "barcode".to_string(),
            (None, _) => anyhow::bail!(
                "--model {} needs a name when several models are given: write it as \
                 NAME=PATH (e.g. `--model ldx={}`). NAME becomes the sidecar column this \
                 axis is recorded in, and `escpod sidecar annotate --design` keys a samplesheet \
                 on those column names.",
                spec.path.display(),
                spec.path.display(),
            ),
        };
        // Reserved by the sidecar schema itself.
        if matches!(name.as_str(), "read_id" | "batch_idx" | "row_idx") {
            anyhow::bail!("`{name}` is a reserved sidecar column name; pick another");
        }
        if name == UNCLASSIFIED {
            anyhow::bail!(
                "`{UNCLASSIFIED}` names the sentinel written for a read no model could \
                 place, so it cannot also name an axis"
            );
        }
        if names.contains(&name) {
            anyhow::bail!("two models are both named `{name}`; each axis needs its own column");
        }
        names.push(name);
    }
    Ok(names)
}

/// Is this `--model` a CTC-CRF encoder bundle rather than a classifier JSON?
///
/// A bundle is a directory holding `metadata.json`, or that `metadata.json`
/// itself. Sniff the `format` key rather than trusting the extension, so a
/// stray `.json` cannot be mistaken for either kind: the CRF sidecar declares
/// `"format": "escapepod-crf-encoder/N"`, which no classifier JSON carries.
#[cfg(feature = "crf-decode")]
pub(super) fn crf_bundle_dir(path: &Path) -> Option<PathBuf> {
    let (dir, meta) = if path.is_dir() {
        (path.to_path_buf(), path.join("metadata.json"))
    } else if path.file_name().is_some_and(|n| n == "metadata.json") {
        (path.parent()?.to_path_buf(), path.to_path_buf())
    } else {
        return None;
    };
    let text = std::fs::read_to_string(&meta).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json.get("format")?
        .as_str()?
        .starts_with("escapepod-crf-encoder/")
        .then_some(dir)
}

pub fn run(mut args: RunArgs) -> anyhow::Result<()> {
    use crate::commands::profile::PhaseTimer;
    let mut timer = PhaseTimer::new();
    timer.phase("Fused demux");
    let profile = args.profile;

    // Validate the fused-pipeline args here (not via clap `required`) so the
    // advanced subcommands aren't forced to supply them.
    let specs: Vec<ModelSpec> = args.model.iter().map(|m| ModelSpec::parse(m)).collect();
    if specs.is_empty() {
        anyhow::bail!("--model <FILE|DIR> is required");
    }
    // `--info` describes the models and exits: no input, no output dir, no POD5
    // touched. Checked before the input/output validation below so you can
    // interrogate a model without inventing arguments for a run you are not
    // making.
    if args.info {
        for (i, spec) in specs.iter().enumerate() {
            if i > 0 {
                println!();
            }
            super::info::run(&spec.path)?;
        }
        return Ok(());
    }
    // Names and their uniqueness are settled before anything is opened:
    // loading two ONNX graphs only to reject the command line wastes ~10 s and,
    // on a GPU build, a CUDA context.
    let names = resolve_head_names(&specs)?;
    if specs.len() > 1 && args.output_dir.is_some() {
        anyhow::bail!(
            "-d/--output-dir writes one POD5 per barcode, which is single-axis, but {} \
             models were given ({}). Use --annotate (and/or --classifications) to record \
             every axis, then split on whichever one you want:\n    \
             escpod demux split <in.pod5> --sidecar --annotation {}",
            specs.len(),
            names.join(", "),
            names[0],
        );
    }
    if specs.len() > 1 {
        // Checked before anything is opened. `crf_bundle_dir` reads one small
        // JSON, where discovering this inside the load loop means paying a full
        // ONNX load and a boundary-model resolution for the heads before the
        // offending one — ~10 s spent to reject a command line.
        #[cfg(feature = "crf-decode")]
        for (spec, name) in specs.iter().zip(&names) {
            if crf_bundle_dir(&spec.path).is_none() {
                anyhow::bail!(
                    "`{name}` ({}) is not a CTC-CRF bundle. Only CRF bundles can be \
                     combined in one run: the fingerprint heads do not declare their own \
                     segmentation geometry — it is a compiled-in default shared by every \
                     such model — so a second one would silently be fingerprinted with \
                     the first one's parameters. Run those models separately.",
                    spec.path.display(),
                );
            }
        }
        #[cfg(not(feature = "crf-decode"))]
        anyhow::bail!(
            "several models need CTC-CRF bundles, which this build does not support \
             (rebuild with `--features crf-decode`)"
        );
    }
    // Which heads the two window-rule overrides reach, settled before any
    // encoder is built: it is one small JSON parse per bundle here, where
    // learning it inside the load loop costs an ONNX load per head before the
    // offending one — and, on a GPU build, an ORT session torn down on the
    // error path (pykeio/ort#609).
    #[cfg(feature = "crf-decode")]
    let window_flags = WindowFlagScope::plan(&args, &specs, &names)?;
    if args.input.is_empty() {
        anyhow::bail!("no input POD5 file(s) given");
    }
    // Which arguments were *directories*, captured before expansion flattens
    // them away. With --annotate each one also gets a collection sidecar
    // covering every POD5 beneath it — the answer to a fifty-file run leaving
    // fifty sidecars behind when the barcodes in them are one result.
    let input_dirs: Vec<PathBuf> = args.input.iter().filter(|p| p.is_dir()).cloned().collect();
    // Expand directories and reject paths that do not exist, the same way the
    // advanced subcommands do (see `super::run`). Deliberately after `--info`,
    // which describes a model and is given no POD5 at all.
    args.input = crate::util::collect_pod5_inputs(&args.input)?;
    // Resolved once, before anything is loaded, so every stage below asks the
    // same question of the same answer.
    let device = args.device.resolve();
    let output_dir = match args.output_dir.clone() {
        Some(dir) => Some(dir),
        None if args.annotate => None, // sidecar-only: no split outputs
        None => anyhow::bail!(
            "-d/--output-dir <DIR> is required (or --annotate for sidecar-only demux)"
        ),
    };

    // Whether any head put its encoder on the device. `LeakIf` below needs to
    // know whether an ORT session exists anywhere in the process — a property
    // of the process, not of one head — so it is accumulated across the loop
    // rather than returned from it.
    #[cfg_attr(not(feature = "crf-decode"), allow(unused_mut, unused_variables))]
    let mut crf_encoder_on_gpu = false;
    let mut heads: Vec<Head> = Vec::with_capacity(specs.len());
    // The detector pin, and which axis staked it. Detection runs once per block
    // and its answer goes to every head, so the heads that use one have to
    // agree; the name is kept to say *who* disagreed.
    let mut shared_pin: Option<(String, BoundaryPin)> = None;

    for (spec, head_name) in specs.iter().zip(&names) {
        let model_path = &spec.path;
        if specs.len() > 1 {
            info!(
                "{} {} <- {}",
                style::label("Axis:"),
                style::value(head_name),
                style::path(model_path.display())
            );
        }
        // Three heads: DTW-SVM (with an optional GPU DTW path), the native GBM
        // tree ensemble (CPU-only), and the CTC-CRF basecaller. A CRF bundle is
        // a directory, so check for that before trying to parse `--model` as
        // JSON. Only the legacy reference-bank WarpDemux JSON is rejected here.
        #[cfg(feature = "crf-decode")]
        let crf_dir = crf_bundle_dir(model_path);
        #[cfg(not(feature = "crf-decode"))]
        let crf_dir: Option<PathBuf> = None;
        // Kept because a pinned boundary model's ONNX path is relative to the
        // bundle directory, and `crf_dir` is consumed building the head below.
        #[cfg(feature = "crf-decode")]
        let crf_dir_for_pin = crf_dir.clone();

        let model = match crf_dir {
            #[cfg(feature = "crf-decode")]
            Some(dir) => {
                // The encoder is ~91% of this head's CPU cost, which is why `auto`
                // sends it to the device; the lattice decode's own placement is the
                // encoder's business. The session's own intra-op pool is fixed at one
                // non-spinning thread inside the loader — it used to take `--threads`,
                // which multiplied by the worker count and starved the prep feeding it.
                // Per head, then folded in: `crf_encoder_on_gpu` answers "does any
                // ORT session exist in this process", which is what the `LeakIf`
                // below needs, while the placement of *this* encoder is what the
                // loader below needs. With one head the two coincide, which is why
                // they used to be one variable.
                //
                // Reported for the first head only: the answer is the same for
                // every head in a run, and repeating it once per axis says
                // nothing new.
                let this_on_gpu = if heads.is_empty() {
                    crate::device::place_and_report(device, crate::device::Stage::CrfEncoder)?
                        .is_gpu()
                } else {
                    crate::device::place(device, crate::device::Stage::CrfEncoder)?.is_gpu()
                };
                crf_encoder_on_gpu |= this_on_gpu;
                #[cfg(feature = "gpu")]
                let encoder = if this_on_gpu {
                    // Must match `produce_gpu_crf`'s placement: this instance becomes
                    // worker 0, so it has to land on the first *encoder* device —
                    // GPU 0, which detection also shares.
                    let enc_device = crf_encoder_devices(
                        escapepod_demux::crf::lattice_gpu::visible_device_count()
                            .unwrap_or(1)
                            .max(1),
                    )[0];
                    let enc = CrfEncoderGpu::load_bundle_on_device(&dir, enc_device)?;
                    // `--device gpu` demanded the device, so a parity failure
                    // (#448) stops the run; under `auto` it is logged only.
                    enc.set_parity_strict(device == crate::device::Device::Gpu);
                    if enc.gpu_decode_active() {
                        info!(
                            "{} GPU (onnxruntime CUDA), lattice decode GPU (batched), \
                         scores {}",
                            style::label("CRF encoder:"),
                            if enc.zero_copy_active() {
                                "decoded in place on the device"
                            } else {
                                "round-tripped through host memory"
                            }
                        );
                        // Zero-copy is *requested* from a cudarc probe, which proves
                        // only that the CUDA driver works — not that onnxruntime
                        // registered its CUDA EP. When the load-time probe finds the
                        // encoder output on the host, the run stays correct but the
                        // line above overstates it, so say what happened. Most often
                        // this means ORT_DYLIB_PATH points at a CPU-only build.
                        if let Some(why) = enc.zero_copy_fallback_reason() {
                            tracing::warn!(
                                "Zero-copy scores unavailable, using the copying path \
                             (same results, slower): {why}"
                            );
                        }
                    } else {
                        // The decode is the larger half of this path's host cost, so
                        // running it on the CPU is a ~3x end-to-end difference. Say
                        // so rather than letting the run look fully accelerated.
                        tracing::warn!(
                            "CRF lattice decode fell back to the CPU ({}); the encoder is \
                         still on the GPU, but expect roughly 3x the wall time.",
                            enc.decode_fallback_reason().unwrap_or("reason unavailable")
                        );
                    }
                    CrfEncoderAny::Gpu(Box::new(enc))
                } else {
                    CrfEncoderAny::Cpu(Box::new(CrfEncoder::load_bundle(&dir)?))
                };
                #[cfg(not(feature = "gpu"))]
                let encoder = {
                    // Unreachable — placement returns CPU under `auto` and errors
                    // under `--device gpu` when `gpu` is absent — but read, so
                    // the binding is live in this build too.
                    debug_assert!(!this_on_gpu);
                    CrfEncoderAny::Cpu(Box::new(CrfEncoder::load_bundle(&dir)?))
                };
                #[allow(unused_mut)]
                let mut encoder = encoder;
                // Both knobs describe how far a window may sit from a *detector's*
                // adapter_end. Which heads can take them was settled before the
                // loop (`WindowFlagScope`); a read-end head skips them here and
                // was named as doing so.
                let takes_window_flags = window_flags.applies_to(head_name);
                let axis = if specs.len() > 1 {
                    format!("{head_name}: ")
                } else {
                    String::new()
                };
                if let Some(margin) = args.boundary_margin.filter(|_| takes_window_flags) {
                    let was = encoder.metadata().min_adapter_end();
                    encoder.set_boundary_margin(margin);
                    info!(
                        "{} {axis}adapter_end >= {} (was {}); reads between the two decode \
                         instead of routing to unclassified",
                        style::label("Boundary margin:"),
                        style::count(encoder.metadata().min_adapter_end()),
                        style::count(was),
                    );
                }
                if let Some(shift) = args.clamp_max_shift.filter(|_| takes_window_flags) {
                    encoder.set_clamp_max_shift(shift);
                }
                let shift = encoder.metadata().clamp_max_shift();
                if shift > 0 {
                    info!(
                        "{} {axis}reads with adapter_end down to {} decode from [0, {}], \
                         sliding up to {} samples past the adapter",
                        style::label("Window clamp:"),
                        style::count(encoder.metadata().signal.chunk.saturating_sub(shift)),
                        style::count(encoder.metadata().signal.chunk),
                        style::count(shift),
                    );
                }
                // References come from the bundle unless the caller overrides them.
                // Carrying them in the bundle is what makes the plain
                // `--model <bundle> -d out/` form work, and it fixes the
                // emitted-vs-target trimming once at export instead of at every
                // call site (escapepod-models#36).
                let refs = match (&args.barcodes, &encoder.metadata().barcodes) {
                    (Some(csv), _) => {
                        let r = BarcodeRefs::from_csv(csv)?;
                        if encoder.metadata().barcodes.is_some() {
                            info!(
                                "{} overriding the {} references in the bundle",
                                style::label("Barcodes:"),
                                style::count(encoder.metadata().barcodes.as_ref().unwrap().len())
                            );
                        }
                        r
                    }
                    (None, Some(entries)) => BarcodeRefs::from_pairs(
                        entries.iter().map(|e| (e.name.clone(), e.sequence.clone())),
                    )?,
                    (None, None) => anyhow::bail!(
                        "this CTC-CRF bundle carries no barcode references, so --barcodes \
                     <FILE> is required. The CRF emits sequence rather than a class \
                     index and has to be told what to match it against — and those must \
                     be the sequences the model EMITS (target[state_len:]), not the \
                     full-length training targets."
                    ),
                };
                info!(
                    "{} {} references, minimum pairwise edit distance {}",
                    style::label("Barcodes:"),
                    style::count(refs.len()),
                    refs.min_pairwise_distance()
                        .map_or_else(|| "n/a".to_string(), |d| d.to_string()),
                );
                // A gate implies the scores it gates on, rather than erroring: the
                // flags are not independent choices, and `--min-crf-margin` alone
                // silently doing nothing would be the worse failure.
                let want_scores =
                    args.ref_scores || args.min_crf_margin.is_some() || args.min_crf_prob.is_some();
                let chains = want_scores
                    .then(|| encoder.ref_chains(&refs.sequences()))
                    .transpose()?;
                if let Some(c) = &chains {
                    info!(
                        "{} {} references over {} shared lattice cells",
                        style::label("Lattice scoring:"),
                        style::count(c.len()),
                        style::count(c.cells()),
                    );
                }
                ClassifyModel::Crf(Box::new(CrfHead {
                    encoder,
                    refs,
                    min_margin: args.min_margin,
                    chains,
                    min_crf_margin: args.min_crf_margin,
                    min_crf_prob: args.min_crf_prob,
                    refusals: Refusals::default(),
                }))
            }
            #[cfg(not(feature = "crf-decode"))]
            Some(_) => unreachable!("crf_dir is always None without the crf-decode feature"),
            None => match load_any_model(model_path)? {
                AnyModel::Svm(m) => ClassifyModel::Svm(m),
                AnyModel::Gbm(m) => ClassifyModel::Gbm(m),
                AnyModel::WarpDemux(_) => anyhow::bail!(
                    "`demux` needs an SVM, GBM or CTC-CRF model (DtwSvmModel / converted \
                 WarpDemuX / native GBM / CRF bundle directory). The reference-bank path \
                 is only on `demux classify --reference`."
                ),
            },
        };
        // A CRF bundle may pin the boundary detector it was trained against; the
        // ONNX path in the sidecar is relative to the bundle directory, and the
        // sidecar may declare the input tensor that detector consumes and the
        // sha256 of the weights it shipped (#187).
        #[cfg(feature = "crf-decode")]
        let boundary_pin = match (&model, &crf_dir_for_pin) {
            (ClassifyModel::Crf(h), Some(dir)) => h.encoder.metadata().boundary.as_ref().map(|b| {
                if let Some(id) = &b.model_id {
                    info!(
                        "{} {} (pinned by the model bundle)",
                        style::label("Boundary model:"),
                        style::value(id)
                    );
                }
                BoundaryPin {
                    method: b.method.clone(),
                    onnx: b.onnx.as_ref().map(|o| dir.join(o)),
                    input: b.input,
                    sha256: b.sha256.clone(),
                }
            }),
            _ => None,
        };
        #[cfg(not(feature = "crf-decode"))]
        let boundary_pin: Option<BoundaryPin> = None;

        if specs.len() > 1 && !matches!(model, ClassifyModel::Crf(_)) {
            anyhow::bail!(
                "`{head_name}` ({}) is not a CTC-CRF bundle. Only CRF bundles can be \
                 combined in one run: the fingerprint heads do not declare their own \
                 segmentation geometry — it is a compiled-in default shared by every such \
                 model — so a second one would silently be fingerprinted with the first \
                 one's parameters. Run those models separately.",
                model_path.display(),
            );
        }
        // Two bundles pinning different weights, a different `method` or a
        // different input geometry do not merely prefer different detectors:
        // each implies a different `adapter_end` and a different amount of
        // signal decoded per read, so no single pass serves both. Running one
        // head against the other's detector is the silent 17.2-point failure
        // escapepod-models#16 measured, so refuse instead.
        if let Some(p) = boundary_pin {
            match &shared_pin {
                Some((owner, existing)) if !existing.agrees_with(&p) => anyhow::bail!(
                    "`{owner}` and `{head_name}` pin different boundary detectors, and the \
                     fused pipeline detects once per block for every axis. A different \
                     detector means a different adapter_end and a different amount of \
                     signal decoded per read, so no single pass serves both. Run them \
                     separately."
                ),
                Some(_) => {}
                None => shared_pin = Some((head_name.clone(), p)),
            }
        }
        #[cfg(feature = "crf-decode")]
        let bundle_dir = crf_dir_for_pin;
        #[cfg(not(feature = "crf-decode"))]
        let bundle_dir: Option<PathBuf> = None;
        heads.push(Head {
            name: head_name.clone(),
            model,
            bundle_dir,
        });
    }

    // Every head shares one detector, and a head anchored on the read end wants
    // none — so a run needs one only if some head places its window with it.
    let needs_boundary = heads.iter().any(|h| h.model.needs_boundary());
    let needs_full_read = heads.iter().any(|h| h.model.needs_full_read());
    let detector = build_detector(&args, shared_pin.map(|(_, p)| p), device, needs_boundary)?;

    // Neutralise onnxruntime's at-exit CUDA teardown *here*, at construction,
    // rather than at the end of a successful run.
    //
    // The bug this dodges is upstream (pykeio/ort#609): onnxruntime's CUDA
    // provider reads freed memory inside onnxruntime's own `.fini_array`
    // teardown, and glibc aborts on it with "corrupted double-linked list" —
    // measured 5 runs in 10, always *after* every read was written. The
    // mechanism is that `release_env_on_exit` calls `ReleaseEnv` only when the
    // last `Arc<Environment>` drops, and every live `Session` holds one, so
    // keeping ours alive means the faulty path never runs.
    //
    // A drop guard rather than a `mem::forget` at the end of `run`, because this
    // function is full of `?`. A trailing forget is skipped on exactly the error
    // paths — a bad POD5 batch, ENOSPC on an output shard, a writer panic — so a
    // run that failed for an ordinary, reportable reason would abort at exit
    // with 134 and bury its own diagnosis under a glibc message. That is the
    // case that most needs a readable error, and it was the one case the
    // mitigation missed. `LeakIf` fires on every path, and only when a GPU path
    // actually built ORT sessions.
    //
    // Scoped to the paths that actually build an ORT session: GPU CNN detection
    // and the GPU CRF encoder. The GPU DTW path is cudarc/NVRTC and has no
    // onnxruntime environment to keep alive, so it does not qualify — the old
    // `args.gpu` predicate leaked on its behalf for nothing.
    let leak_ort = detector.on_gpu() || crf_encoder_on_gpu;
    let heads = LeakIf::new(heads, leak_ort);
    let detector = LeakIf::new(detector, leak_ort);

    // Classify-head placement, decided here rather than inside the dispatch far
    // below, because a `--device gpu` failure has to surface before any writer
    // thread is spawned: a `?` down there would leave them detached.
    //
    // The CRF head is absent on purpose. Its encoder was placed when it was
    // loaded — an ORT session cannot be moved to another device after the fact —
    // so the dispatch reads that decision off the `CrfEncoderAny` variant and
    // this only echoes it.
    //
    // Only the single-head arms can place anything here: a multi-head run is
    // CRF-only (refused above otherwise), and every CRF encoder was already
    // placed at load.
    let classify_on_gpu = match &heads[0].model {
        ClassifyModel::Svm(_) => {
            crate::device::place_and_report(device, crate::device::Stage::Dtw)?.is_gpu()
        }
        ClassifyModel::Gbm(_) => {
            crate::device::note_cpu_only(
                device,
                "GBM classification",
                "the tree walk is CPU-only and expected to stay that way — a 32-core \
                 CPU pool beats a single GPU stream on it by roughly 20x. Adapter \
                 detection with `--method cnn` still runs on the device.",
            );
            false
        }
        #[cfg(feature = "crf-decode")]
        ClassifyModel::Crf(_) => crf_encoder_on_gpu,
    };

    let fp = FpParams::default();

    if let Some(dir) = &output_dir {
        std::fs::create_dir_all(dir)?;
    }

    info!("{} fused streaming demux", style::action("Running"));
    info!(
        "{} {} POD5 file(s)",
        style::label("Input:"),
        style::count(args.input.len())
    );
    for (spec, name) in specs.iter().zip(&names) {
        if specs.len() == 1 {
            info!(
                "{} {}",
                style::label("Model:"),
                style::path(spec.path.display())
            );
        } else {
            info!(
                "{} {} -> column {}",
                style::label("Model:"),
                style::path(spec.path.display()),
                style::value(name)
            );
        }
    }
    match &output_dir {
        Some(dir) => info!("{} {}", style::label("Output:"), style::path(dir.display())),
        None => info!(
            "{} .p5s sidecar annotations only (no split files)",
            style::label("Output:")
        ),
    }

    let total = super::utils::total_read_count(&args.input);
    let pb = create_progress_bar(total as u64, "Demuxing")?;

    // Pre-declare the output dictionaries (pore_type / end_reason) so each
    // block-copy writer has a fixed dictionary across all batches — Arrow IPC
    // forbids the dictionary changing between batches. Read straight from the
    // source files' Arrow dictionaries (O(dict), not O(reads)).
    let (pore_types, end_reasons) = collect_dictionaries(&args.input)?;
    let predefined = PredefinedDictionaries {
        pore_types: Some(pore_types),
        end_reasons: Some(end_reasons),
        run_infos: None,
    };

    // ---- Stage C: one writer thread per barcode (sharded) ----
    //
    // Channel depth is budgeted across barcodes rather than fixed per barcode.
    // Each queued `Routed` owns that read's compressed bytes (~10 KB), so a
    // fixed 4096 per barcode meant worst-case in-flight memory scaled with the
    // barcode count — 0.5 GB at 12 barcodes, ~3.8 GB at 96. The depth still
    // needs to be generous enough to absorb bursts: real libraries are heavily
    // skewed (one benchmark routed 86% of 1.22 M reads to a single barcode),
    // and when a channel fills, rayon workers block inside `for_each` on
    // `send` — and blocked rayon workers cannot be stolen from, so one
    // saturated writer stalls the whole pool.
    //
    // The floor is what makes the budget approximate rather than absolute: at
    // more than `ROUTER_TOTAL_SLOTS / MIN_ROUTER_DEPTH` barcodes the per-barcode
    // share falls below it and total slots start scaling with the barcode count
    // again. That is deliberate — a channel too shallow to absorb a burst stalls
    // the pool, which costs more than the memory — but it is why the floor is
    // 64 and not the 256 it started as. The CRF head takes its barcode set from
    // a user-supplied reference CSV, so the count is unbounded, and a 256 floor
    // put a 384-plex set at ~1 GB, twice the budget this is supposed to enforce.
    // No shipping design is affected: the floor does not bind until 768
    // barcodes, so 4-, 5-, 12-, 16- and 96-code models all get the same depth
    // they got before.
    // Single-axis by construction: `-d` is refused above with more than one
    // model, so a run that spawns writers has exactly one head to name them
    // from.
    let barcodes = heads[0].model.barcode_names();
    let n_barcodes = barcodes.len().max(1);
    let router_depth = (ROUTER_TOTAL_SLOTS / n_barcodes).clamp(MIN_ROUTER_DEPTH, 4096);
    if ROUTER_TOTAL_SLOTS / n_barcodes < MIN_ROUTER_DEPTH {
        tracing::debug!(
            "{n_barcodes} barcodes x depth {router_depth} exceeds the {ROUTER_TOTAL_SLOTS}-slot \
             router budget; peak router memory will scale with the barcode count"
        );
    }

    // Sidecar-only runs (--annotate without -d) spawn no writers: `routers`
    // stays empty and `route` simply drops the POD5 leg.
    let mut routers: Routers = HashMap::new();
    let mut writer_handles: Vec<(String, std::thread::JoinHandle<anyhow::Result<usize>>)> =
        Vec::new();
    if let Some(dir) = &output_dir {
        for bc in barcodes {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Routed>(router_depth);
            let path = dir.join(format!("{}_{}.pod5", args.prefix, bc));
            let dicts = predefined.clone();
            let handle = std::thread::spawn(move || writer_thread(rx, &path, dicts));
            routers.insert(bc.clone(), tx);
            writer_handles.push((bc, handle));
        }
    }
    let routers = Arc::new(routers);

    // Optional classifications CSV writer (a single small-record stream);
    // with --annotate the same thread also collects the assignment map the
    // sidecar write needs.
    // The writer resolves `crf_best` from an index, so it needs each scoring
    // panel's names — and their presence is also what tells it to emit that
    // axis's score columns at all.
    let axes: Vec<AxisOut> = heads
        .iter()
        .map(|h| AxisOut {
            name: h.name.clone(),
            #[cfg(feature = "crf-decode")]
            ref_names: match &h.model {
                ClassifyModel::Crf(c) if c.chains.is_some() => c.refs.names().to_vec(),
                _ => Vec::new(),
            },
            #[cfg(not(feature = "crf-decode"))]
            ref_names: Vec::new(),
        })
        .collect();
    let (class_tx, class_handle) = spawn_class_writer(
        args.classifications.as_deref(),
        args.annotate,
        axes,
        needs_boundary,
    )?;

    // ---- Stages A/B: produce classified reads ----
    //
    // Several axes take their own producer rather than running the dispatch
    // below N times: the whole point is one pass over the POD5, so the heads
    // have to be driven inside a single `drive_blocks`.
    let produce_result = if heads.len() > 1 {
        #[cfg(feature = "crf-decode")]
        {
            let crf_heads: Vec<&CrfHead> = heads
                .iter()
                .map(|h| match &h.model {
                    ClassifyModel::Crf(c) => c.as_ref(),
                    // Refused at load: a multi-axis run is CRF-only.
                    _ => unreachable!("multi-axis runs are CRF-only"),
                })
                .collect();
            // Placement is uniform across heads — one `--device` per run, and
            // an ORT session cannot move after load — so the first head decides
            // which pool the whole run uses.
            #[cfg(feature = "gpu")]
            let gpu_encoders: Option<Vec<&CrfEncoderGpu>> = crf_heads
                .iter()
                .map(|h| match &h.encoder {
                    CrfEncoderAny::Gpu(e) => Some(e.as_ref()),
                    CrfEncoderAny::Cpu(_) => None,
                })
                .collect();
            #[cfg(not(feature = "gpu"))]
            let gpu_encoders: Option<Vec<()>> = None;

            match gpu_encoders {
                #[cfg(feature = "gpu")]
                Some(encs) => {
                    let bundles: Vec<&Path> = heads
                        .iter()
                        .map(|h| {
                            h.bundle_dir.as_deref().ok_or_else(|| {
                                anyhow::anyhow!("CRF head without a bundle directory")
                            })
                        })
                        .collect::<anyhow::Result<_>>()?;
                    produce_gpu_crf(
                        &args,
                        &detector,
                        &crf_heads,
                        &encs,
                        &bundles,
                        &routers,
                        class_tx.as_ref(),
                        &pb,
                    )
                }
                _ => produce_cpu_crf_multi(
                    &args,
                    &detector,
                    &crf_heads,
                    needs_full_read,
                    &routers,
                    class_tx.as_ref(),
                    &pb,
                ),
            }
        }
        #[cfg(not(feature = "crf-decode"))]
        {
            // Unreachable: a multi-axis run is CRF-only, and without this
            // feature nothing loads as a CRF head, so the load loop already
            // refused the second model.
            unreachable!("multi-axis demux requires the crf-decode feature")
        }
    } else {
        match &heads[0].model {
            ClassifyModel::Svm(svm) => {
                // No "the GPU does nothing on this head" warning to emit: `gpu`
                // is atomic, so a build that can place work on a device always
                // carries the batched DTW-SVM classify kernel this arm uses. It
                // used to be reachable on a `cnn-gpu`/`crf-gpu`-only build, which
                // no longer exists.
                #[cfg(feature = "gpu")]
                {
                    if classify_on_gpu {
                        produce_gpu(&args, &detector, svm, fp, &routers, class_tx.as_ref(), &pb)
                    } else {
                        produce_cpu(&args, &detector, svm, fp, &routers, class_tx.as_ref(), &pb)
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    // Placement already refused `--device gpu` on this build and
                    // returned CPU under `auto`; asserting it here is what keeps the
                    // two arms from drifting.
                    debug_assert!(!classify_on_gpu);
                    produce_cpu(&args, &detector, svm, fp, &routers, class_tx.as_ref(), &pb)
                }
            }
            ClassifyModel::Gbm(gbm) => {
                // CPU-only head; the `--device gpu` note was emitted with the other
                // placements, before the writer threads existed.
                produce_cpu_gbm(&args, &detector, gbm, fp, &routers, class_tx.as_ref(), &pb)
            }
            #[cfg(feature = "crf-decode")]
            ClassifyModel::Crf(head) => {
                // No "the encoder stayed on the CPU anyway" warning either. That
                // warned about a build with a GPU feature but not the CRF one,
                // where a GPU request silently left ~91% of this head's cost on
                // tract; `gpu` is atomic now, so placement moves the encoder
                // whenever it says GPU. Whether the device is usable is a *runtime*
                // question, and the encoder loader reports its own fallbacks.
                match &head.encoder {
                    #[cfg(feature = "gpu")]
                    CrfEncoderAny::Gpu(enc) => {
                        // Extra encoder workers load their own session from the same
                        // bundle, so the pool needs the directory the head came from.
                        let bundle = heads[0].bundle_dir.as_deref().ok_or_else(|| {
                            anyhow::anyhow!("CRF head without a bundle directory")
                        })?;
                        produce_gpu_crf(
                            &args,
                            &detector,
                            &[head],
                            &[enc.as_ref()],
                            &[bundle],
                            &routers,
                            class_tx.as_ref(),
                            &pb,
                        )
                    }
                    CrfEncoderAny::Cpu(enc) => produce_cpu_crf(
                        &args,
                        &detector,
                        head,
                        enc,
                        &routers,
                        class_tx.as_ref(),
                        &pb,
                    ),
                }
            }
        }
    };

    // Drop all senders so the writer threads see EOF. The producers only
    // borrowed `&Routers`, so this is the last `Arc` reference.
    drop(class_tx);
    match Arc::try_unwrap(routers) {
        Ok(map) => drop(map),
        Err(_) => unreachable!("router Arc still shared after producers returned"),
    }

    // Join writers, collect counts.
    let mut summary = DemuxSummary {
        axes: heads.len(),
        ..Default::default()
    };
    for (bc, handle) in writer_handles {
        let n = handle
            .join()
            .map_err(|e| anyhow::anyhow!("writer thread for {bc} panicked: {e:?}"))??;
        if n > 0 {
            summary.wrote_files = true;
            summary.per_barcode.push((bc, n));
        }
    }
    let mut assignments: Option<Collected> = None;
    if let Some(h) = class_handle {
        assignments = h
            .join()
            .map_err(|e| anyhow::anyhow!("classifications writer panicked: {e:?}"))??;
    }
    summary.per_barcode.sort();
    detector.health.log_summary();
    produce_result?;
    detector.health.check()?;
    #[cfg(feature = "crf-decode")]
    for h in heads.iter() {
        if let ClassifyModel::Crf(c) = &h.model {
            let report = c.refusals.report();
            if !report.is_empty() {
                summary.refusals.push((h.name.clone(), report));
            }
        }
    }

    // Known only after the first scoring batch, unlike the other two GPU
    // fallbacks the loader reports: a `--ref-scores` panel the device could
    // not take costs +57% wall on the host scan (#297), and the encoder used
    // to swallow the upload error and retry it every batch.
    #[cfg(feature = "gpu")]
    for h in heads.iter() {
        if let ClassifyModel::Crf(c) = &h.model
            && let CrfEncoderAny::Gpu(enc) = &c.encoder
            && let Some(why) = enc.ref_scan_fallback_reason()
        {
            tracing::warn!(
                "`{}`: the reference panel could not be scored on the device ({why}); every \
                 batch used the host scan instead, which is ~1.6x the wall time (#297).",
                h.name
            );
        }
    }

    pb.finish_with_message("complete");

    // --annotate: record the collected assignments in each input's sidecar.
    // write_annotation intersects the map with the reads actually present in
    // each file, so one global map serves all inputs without provenance
    // tracking. Runs after produce_result? so a failed run writes nothing.
    if args.annotate {
        let collected = assignments.unwrap_or_default();
        // Tallied for the barcode summary below, which counts labels rather
        // than reading them back off the sidecar. A tally and not a copy of the
        // map: at one entry per read, cloning it to count sixteen labels was
        // the largest single allocation the run made.
        //
        // Per axis, so a dual-indexed run reports each one. The summary block
        // itself is single-table, so the axis name is folded into the label.
        let label_counts: Vec<(String, usize)> = match collected.axes.len() {
            1 => collected.axes[0].label_counts(),
            _ => collected
                .axes
                .iter()
                .flat_map(|a| {
                    a.label_counts()
                        .into_iter()
                        .map(|(label, n)| (format!("{}={label}", a.name), n))
                })
                .collect(),
        };
        let columns = collected.into_columns();
        // One collection sidecar per directory argument — the answer to a
        // fifty-file run leaving fifty sidecars behind when the barcodes in
        // them are one result. Written first, so that a run which fails
        // partway has written the whole result or none of it rather than a
        // scattering of per-file columns.
        let mut covered: HashSet<&Path> = HashSet::new();
        for dir in &input_dirs {
            let members: Vec<PathBuf> = args
                .input
                .iter()
                .filter(|p| p.starts_with(dir))
                .cloned()
                .collect();
            if members.is_empty() {
                continue;
            }
            let path = escapepod_signal::pod5::sidecar::collection_sidecar_path(dir);
            let result = escapepod_signal::pod5::operations::write_collection_columns(
                &path, &members, &columns, false,
            )
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
            covered.extend(
                args.input
                    .iter()
                    .filter(|p| p.starts_with(dir))
                    .map(|p| p.as_path()),
            );
            let barcode = result.columns.first();
            info!(
                "{} {} — {} of {} reads assigned across {} labels, {} files in one sidecar",
                style::action("wrote"),
                style::path(result.sidecar_path.display()),
                style::count(barcode.map_or(0, |c| c.assigned)),
                style::count(result.total_reads),
                style::count(barcode.map_or(0, |c| c.labels)),
                style::count(result.members),
            );
        }
        // Whatever was named as a file rather than reached through a directory
        // still gets a sidecar of its own: there is no collection for it to
        // belong to, and inventing one beside an arbitrary path would put a
        // file somewhere the caller never pointed at.
        for path in args.input.iter().filter(|p| !covered.contains(p.as_path())) {
            // One read-modify-write for all five columns: five separate ones
            // would rewrite the sidecar five times and leave four intermediate
            // states on disk describing a run that never happened.
            let result = escapepod_signal::pod5::operations::write_columns(path, &columns, false)
                .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
            let barcode = result.columns.first();
            info!(
                "{} {} — {} of {} reads assigned across {} labels{}",
                style::action("wrote"),
                style::path(result.sidecar_path.display()),
                style::count(barcode.map_or(0, |c| c.assigned)),
                style::count(result.total_reads),
                style::count(barcode.map_or(0, |c| c.labels)),
                if result.columns.len() > 1 {
                    format!(
                        ", plus {}",
                        result.columns[1..]
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join("/")
                    )
                } else {
                    String::new()
                },
            );
        }
        // Sidecar-only runs have no writer threads; fill the summary from
        // the assignment map so the barcode table still prints. `wrote_files`
        // stays false, so the total line does not promise files that a
        // sidecar-only run never created.
        if summary.per_barcode.is_empty() {
            summary.per_barcode = label_counts;
        }
    }

    print_summary(&summary);
    timer.report(profile);

    // The onnxruntime sessions are kept alive past the end of `main` by the
    // `LeakIf` guards wrapping `model` and `detector` — see that type, and
    // pykeio/ort#609. Nothing to do here: the guards fire on this path and on
    // every `?` above, which is the point.
    Ok(())
}

/// Total queued reads allowed across *all* per-barcode writer channels. Each
/// queued read owns its compressed signal (~10 KB), so this bounds router
/// memory at roughly 500 MB regardless of how many barcodes the model defines.
/// Split evenly per barcode and clamped — see the router setup in `run`.
const ROUTER_TOTAL_SLOTS: usize = 49_152;

/// Shallowest per-barcode writer channel the router will hand out.
///
/// Below this a burst on one barcode blocks a rayon worker inside `send`, and
/// blocked workers cannot be stolen from. This floor is what makes
/// [`ROUTER_TOTAL_SLOTS`] a target rather than a hard cap: past
/// `ROUTER_TOTAL_SLOTS / MIN_ROUTER_DEPTH` = 768 barcodes the budget is
/// knowingly exceeded, and `run` logs when that happens.
const MIN_ROUTER_DEPTH: usize = 64;

/// Upper bound on reads accumulated into one detect+classify block. POD5 Arrow
/// read-batches are small (~1000 reads), so detecting per batch makes GPU CNN
/// fire many tiny calls; accumulating across batches amortises the per-call
/// overhead over more rows. The on-device batch is separately capped by
/// `gpu_batch_elems`, and on the CNN path [`BLOCK_TARGET_BYTES`] usually binds
/// first.
///
/// This used to also be how same-length reads found each other, back when prep
/// gave every read its own length; #187 made the model input one fixed shape,
/// so grouping is no longer a reason to accumulate.
const DETECT_WINDOW: usize = 65_536;

/// Upper bound on the *decoded signal bytes* held in one block.
///
/// A read-count cap alone does not bound memory: LLR sets no decode bound (it
/// normalizes over the whole read), so a block holds whole reads. At 65,536
/// reads that is ~1.8 GB on a short-read RNA library and ~9.5 GB on a long-read
/// one — measured 13.5 GB peak RSS on a 1.22 M-read file, of which ~2.4 GB was
/// this block (the rest is mmap'd input pages). Capping by bytes keeps the
/// footprint flat across libraries with wildly different read lengths.
///
/// Note which cap actually binds: the CNN path decodes up to `max_obs_trace`
/// (16,000 samples = 32 KB) per read, so on a long-read library this cap binds
/// at a few thousand reads and [`DETECT_WINDOW`] is never reached. That is
/// fine — since #187 fixed the model input to one shape, batching quality no
/// longer depends on accumulating many reads to find same-length peers, and
/// smaller blocks pipeline better against the encoder pool.
///
/// 128 MB measured best on 1.22 M reads; larger is worse on both wall time and
/// RSS (512 MB: 74.4 s / 13.07 GB vs 128 MB: 63.8 s / 12.68 GB).
///
/// This bounds **one block**, not the process. [`fill_shard`] enforces it per
/// filler thread, so blocks in flight are roughly
/// `fillers * (BLOCK_QUEUE_DEPTH + 1) + 1` — about 0.9 GB at [`CPU_FILLERS`] and
/// 3.2 GB at [`GPU_CRF_FILLERS`], which is the whole of the measured ~4 GB gap
/// between those two settings. That is already what the peak-RSS columns in
/// both tables are measuring, so the 128 MB figure is tuned *with* the
/// multiplier, not against it; scale the filler count to trade throughput for
/// footprint rather than shrinking this.
const BLOCK_TARGET_BYTES: usize = 128 * 1024 * 1024;

/// Blocks queued between the reader threads and the processing loop.
///
/// Enough to cover a reader hiccup without inflating peak memory — measured
/// worth ~3% on its own (56.9 s -> 55.1 s at one filler); the filler count is
/// the larger lever.
const BLOCK_QUEUE_DEPTH: usize = 2;

/// Number of block-filling reader threads (`ESCAPEPOD_DEMUX_FILLERS`).
///
/// Two is the measured sweet spot; see [`fill_shard`] for the access-pattern
/// caveat. On 1.22 M reads (BeeGFS input, 48 cores):
///
/// ```text
/// fillers/queue   wall     CPU    peak RSS
///   1 / 1        56.9 s    771%    12.2 GB
///   2 / 2        48.4 s    918%    13.0 GB   <- default
///   4 / 4        48.1 s    931%    14.5 GB
///   8 / 4        48.5 s    923%    17.3 GB
/// ```
///
/// One filler leaves the pipeline waiting on a single sequential sweep; a
/// second covers that stall. Past two it is flat, and the extra blocks in
/// flight cost real memory. Set `ESCAPEPOD_DEMUX_FILLERS=1` on a cold network
/// filesystem where concurrent streams are known to hurt.
///
/// # This is also flat for the GPU CRF pipeline — do not re-litigate it
///
/// Once the encoder ran on the device, its workers traced as 47% blocked on
/// `recv`, which reads like reader starvation, and a sweep at 2/4/8 fillers on
/// 1 M reads returned a clean monotone 179.6 s → 136.4 s → 119.6 s with GPU
/// utilisation climbing 49% → 65% → 75% alongside. Every column agreed.
///
/// It was an artefact. The arms ran in ascending order against a cold page
/// cache, so each one re-read less of the 12 GB input than the last. Re-run
/// **interleaved** on the same node — 2, 8, 2, 8 — the effect vanishes:
///
/// ```text
/// fillers=2  114.6 s      fillers=8  112.2 s
/// fillers=2  109.8 s      fillers=8  109.1 s
/// ```
///
/// A second node confirmed it (116.2 s at 8 vs 114.2 s at 2). Eight fillers cost
/// ~4 GB of resident memory for nothing. Interleave the arms before believing
/// any I/O-adjacent sweep here.
const DEFAULT_FILLERS: usize = 2;

fn filler_threads() -> usize {
    use std::sync::OnceLock;
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        escapepod_signal::pod5::env::positive_usize("ESCAPEPOD_DEMUX_FILLERS")
            .unwrap_or(DEFAULT_FILLERS)
            .min(32)
    })
}

/// A block row for the GBM producer: decoded signal, detected adapter bounds,
/// and the read's write-side context.
type GbmRow = (Option<Vec<i16>>, (usize, usize), BlockItem);

/// One read's context carried alongside its decoded signal through a block:
/// the writable read record, its compressed chunks (for the block-level write),
/// and its run-info table.
type BlockItem = (ReadData, Vec<CompressedSignalChunk>, Arc<Vec<RunInfoData>>);

/// One filled block handed from the reader thread to the processing loop.
type SignalBlock = (Vec<Option<Vec<i16>>>, Vec<BlockItem>);

/// How much of each read to decompress: the detector's own bound, unless some
/// head needs the read to its last sample.
///
/// The two requirements are not a `min` — they point opposite ways. A
/// detector's bound is a *prefix* it is willing to work from; a read-end anchor
/// needs the *suffix*, and truncating to 16 000 samples does not merely shorten
/// the read, it relocates its end. So a head that needs the whole read
/// overrides the bound outright, and pays for the extra decompression.
fn decode_bound(detector: &Detector, needs_full_read: bool) -> Option<usize> {
    if needs_full_read {
        None
    } else {
        detector.signal_decode_bound()
    }
}

/// Stream reads through the fused pipeline in blocks: per Arrow batch do the
/// single-stream, ascending-order signal sweep (#72) and decode in parallel,
/// accumulate across batches up to [`DETECT_WINDOW`] reads or
/// [`BLOCK_TARGET_BYTES`] of decoded signal, then hand each full block (decoded
/// signals + per-read context, aligned) to `process_block`. Accumulating across
/// the file's small Arrow batches is what lets GPU detection batch many reads
/// per call.
///
/// Filling runs on its own thread and feeds `process_block` through a depth-1
/// channel, so the next block's I/O and decode overlap with the current block's
/// detect + classify. Previously these were serial: no I/O was in flight for
/// the entire detect+classify phase, which on a 1.22 M-read benchmark left ~43
/// of 48 cores idle and made the pipeline *slower* at 48 threads than at 8.
fn drive_blocks(
    input: &[std::path::PathBuf],
    decode_to: Option<usize>,
    detector: &Detector,
    mut process_block: impl FnMut(Vec<Option<Vec<i16>>>, Vec<BlockItem>),
) -> anyhow::Result<()> {
    let shards = filler_threads();
    let (tx, rx) = std::sync::mpsc::sync_channel::<SignalBlock>(BLOCK_QUEUE_DEPTH);

    std::thread::scope(|scope| -> anyhow::Result<()> {
        let mut fillers = Vec::with_capacity(shards);
        for shard in 0..shards {
            let tx = tx.clone();
            fillers.push(scope.spawn(move || fill_shard(input, decode_to, shard, shards, tx)));
        }
        // Drop the extra sender so `rx` ends once every shard has finished.
        drop(tx);

        for (sigs, items) in rx {
            process_block(sigs, items);
            // A `--device gpu` run stops at the first detector error. Returning
            // drops `rx`, so the fillers' next send fails and they wind down.
            detector.health.check()?;
        }

        for f in fillers {
            f.join()
                .map_err(|e| anyhow::anyhow!("demux reader thread panicked: {e:?}"))??;
        }
        Ok(())
    })
}

/// Fill blocks from the Arrow batches assigned to `shard` (every `shards`-th
/// batch) and send them downstream.
///
/// With `shards == 1` this is one sequential ascending sweep of the whole file
/// — the #72 access pattern. Sharding hands each thread a strided subset of
/// batches: still coarse-grained sequential I/O per thread, qualitatively
/// unlike the per-read demand paging #72 fixed (48 threads faulting per read
/// measured 0.3 MB/s against 288 MB/s for one sweep), but it is N concurrent
/// streams rather than one.
///
/// The default of 2 was measured on BeeGFS input that had been read repeatedly
/// and so may have been partly cached; the cold case is **not** independently
/// validated. `ESCAPEPOD_DEMUX_FILLERS=1` restores the strict single-stream
/// behavior if concurrent streams turn out to hurt on a cold mount.
/// This thread's CPU time in nanoseconds, or 0 where the platform has no such
/// clock.
///
/// `CLOCK_THREAD_CPUTIME_ID` is the *busy* clock: it does not advance while the
/// thread is blocked on a page fault, a channel, or a rayon join. Unlike
/// `CLOCK_MONOTONIC` it is not served out of the vDSO, so every call is a real
/// syscall (~0.2-0.5 us) — cheap once per Arrow batch, not cheap once per read,
/// which is why the per-read sampling sits behind [`fill_trace`].
#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    // SAFETY: `timespec` is a plain integer struct, so an all-zero value is a
    // valid one, and `ts` is live and writable for the whole call.
    // `CLOCK_THREAD_CPUTIME_ID` exists on every platform this builds for
    // (Linux, macOS >= 10.12); a failure yields 0, which reads as "no time
    // passed" rather than as a confidently wrong number.
    //
    // Zeroed rather than a field literal: `timespec` carries padding fields on
    // some targets (32-bit musl with a 64-bit `time_t`), where naming only
    // `tv_sec`/`tv_nsec` fails to compile. CI cross-checks aarch64 but not
    // those, so the literal would break on a target nothing here builds today.
    unsafe {
        let mut ts: libc::timespec = std::mem::zeroed();
        if libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) != 0 {
            return 0;
        }
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }
}

/// No thread CPU clock here: [`FILL_DECODE_CPU_NS`] stays at zero and the trace
/// reports 0.0s, rather than a wall-time number wearing a CPU-time label.
#[cfg(not(unix))]
fn thread_cpu_ns() -> u64 {
    0
}

/// Whether to sample per-read thread CPU time inside the decode closure.
///
/// The sampling has to happen *inside* the closure, not around the `par_iter`:
/// decode runs on the global rayon pool, so the calling shard only ever
/// performs whatever share of it the pool hands back, and timing the shard
/// would measure one thread's slice of an N-thread stage. That makes it two
/// syscalls per read — a few percent of a ~10-50 us decode — which is cheap
/// enough to have and not cheap enough to pay for on every run.
///
/// Shares `ESCAPEPOD_CRF_GPU_TRACE` with `GpuTrace::enabled`, the only reader of
/// these counters, but is not feature-gated: `fill_shard` compiles into every
/// build, `gpu` or not.
fn fill_trace() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| escapepod_signal::pod5::env::flag("ESCAPEPOD_CRF_GPU_TRACE"))
}

/// What the reader shards spend decoding, and how long they sit blocked handing
/// a block to the producer.
///
/// Statics rather than fields on `GpuTrace`, because `fill_shard` is shared by
/// all four producers and only one of them owns a trace.
///
/// # Three counters, two clocks, on purpose
///
/// [`FILL_DECODE_CPU_NS`] is **busy** time: `CLOCK_THREAD_CPUTIME_ID` summed
/// over the rayon workers that actually ran `decode_chunks_to`. It is the only
/// one of the three that answers "what does decompression cost", because it
/// does not advance while a thread is blocked — and how much this stage blocks
/// is a function of how many threads it was handed, not of how much work it
/// has. A wall reading of a stage measures its current thread assignment as
/// much as its work (DS2's *observed* versus *true* rate), which is how a
/// counter reports 45 s for a decode that was 12 s of CPU and 33 s of waiting
/// on its peers.
///
/// [`FILL_DECODE_WALL_US`] is the shard's own wall clock over the same region,
/// kept because it answers a different question: how much of a *reader shard's*
/// life goes into read+decode at all. The two are **not** comparable by
/// subtraction — one is summed over the rayon pool, the other over
/// `filler_threads()` shards, and either can be the larger — so the report
/// prints both and never a difference.
///
/// [`FILL_SEND_US`] stays wall time and always will: it measures a shard parked
/// on a full channel, which is precisely what a CPU clock is defined not to
/// count. Its busy-time reading would be zero on every run.
static FILL_DECODE_CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_DECODE_WALL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_SEND_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn fill_shard(
    input: &[std::path::PathBuf],
    decode_to: Option<usize>,
    shard: usize,
    shards: usize,
    tx: std::sync::mpsc::SyncSender<SignalBlock>,
) -> anyhow::Result<()> {
    let mut sigs: Vec<Option<Vec<i16>>> = Vec::new();
    let mut items: Vec<BlockItem> = Vec::new();
    let mut block_bytes = 0usize;
    // Read once per shard rather than per read: the closure below runs ~1e6
    // times and this is a `OnceLock` load either way, but hoisting keeps the
    // hot path a captured `bool`.
    let trace = fill_trace();

    for path in input {
        let reader = Reader::open(path)?;
        let run_infos = Arc::new(reader.run_infos().to_vec());
        for batch in reader.read_batches_strided(shard, shards)? {
            let batch = batch?;
            let t_dec = std::time::Instant::now();
            let view = ReadsBatchView::new(&batch, false)?;
            let reads: Vec<ReadData> = (0..view.num_rows())
                .filter_map(|row| super::utils::read_row_or_warn(&view, row))
                .filter(|r| !r.signal_rows.is_empty())
                .collect();
            // One sequential, ascending-order sweep pulls this batch's
            // signal (grouped by Arrow record-batch — see #72), then
            // decode in parallel.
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
            let decoded: Vec<Option<Vec<i16>>> = bulk
                .par_iter()
                .map(|(_, chunks)| {
                    if !trace {
                        return super::utils::decode_chunks_to(chunks, decode_to);
                    }
                    let t0 = thread_cpu_ns();
                    let out = super::utils::decode_chunks_to(chunks, decode_to);
                    // Accumulate nanoseconds, not microseconds: one read decodes
                    // in ~10-50 us, so a per-read `/ 1000` would truncate a few
                    // percent off every sample and bias the total low. u64 ns
                    // does not wrap this side of a few centuries.
                    FILL_DECODE_CPU_NS.fetch_add(
                        thread_cpu_ns().saturating_sub(t0),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    out
                })
                .collect();

            let mut reads_opt: Vec<Option<ReadData>> = reads.into_iter().map(Some).collect();
            for ((i, chunks), sig) in bulk.into_iter().zip(decoded) {
                let read = reads_opt[i].take().expect("each read consumed once");
                block_bytes += sig.as_ref().map_or(0, |s| s.len() * 2)
                    + chunks.iter().map(|c| c.data.len()).sum::<usize>();
                sigs.push(sig);
                items.push((read, chunks, run_infos.clone()));
            }
            FILL_DECODE_WALL_US.fetch_add(
                t_dec.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            if sigs.len() >= DETECT_WINDOW || block_bytes >= BLOCK_TARGET_BYTES {
                block_bytes = 0;
                // A send error means the consumer is gone (it returned early or
                // panicked); stop filling rather than block.
                let t_send = std::time::Instant::now();
                let sent = tx.send((std::mem::take(&mut sigs), std::mem::take(&mut items)));
                FILL_SEND_US.fetch_add(
                    t_send.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                if sent.is_err() {
                    return Ok(());
                }
            }
        }
    }
    if !sigs.is_empty() {
        tx.send((sigs, items)).ok();
    }
    Ok(())
}

/// CPU-classify producer (DTW-SVM): stream reads in large blocks
/// ([`drive_blocks`]), batch-detect, then fingerprint + classify + route each
/// read in parallel. `--method cnn --gpu` makes detection a batched GPU stage.
fn produce_cpu(
    args: &RunArgs,
    detector: &Detector,
    model: &DtwSvmModel,
    fp: FpParams,
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    let predictor = SvmPredictor::new(model);
    drive_blocks(
        &args.input,
        // A fingerprint head reads the adapter region itself, never the read end.
        decode_bound(detector, false),
        detector,
        |sigs, items| {
            // Batch-detect the whole block (GPU CNN = grouped onnxruntime calls; LLR
            // / CPU-CNN = parallel per read), then classify reusing each decoded
            // signal. One SVM workspace per rayon worker (not per read): classify
            // scores each read against tens of thousands of training fingerprints,
            // and `SvmWorkspace` holds the reusable scratch (DTW rows, distances,
            // kernel, coupling).
            let bounds = detector.detect_batch(&sigs);
            sigs.into_par_iter().zip(bounds).zip(items).for_each_init(
                || SvmWorkspace::for_model(predictor.model()),
                |ws, ((signal, (s, e)), (read, chunks, run_infos))| {
                    if let Some(signal) = signal {
                        let (barcode, conf) =
                            classify_one_cpu(&read, &signal, s, e, &predictor, fp, ws);
                        route(
                            routers,
                            class_tx,
                            read.for_writing(read.run_info_index),
                            Calls::One(Call::scoreless(barcode, conf)),
                            e,
                            chunks,
                            run_infos,
                        );
                    }
                    pb.inc(1);
                },
            );
        },
    )
}

/// Classify a single read from its decoded signal and precomputed adapter
/// boundaries (fingerprint → SVM). Returns `(barcode, confidence)`; the caller
/// holds the chunks for routing. Detection is done in batch by the producer.
fn classify_one_cpu(
    read: &ReadData,
    signal: &[i16],
    s: usize,
    e: usize,
    predictor: &SvmPredictor,
    fp: FpParams,
    ws: &mut SvmWorkspace,
) -> (String, f64) {
    if e <= s || is_detect_error(e) {
        return (UNCLASSIFIED.to_string(), 0.0);
    }
    let Some(features) = extract_fingerprint_from_signal(
        signal,
        s,
        e,
        fp.num_segments,
        fp.window_width,
        NormMethod::ZScore,
        read.read_id,
        fp.min_separation,
        fp.keep_last,
        false,
    ) else {
        return (UNCLASSIFIED.to_string(), 0.0);
    };
    let (_probs, result) = predictor.predict_with_workspace(&features.values, ws);
    (barcode_label(result.predicted_barcode), result.confidence)
}

/// GBM producer: same fused, single-stream-I/O structure as [`produce_cpu`],
/// but the per-read classifier is the native tree ensemble. The GBM predictor
/// holds no per-read mutable state (it's `Sync`, read-only), so — unlike the SVM
/// path's `for_each_init` workspace — this is a plain `par_iter`. No GPU branch:
/// GBM inference is CPU-only.
fn produce_cpu_gbm(
    args: &RunArgs,
    detector: &Detector,
    model: &GbmModel,
    fp: FpParams,
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    let predictor = GbmPredictor::new(model);
    drive_blocks(
        &args.input,
        // A fingerprint head reads the adapter region itself, never the read end.
        decode_bound(detector, false),
        detector,
        |sigs, items| {
            // Batch-detect the whole block, then fingerprint + GBM-classify in
            // chunks. The chunking exists so each rayon task can run the batched
            // `predict_many`, which walks 8 reads in lockstep down each tree and
            // hides the per-node L2 latency that bottlenecks a serial walk
            // (~2.9× over per-read `predict`, bit-identical). GBM is `Sync` and
            // read-only, so no per-worker workspace is needed.
            const GBM_CHUNK: usize = 1024;
            let bounds = detector.detect_batch(&sigs);
            let rows: Vec<GbmRow> = sigs
                .into_iter()
                .zip(bounds)
                .zip(items)
                .map(|((sig, b), item)| (sig, b, item))
                .collect();

            rows.into_par_iter().chunks(GBM_CHUNK).for_each(|chunk| {
                // Fingerprint the chunk first so the classifier sees a batch.
                // `None` = undetected adapter or unfingerprintable read; those
                // route as unclassified without reaching the model.
                let features: Vec<Option<Vec<f64>>> = chunk
                    .iter()
                    .map(|(signal, (s, e), (read, _, _))| {
                        let signal = signal.as_ref()?;
                        fingerprint_for_gbm(read, signal, *s, *e, fp)
                    })
                    .collect();

                let present: Vec<&[f64]> = features.iter().filter_map(|f| f.as_deref()).collect();
                let predicted = predictor.predict_many(&present).ok();

                let mut next = 0usize;
                for ((_, (_, e), (read, chunks, run_infos)), feat) in
                    chunk.into_iter().zip(&features)
                {
                    let (barcode, conf) = match feat {
                        Some(_) => {
                            let out = match &predicted {
                                // Batched call succeeded: take this read's slot.
                                Some(results) => {
                                    let (_probs, r) = &results[next];
                                    (barcode_label(r.predicted_barcode), r.confidence)
                                }
                                // The batch is all-or-nothing; retry this read
                                // alone so one bad fingerprint cannot discard
                                // the whole chunk.
                                None => match predictor.predict(present[next]) {
                                    Ok((_probs, r)) => {
                                        (barcode_label(r.predicted_barcode), r.confidence)
                                    }
                                    Err(_) => (UNCLASSIFIED.to_string(), 0.0),
                                },
                            };
                            next += 1;
                            out
                        }
                        None => (UNCLASSIFIED.to_string(), 0.0),
                    };
                    route(
                        routers,
                        class_tx,
                        read.for_writing(read.run_info_index),
                        Calls::One(Call::scoreless(barcode, conf)),
                        e,
                        chunks,
                        run_infos,
                    );
                }
                pb.inc(features.len() as u64);
            });
        },
    )
}

/// CRF producer: detect → prep the raw-pA window → CTC-CRF basecall → match the
/// decoded sequence to the references by edit distance.
///
/// Unlike the fingerprint heads this needs **calibrated pA**, not ADC counts,
/// and it needs the window `[adapter_end - chunk, adapter_end]` to lie inside
/// the decoded prefix. It always does: the detector bounds its decode by
/// `max_obs_trace` and can only report an `adapter_end` inside what it saw, so
/// any read whose adapter was detected at all has its window available.
/// `meta.prep` still returns `None` when `adapter_end < chunk` (the adapter sits
/// too close to the read start), and those route as unclassified.
///
/// Several CRF axes over one pass: decode once, detect once, then call every
/// head on the same decoded read.
///
/// The saving is the shared prefix — one POD5 sweep, one VBZ decode, one
/// detection — and not the encoders, which are per-model and are most of the
/// cost. Expect meaningfully less than running the models separately, not
/// close to one model's time.
///
/// The heads are looped *inside* the per-read closure rather than the block
/// being walked once per head. Walking twice would need `items` kept alive
/// across both passes and the calls joined by read id afterwards; here each
/// read's calls are simply built in order and routed together, which is also
/// what keeps the progress bar counting reads rather than read-axis pairs.
///
/// Per-head scratch, not per-worker-shared: `CrfScratch` is sized from the
/// lattice geometry and the prep buffer from `signal.chunk`, and two bundles
/// differ in both (ldx32 is 3000 samples, fdx4 3500). Sharing one buffer would
/// reallocate on every alternation.
#[cfg(feature = "crf-decode")]
fn produce_cpu_crf_multi(
    args: &RunArgs,
    detector: &Detector,
    heads: &[&CrfHead],
    needs_full_read: bool,
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    // This branch runs when `run`'s `gpu_encoders` collect did not come back
    // `Some` — i.e. not every head's encoder loaded on the GPU. Per-head
    // placement is a pure function of one `--device` flag and `Stage::CrfEncoder`
    // (see `run`), so in practice that means none of them did, never a mix; the
    // match below is the defensive check for that invariant, not what enforces it.
    let encoders: Vec<&CrfEncoder> = heads
        .iter()
        .map(|h| match &h.encoder {
            CrfEncoderAny::Cpu(e) => Ok(e.as_ref()),
            #[cfg(feature = "gpu")]
            CrfEncoderAny::Gpu(_) => Err(anyhow::anyhow!(
                "a multi-axis run placed a CRF encoder on the GPU; it should have been \
                 pinned to the CPU at load"
            )),
        })
        .collect::<anyhow::Result<_>>()?;
    let n_heads = heads.len();
    drive_blocks(
        &args.input,
        decode_bound(detector, needs_full_read),
        detector,
        |sigs, items| {
            let bounds = detector.detect_batch(&sigs);
            let rows: Vec<_> = sigs.into_iter().zip(bounds).zip(items).collect();
            rows.par_chunks(CRF_ENCODE_GROUP).for_each_init(
                || {
                    let scratch = (0..n_heads).map(|_| CrfScratch::new()).collect::<Vec<_>>();
                    let windows = (0..n_heads)
                        .map(|_| crf_group_buffers())
                        .collect::<Vec<_>>();
                    let scores = (0..n_heads)
                        .map(|_| crf_group_buffers())
                        .collect::<Vec<_>>();
                    (scratch, windows, scores)
                },
                |(scratch, windows, scores), group| {
                    // Every read's calls, one `Vec` per head, built up head by
                    // head below rather than walking the block once per head:
                    // `items` (owned `ReadData`/`chunks`/`run_infos`) is
                    // consumed once already, into `rows`, above.
                    let mut per_read: Vec<Vec<Call>> = (0..group.len())
                        .map(|_| Vec::with_capacity(n_heads))
                        .collect();
                    for (h, (head, encoder)) in heads.iter().zip(&encoders).enumerate() {
                        let head_windows = &mut windows[h];
                        let head_scores = &mut scores[h];
                        // Prep fully (mutating each window) before borrowing
                        // any of them into `refs` — the borrow checker cannot
                        // see that `head_windows[i]`'s mutable and immutable
                        // borrows below never overlap in practice, since both
                        // go through `Index`/`IndexMut` on the whole `Vec`.
                        let mut prepped: Vec<bool> = Vec::with_capacity(group.len());
                        for (i, row) in group.iter().enumerate() {
                            let ((signal, (_s, adapter_end)), (read, _chunks, _run_infos)) = row;
                            let ok = prep_one_crf(
                                head,
                                encoder,
                                read,
                                signal.as_deref(),
                                *adapter_end,
                                &mut head_windows[i],
                            );
                            prepped.push(ok);
                        }
                        let refs: Vec<&[f32]> = prepped
                            .iter()
                            .enumerate()
                            .filter(|&(_, &ok)| ok)
                            .map(|(i, _)| head_windows[i].as_slice())
                            .collect();
                        encode_crf_group(
                            head,
                            encoder,
                            &refs,
                            &mut head_scores[..refs.len()],
                            &mut prepped,
                        );
                        let mut slot = 0usize;
                        for (i, ok) in prepped.iter().enumerate() {
                            let call = if *ok {
                                let c = decode_one_crf(
                                    head,
                                    encoder,
                                    &head_scores[slot],
                                    &mut scratch[h],
                                );
                                slot += 1;
                                c
                            } else {
                                Call::unclassified()
                            };
                            per_read[i].push(call);
                        }
                    }
                    for (i, row) in group.iter().enumerate() {
                        let ((_signal, (_s, adapter_end)), (read, chunks, run_infos)) = row;
                        route(
                            routers,
                            class_tx,
                            read.for_writing(read.run_info_index),
                            Calls::Many(std::mem::take(&mut per_read[i])),
                            *adapter_end,
                            chunks.clone(),
                            run_infos.clone(),
                        );
                        pb.inc(1);
                    }
                },
            );
        },
    )
}

/// One CRF head's window for one read, ready for the encoder. `window`
/// receives the standardised `chunk`-sample slice on success (matching
/// [`CrfMetadata::prep_adc_into`]'s contract), or is left empty. Bumps the
/// right refusal counter and returns `false` on any failure short of the
/// encoder itself — shared by the grouped and any future single-read caller
/// so the two cannot drift on what counts as a refusal.
#[cfg(feature = "crf-decode")]
fn prep_one_crf(
    head: &CrfHead,
    encoder: &CrfEncoder,
    read: &ReadData,
    signal: Option<&[i16]>,
    adapter_end: usize,
    window: &mut Vec<f32>,
) -> bool {
    let Some(adc) = signal else {
        Refusals::bump(&head.refusals.no_signal);
        window.clear();
        return false;
    };
    if is_detect_error(adapter_end) {
        Refusals::bump(&head.refusals.detector_error);
        window.clear();
        return false;
    }
    // The detector reports `adapter_end` as an index into the decoded
    // prefix, which is what `prep` wants. Only the `chunk` samples ending
    // there are converted — the prefix itself can be the whole read under
    // LLR, or under a read-end anchor.
    if let Err(why) = encoder.metadata().prep_adc_into(
        adc,
        adapter_end,
        read.calibration_offset,
        read.calibration_scale,
        window,
    ) {
        head.refusals.window(why);
        return false;
    }
    true
}

/// Encode a group of already-prepped windows through [`CrfEncoder::encode_group`],
/// marking every read in the group unclassified (`prepped[i] = false`) and
/// bumping the encoder-refusal counter once per read on failure — the encoder
/// output is all-or-nothing per call, so a mid-group error cannot leave a
/// caller reading a previous group's stale scores out of a reused buffer. A
/// no-op when nothing in the group was prepped.
#[cfg(feature = "crf-decode")]
fn encode_crf_group(
    head: &CrfHead,
    encoder: &CrfEncoder,
    refs: &[&[f32]],
    out: &mut [Vec<f32>],
    prepped: &mut [bool],
) {
    if refs.is_empty() {
        return;
    }
    if let Err(e) = encoder.encode_group(refs, out) {
        for _ in 0..refs.len() {
            Refusals::bump(&head.refusals.encoder);
        }
        tracing::warn!("encoder: {e}");
        for ok in prepped.iter_mut() {
            *ok = false;
        }
    }
}

/// Decode and match one already-encoded read: the second half of what
/// [`prep_one_crf`] + [`CrfEncoder::encode_group`] feed into. `scores` is one
/// read's `t_len * n_score` output, from either encoder backend — decoding
/// straight out of it is [`CrfEncoder::decode_scores`] /
/// [`CrfEncoder::decode_scores_with_refs`]'s whole contract, so this is
/// exactly what [`CrfEncoder::basecall_prepped`] /
/// [`CrfEncoder::basecall_prepped_with_refs`] do internally for the
/// single-read path, reused here so grouped and single-read decode cannot
/// drift.
#[cfg(feature = "crf-decode")]
fn decode_one_crf(
    head: &CrfHead,
    encoder: &CrfEncoder,
    scores: &[f32],
    scratch: &mut CrfScratch,
) -> Call {
    (|| match &head.chains {
        Some(chains) => {
            let mut ref_logp = Vec::with_capacity(chains.len());
            let sequence = encoder
                .decode_scores_with_refs(scores, scratch, encoder.backend(), chains, &mut ref_logp)
                .inspect_err(|e| {
                    Refusals::bump(&head.refusals.encoder);
                    tracing::warn!("encoder: {e}");
                })
                .ok()?;
            let scored = ScoredDecode {
                sequence,
                ref_logp,
                mean_logpost: scratch.path_score() / encoder.metadata().t_len().max(1) as f32,
            };
            Some(call_barcode_scored(head, &scored))
        }
        None => {
            let seq = encoder
                .decode_scores(scores, scratch, encoder.backend())
                .inspect_err(|e| {
                    Refusals::bump(&head.refusals.encoder);
                    tracing::warn!("encoder: {e}");
                })
                .ok()?;
            Some(call_barcode(head, &seq))
        }
    })()
    .unwrap_or_else(Call::unclassified)
}

/// Reads batched together for one [`CrfEncoder::encode_group`] call. Larger
/// than any native backend's own `preferred_batch()` (8, the AVX-512 width)
/// on purpose: `encode_group` sub-chunks internally to whatever the active
/// encoder actually prefers (including looping one read at a time through
/// tract, where grouping buys nothing but costs nothing either), so this is
/// just the unit of work one rayon task claims from a block — big enough
/// that a group's own bookkeeping is worth it, small enough that no worker is
/// left carrying a disproportionate share of a block alone. Measured
/// (rnabioco/escapepod-rs#331): the native kernel goes from ~17.5 ms/read
/// single-read to ~14.2 ms/read at this width on `barcode_crf_ldx32_rna004`,
/// against tract's ~18.2 ms/read either way.
#[cfg(feature = "crf-decode")]
const CRF_ENCODE_GROUP: usize = 8;

/// Per-worker scratch for one head's share of a [`CRF_ENCODE_GROUP`]-sized
/// group: one window (or score) buffer per slot, reused across groups.
#[cfg(feature = "crf-decode")]
fn crf_group_buffers() -> Vec<Vec<f32>> {
    (0..CRF_ENCODE_GROUP).map(|_| Vec::new()).collect()
}

/// CRF producer for a single axis: detect → group reads → batch-encode →
/// decode + match each, per [`CRF_ENCODE_GROUP`]-sized group.
///
/// Detection is batched over the whole block; the per-read prep/decode/match
/// work is chunked into groups so [`CrfEncoder::encode_group`] can share the
/// native kernel's recurrent weight-row loads across the reads in a group
/// (see [`CRF_ENCODE_GROUP`]) — through tract this is the same per-read work
/// as before, just gathered into a group first. One `CrfScratch` and one pair
/// of group-sized buffers per *worker* via `for_each_init`, reused across
/// groups.
#[cfg(feature = "crf-decode")]
fn produce_cpu_crf(
    args: &RunArgs,
    detector: &Detector,
    head: &CrfHead,
    encoder: &CrfEncoder,
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    let meta = encoder.metadata();
    drive_blocks(
        &args.input,
        decode_bound(detector, meta.needs_full_read()),
        detector,
        |sigs, items| {
            let bounds = detector.detect_batch(&sigs);
            let rows: Vec<_> = sigs.into_iter().zip(bounds).zip(items).collect();
            rows.par_chunks(CRF_ENCODE_GROUP).for_each_init(
                || (CrfScratch::new(), crf_group_buffers(), crf_group_buffers()),
                |(scratch, windows, scores), group| {
                    let mut prepped: Vec<bool> = Vec::with_capacity(group.len());
                    for (i, row) in group.iter().enumerate() {
                        let ((signal, (_s, adapter_end)), (read, _chunks, _run_infos)) = row;
                        let ok = prep_one_crf(
                            head,
                            encoder,
                            read,
                            signal.as_deref(),
                            *adapter_end,
                            &mut windows[i],
                        );
                        prepped.push(ok);
                    }
                    let refs: Vec<&[f32]> = prepped
                        .iter()
                        .enumerate()
                        .filter(|&(_, &ok)| ok)
                        .map(|(i, _)| windows[i].as_slice())
                        .collect();
                    encode_crf_group(
                        head,
                        encoder,
                        &refs,
                        &mut scores[..refs.len()],
                        &mut prepped,
                    );
                    let mut slot = 0usize;
                    for (i, row) in group.iter().enumerate() {
                        let ((_signal, (_s, adapter_end)), (read, chunks, run_infos)) = row;
                        let call = if prepped[i] {
                            let c = decode_one_crf(head, encoder, &scores[slot], scratch);
                            slot += 1;
                            c
                        } else {
                            Call::unclassified()
                        };
                        route(
                            routers,
                            class_tx,
                            read.for_writing(read.run_info_index),
                            Calls::One(call),
                            *adapter_end,
                            chunks.clone(),
                            run_infos.clone(),
                        );
                        pb.inc(1);
                    }
                },
            );
        },
    )
}

/// Match one decoded sequence to a reference, applying `--min-margin`.
///
/// `unclassified` means "no call" — either nothing matched, or the runner-up
/// was too close — and each is counted on the head as what it was. Shared by
/// the CPU and GPU CRF producers so the two cannot drift on the gate or on
/// what confidence means.
///
/// Same gate as `demux basecall --min-margin`, including its treatment of a
/// single reference: with no runner-up there is no margin to test, so the call
/// stands. Confidence is the margin, matching `demux basecall` and
/// `eval_recovery.py`; a lone reference reports 0 rather than a fabricated
/// distance.
#[cfg(feature = "crf-decode")]
fn call_barcode(head: &CrfHead, seq: &str) -> Call {
    let Some(m) = head.refs.match_sequence(seq.as_bytes()) else {
        Refusals::bump(&head.refusals.no_match);
        return Call::unclassified();
    };
    if !m.margin.is_none_or(|v| v >= head.min_margin) {
        Refusals::bump(&head.refusals.gated);
        return Call::unclassified();
    }
    Call::scoreless(
        head.refs.name(m.index).to_string(),
        f64::from(m.margin.unwrap_or(0)),
    )
}

/// [`call_barcode`] with the lattice consulted as well — `--ref-scores`.
///
/// The edit distance still makes the assignment, so a run that only adds
/// `--ref-scores` calls exactly what it called before and merely records what
/// the lattice thought. The lattice gates (`--min-crf-margin`,
/// `--min-crf-prob`) are what turn that record into a decision, and they only
/// ever *reject*: an assignment the edit distance did not make cannot be
/// created here.
///
/// Scores are attached to rejected reads too, so a `unclassified` row in the
/// classifications CSV says which gate dropped it and by how much.
#[cfg(feature = "crf-decode")]
fn call_barcode_scored(head: &CrfHead, scored: &ScoredDecode) -> Call {
    let Some(m) = head.refs.match_sequence(scored.sequence.as_bytes()) else {
        Refusals::bump(&head.refusals.no_match);
        return Call::unclassified();
    };
    let crf = scored.call(m.index).map(|(logp, margin)| CrfRowScores {
        logp,
        margin,
        best: scored.best().map_or(m.index, |(i, _, _)| i) as u32,
        mean_logpost: scored.mean_logpost,
    });
    let gated = !m.margin.is_none_or(|v| v >= head.min_margin)
        || crf.is_some_and(|c| {
            head.min_crf_margin
                .is_some_and(|t| c.margin.is_some_and(|m| m < t))
                || head.min_crf_prob.is_some_and(|t| c.logp.exp() < t)
        });
    if gated {
        Refusals::bump(&head.refusals.gated);
    }
    Call {
        barcode: if gated {
            UNCLASSIFIED.to_string()
        } else {
            head.refs.name(m.index).to_string()
        },
        confidence: f64::from(m.margin.unwrap_or(0)),
        crf,
    }
}

/// Reads whose prepped windows are handed to the GPU encoder in one go
/// (`ESCAPEPOD_CRF_GPU_BLOCK`).
///
/// This is a *host* memory bound, not a device one — `CrfEncoderGpu` splits each
/// call into `ESCAPEPOD_CRF_GPU_BATCH_ROWS` (512) rows for the device and
/// decodes each of those before encoding the next, so device activations and the
/// 1.5 MB/read score buffers are already capped underneath this. Raising this
/// does not enlarge the device batch; raise `ESCAPEPOD_CRF_GPU_BATCH_ROWS` for
/// that.
///
/// What this sizes is the prepped windows in flight: `chunk` f32 per read, so
/// 48 MB per block at the RNA004 geometry (3000 samples), and the channel holds
/// two. A whole [`DETECT_WINDOW`] block would be 786 MB.
///
/// 4096 is 8 device batches, which measured enough on an A30: the encoder thread
/// is the bottleneck there, so the producer is always ahead and deeper buffering
/// buys nothing. Worth raising only if prep becomes the slower side (many cores
/// starved of I/O, or a much faster device).
#[cfg(feature = "gpu")]
fn crf_gpu_block() -> usize {
    use std::sync::OnceLock;
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        escapepod_signal::pod5::env::positive_usize("ESCAPEPOD_CRF_GPU_BLOCK").unwrap_or(4096)
    })
}

/// The CUDA ordinals the CRF encoder pool may use: **every visible device**.
///
/// Detection shares device 0 rather than owning it. The encoder workers all
/// pull from one channel, so the device carrying detection simply takes fewer
/// blocks than the others — the balance is a consequence of the queue, not
/// something anyone computes.
///
/// # Measured on real input, after a wrong answer from a synthetic one
///
/// Reserving device 0 for adapter detection was justified when detect and the
/// encoder cost about the same device time. #187 ended that: matching the
/// model's training convention cut detect ~20x while the encoder stayed put,
/// so the reservation now hands a whole card to ~5% of the work.
///
/// A real 1.3M-read MinKNOW run, arms interleaved in one allocation, 2 reps
/// (#297):
///
/// ```text
/// GPUs   reserve device 0            encode everywhere           vs 1 GPU
///   1    162.5 s  (gpu0 88%)         same policy                 --
///   2    136.6 s  (12% / 93%)         80.8 s  (88% / 88%)        1.19x -> 2.01x
///   4     56.7 s  (27% / 75%)         55.3 s  (72% / 58-66%)     2.86x -> 2.94x
/// ```
///
/// The utilisation column is the argument: reserved, device 0 sits at 12% busy
/// on two cards and 27% on four, while the single encoder device pins at 93%.
/// Sharing it takes two GPUs from 1.19x to **2.01x** — near-linear — and is a
/// wash at four, where the pool was already wide enough.
///
/// # Why this was reverted once, and what that should teach the next reader
///
/// An earlier A/B measured the opposite (~5.6% *worse* at 4 GPUs) and this
/// change was reverted on it. That run used a synthetic 100k-read file which
/// — because escpod wrote reads tables as a single record batch — was read by
/// one thread and left the cards 5-10% busy. **GPU placement cannot be
/// measured in a regime where the GPUs are idle**, and the idle cards were
/// visible in that run's own output.
///
/// So: check that the resource you are tuning is actually the constraint
/// before believing an A/B about it.
#[cfg(feature = "gpu")]
fn crf_encoder_devices(visible: usize) -> Vec<i32> {
    (0..visible.max(1) as i32).collect()
}

/// Encoder workers, and how they are spread over the visible devices
/// (`ESCAPEPOD_CRF_GPU_WORKERS`).
///
/// Default is two per visible device. One worker leaves the device idle through
/// its own per-call overhead — an onnxruntime `Run` is bracketed by cuDNN plan
/// setup, two stream syncs, the barcode match and the routing, and profiling put
/// 34% of wall time in cuDNN's engine/graph setup rather than in convolution. A
/// second worker on the *same* device overlaps that setup with the first's
/// device work; further workers across devices add real parallelism.
///
/// Capped so a many-GPU node does not spawn an encoder session per device
/// unbounded — each one holds its own ONNX graph and scores buffer.
///
/// Raising this does **not** give the device more memory to work with: workers
/// on one device split its row budget (`CrfEncoderGpu::share_device_with`), so
/// past a point each does proportionally smaller calls and the per-call overhead
/// this exists to hide grows back. Before that fix, four workers on one 24 GB
/// A30 simply exhausted the card and killed the run.
#[cfg(feature = "gpu")]
fn crf_gpu_workers(devices: usize) -> usize {
    escapepod_signal::pod5::env::positive_usize("ESCAPEPOD_CRF_GPU_WORKERS")
        .unwrap_or_else(|| (2 * devices).min(8))
        .max(1)
}

/// GPU producer for the CRF head: parallel CPU prep (decode + detect + window
/// standardisation) feeds a pool of encoder workers through a bounded channel,
/// so the device is kept fed while the next block is prepped.
///
/// The overlap is the point. Running the encoder inline in the block loop the
/// way [`produce_cpu_crf`] does would alternate device and host phases with
/// neither saturated: the GPU would idle through prep and the rayon pool would
/// idle through inference. `drive_blocks` already hands blocks over from its own
/// reader threads, so this adds the second half of the pipeline.
///
/// Workers pull from one channel rather than being handed a partition, so a slow
/// device or an unlucky block cannot leave one worker holding the tail. Blocks
/// are independent and output row order is already nondeterministic here (the
/// per-barcode writers interleave), so which worker takes which does not matter.
/// Where the fused GPU CRF pipeline's wall time goes, in milliseconds summed
/// across threads (`ESCAPEPOD_CRF_GPU_TRACE=1`).
///
/// Blocked-vs-working is the whole point: a stage that is mostly *blocked* is
/// being starved by its neighbour, and a stage that is mostly *working* is the
/// constraint. Six plausible fixes for this pipeline's idle GPU were tried and
/// measured negative before this existed, which is the argument for having it.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct GpuTrace {
    /// Producer: batched adapter-CNN detect over a whole block (prep + infer).
    detect_ms: std::sync::atomic::AtomicU64,
    /// Detect, host half: i16 -> f32, normalise, median, across rayon.
    detect_prep_ms: std::sync::atomic::AtomicU64,
    /// Detect, device half: the batched onnxruntime call.
    detect_infer_ms: std::sync::atomic::AtomicU64,
    /// Producer: window standardisation across rayon.
    prep_ms: std::sync::atomic::AtomicU64,
    /// Producer blocked waiting for the *reader* to hand it a block — the
    /// fillers are behind, or the producer's own blocking send stopped it
    /// draining them.
    ///
    /// Measured as the gap between leaving `process_block` and being called
    /// again, which needs no change to `drive_blocks`: that gap is exactly the
    /// consumer loop's `recv`. Without it the trace accounted for only 15 s of
    /// a 33 s producer wall, and the missing 18 s is what every "which stage is
    /// slow" answer here turns on (#297).
    read_blocked_ms: std::sync::atomic::AtomicU64,
    /// Producer blocked handing a sub-block over — the encoders are behind.
    send_blocked_ms: std::sync::atomic::AtomicU64,
    /// Producer: the whole closure, so the accounting can be *checked* rather
    /// than assumed. With `read_blocked_ms` this must cover the producer's
    /// entire wall; anything missing is work no counter names, which is exactly
    /// how 21 s of a 37.8 s wall stayed invisible (#297).
    closure_ms: std::sync::atomic::AtomicU64,
    /// Producer: assembling one sub-block out of the block's rows.
    chunk_ms: std::sync::atomic::AtomicU64,
    /// Producer: splitting items out of the chunk, which also drops that
    /// sub-block's decoded signal — ~128 MB per block, freed on this thread.
    drop_ms: std::sync::atomic::AtomicU64,
    /// Producer: from the start of `drive_blocks` until the *first* block
    /// arrives — reader startup plus however long one block takes to form.
    ///
    /// `read_blocked_ms` cannot see this: it measures the gap between leaving
    /// the closure and re-entering it, and before the first call there is no
    /// previous departure to measure from. The tail after the last block is the
    /// same blind spot at the other end, and is `OFF-COUNTER` minus this.
    first_block_ms: std::sync::atomic::AtomicU64,
    /// The producer thread's entire life, from before `drive_blocks` to after
    /// it returns.
    ///
    /// The check the other producer counters could not perform: `closure` plus
    /// `read_blocked` must equal this, and if it does not, the missing time is
    /// on the producer thread with no counter naming it. Comparing them against
    /// the *stage* wall instead cannot tell "the producer was idle" from "the
    /// producer had already exited" (#297).
    producer_wall_ms: std::sync::atomic::AtomicU64,
    /// Worker blocked waiting for a sub-block — the producer is behind.
    recv_blocked_ms: std::sync::atomic::AtomicU64,
    /// Worker: onnxruntime encode plus the lattice decode.
    encode_decode_ms: std::sync::atomic::AtomicU64,
    /// Worker: barcode match across rayon.
    match_ms: std::sync::atomic::AtomicU64,
    /// Worker blocked in `route` — a per-barcode writer channel is full.
    route_ms: std::sync::atomic::AtomicU64,
}

#[cfg(feature = "gpu")]
impl GpuTrace {
    fn enabled() -> bool {
        escapepod_signal::pod5::env::flag("ESCAPEPOD_CRF_GPU_TRACE")
    }

    /// Add `t`'s elapsed millis to `field`, but only when tracing is on — the
    /// `Instant::now()` calls are cheap next to a block but not free.
    /// Accumulate in **microseconds**, not milliseconds: `chunk` and `drop`
    /// run ~100 times each at well under 1 ms, and `as_millis()` truncated
    /// every one of them to zero. A stage that is invisible is indistinguishable
    /// from a stage that is free.
    fn add(field: &std::sync::atomic::AtomicU64, t: std::time::Instant) {
        field.fetch_add(
            t.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn report(&self, wall: std::time::Duration, workers: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let g = |f: &std::sync::atomic::AtomicU64| f.load(Relaxed) as f64 / 1_000_000.0;
        info!("{}", style::label("GPU CRF stage trace (thread-seconds):"));
        info!(
            "  producer   detect {:>7.1}s (host {:>6.1}s + device {:>6.1}s)  \
             prep {:>5.1}s  BLOCKED on read {:>6.1}s  on send {:>6.1}s",
            g(&self.detect_ms),
            g(&self.detect_prep_ms),
            g(&self.detect_infer_ms),
            g(&self.prep_ms),
            g(&self.read_blocked_ms),
            g(&self.send_blocked_ms)
        );
        info!(
            "  {} worker(s)  encode+decode {:>7.1}s  match {:>6.1}s  route {:>6.1}s  BLOCKED on recv {:>7.1}s",
            workers,
            g(&self.encode_decode_ms),
            g(&self.match_ms),
            g(&self.route_ms),
            g(&self.recv_blocked_ms)
        );
        // Closure + read wait must cover the producer's wall. Whatever the
        // named stages do not add up to inside the closure is work no counter
        // describes, and printing the residual is what makes that visible
        // rather than something the reader has to notice by subtracting.
        let named = g(&self.detect_ms)
            + g(&self.prep_ms)
            + g(&self.send_blocked_ms)
            + g(&self.chunk_ms)
            + g(&self.drop_ms);
        info!(
            "  producer   chunk {:>6.1}s  drop {:>6.1}s  |  closure {:>6.1}s  \
             named {:>6.1}s  UNACCOUNTED {:>6.1}s",
            g(&self.chunk_ms),
            g(&self.drop_ms),
            g(&self.closure_ms),
            named,
            g(&self.closure_ms) - named,
        );
        // The producer's own wall, which is the only denominator that can say
        // whether it was idle or already finished. `closure + read_blocked`
        // must equal it; the remainder is unnamed work on that thread.
        let pw = g(&self.producer_wall_ms);
        let acct = g(&self.closure_ms) + g(&self.read_blocked_ms);
        let first = g(&self.first_block_ms);
        info!(
            "  producer   wall {:>6.1}s  |  closure+read {:>6.1}s  \
             OFF-COUNTER {:>6.1}s  (first block {:>5.1}s + tail {:>5.1}s)",
            pw,
            acct,
            pw - acct,
            first,
            pw - acct - first,
        );
        let fg = |f: &std::sync::atomic::AtomicU64| f.load(Relaxed) as f64 / 1_000_000.0;
        // Busy time first, because that is the number describing the work; the
        // shard wall beside it describes the assignment. They are printed side
        // by side and never subtracted — see `FILL_DECODE_CPU_NS`.
        info!(
            "  readers    decode {:>6.1}s cpu (rayon pool)  |  {} shard(s): {:>6.1}s wall in \
             read+decode, BLOCKED handing over {:>6.1}s",
            FILL_DECODE_CPU_NS.load(Relaxed) as f64 / 1_000_000_000.0,
            filler_threads(),
            fg(&FILL_DECODE_WALL_US),
            fg(&FILL_SEND_US),
        );
        let wall_s = wall.as_secs_f64();
        info!(
            "  wall {:.1}s — worker busy {:.0}% of its wall, producer busy {:.0}%",
            wall_s,
            100.0 * (g(&self.encode_decode_ms) + g(&self.match_ms) + g(&self.route_ms))
                / (wall_s * workers as f64).max(1e-9),
            100.0 * (g(&self.detect_ms) + g(&self.prep_ms)) / wall_s.max(1e-9),
        );
    }
}

// One over clippy's limit: the sibling producers take the same seven, and this
// one additionally needs the bundle directories to load its extra workers.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu")]
fn produce_gpu_crf(
    args: &RunArgs,
    detector: &Detector,
    heads: &[&CrfHead],
    encoders: &[&CrfEncoderGpu],
    bundles: &[&Path],
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    /// Prepped windows per head (`None` = no usable window for that head),
    /// each inner vector aligned with the items, which carry the detector's
    /// `adapter_end` for the classifications CSV.
    ///
    /// Per head and not per read, because the heads disagree about the window:
    /// `signal.chunk` and the standardisation constants are both per bundle, so
    /// there is no shared tensor to hand the device.
    type Block = (Vec<Vec<Option<Vec<f32>>>>, Vec<(BlockItem, usize)>);

    let n_heads = heads.len();
    let gpu_block = crf_gpu_block();

    // Visible, so `CUDA_VISIBLE_DEVICES` already applies: under SLURM
    // `--gres=gpu:1` this is 1 and the pool collapses to same-device workers.
    let devices = escapepod_demux::crf::lattice_gpu::visible_device_count()
        .unwrap_or(1)
        .max(1);
    let enc_devices = crf_encoder_devices(devices);
    // Each worker holds one session **per head** and runs its sub-block through
    // all of them, so the pool is divided by the head count to keep the number
    // of live sessions per device exactly what one axis uses.
    //
    // That budget is the constraint, not the thread count. `DEVICE_ROW_BUDGET`
    // is per *device*: every session on a card allocates its LSTM activations
    // from the same VRAM, and four unshared workers on one 24 GB A30 exhausted
    // it and killed the run. Two axes at the old worker count would be the same
    // mistake with a different cause.
    //
    // # Why this default and not the faster one
    //
    // It is not the fastest setting measured. On one A30, 40 k reads, ldx+fdx,
    // warm, two reps (`ESCAPEPOD_CRF_GPU_WORKERS` divided by the head count, so
    // these are 1, 2 and 4 workers each holding 2 sessions):
    //
    // ```text
    //   2 sessions/device (this default)   14.7s  14.6s
    //   4 sessions/device                  13.9s  14.0s   <- best, ~5%
    //   8 sessions/device                  15.8s  15.2s
    // ```
    //
    // A shallow U, and 4 does not OOM because `share_device_with` divides the
    // row budget correctly — the documented failure was four sessions each
    // taking a *full* budget. But 5% on one card, one file and a warm cache is
    // exactly the evidence #301 flags as too thin to move a default on, and
    // each extra session is another BFC arena whose high-water never comes back
    // (see `ort_ep`, and the 4.88 M-read run it wedged). So the default cannot
    // exhaust a card that a single-axis run survives, and the knob is there for
    // anyone who measures their own.
    let workers = (crf_gpu_workers(enc_devices.len()) / n_heads).max(1);
    // Worker 0 reuses the encoders already loaded for their metadata, which
    // `run` placed on `enc_devices[0]`; the rest get their own session per
    // head, round-robin over the encoder devices.
    let extra: Vec<Vec<CrfEncoderGpu>> = (1..workers)
        .map(|w| {
            bundles
                .iter()
                .map(|b| {
                    CrfEncoderGpu::load_bundle_on_device(b, enc_devices[w % enc_devices.len()])
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<_, _>>()?;
    // Counted across heads, not per head: a worker's sessions all sit on the
    // same card at the same time.
    let per_device = (workers * n_heads).div_ceil(enc_devices.len());
    let strict_parity = args.device.resolve() == crate::device::Device::Gpu;
    for e in encoders {
        e.share_device_with(per_device);
        e.set_parity_strict(strict_parity);
    }
    for w in &extra {
        for e in w {
            e.share_device_with(per_device);
            e.set_parity_strict(strict_parity);
        }
    }
    if workers > 1 || devices > 1 || n_heads > 1 {
        info!(
            "{} {} worker(s) x {} axis/axes on GPU {:?}, {} reads/call{}",
            style::label("CRF encoder:"),
            style::count(workers),
            style::count(n_heads),
            enc_devices,
            style::count(encoders[0].batch_rows()),
            if devices > 1 {
                "; adapter detection shares GPU 0"
            } else {
                ""
            }
        );
    }

    // Depth scales with the pool so every worker can hold one block and still
    // find another queued behind it.
    let (block_tx, block_rx) = std::sync::mpsc::sync_channel::<Block>(2 * workers);
    let block_rx = Arc::new(std::sync::Mutex::new(block_rx));

    let trace = GpuTrace::default();
    let trace = &trace;
    let tracing_on = GpuTrace::enabled();
    let t_wall = std::time::Instant::now();

    std::thread::scope(|scope| -> anyhow::Result<()> {
        let mut gpus = Vec::with_capacity(workers);
        for w in 0..workers {
            // One session per head. Worker 0 borrows the ones `run` loaded.
            let encs: Vec<&CrfEncoderGpu> = match w {
                0 => encoders.to_vec(),
                _ => extra[w - 1].iter().collect(),
            };
            let rx = Arc::clone(&block_rx);
            gpus.push(scope.spawn(move || -> anyhow::Result<()> {
                loop {
                    // Held only across `recv`, never across the encode.
                    let t_wait = std::time::Instant::now();
                    let next = {
                        let guard = rx.lock().unwrap_or_else(|p| p.into_inner());
                        guard.recv()
                    };
                    if tracing_on {
                        GpuTrace::add(&trace.recv_blocked_ms, t_wait);
                    }
                    let Ok((per_head_windows, items)) = next else {
                        break;
                    };

                    // `calls[head][read]`, assembled into per-read `Calls`
                    // below. Transposing here rather than in the router keeps
                    // each head's batch contiguous for the device.
                    let mut per_head_calls: Vec<Vec<Call>> = Vec::with_capacity(n_heads);
                    for ((head, enc), windows) in heads.iter().zip(&encs).zip(&per_head_windows) {
                        // Encodes on the device, then fans the lattice decode
                        // back out across rayon. `None` windows never reach the
                        // device and come back `None`, so this stays aligned
                        // with `items`.
                        let t_enc = std::time::Instant::now();
                        let scored = match &head.chains {
                            Some(chains) => {
                                Some(enc.basecall_batch_with_refs(windows, chains).map_err(
                                    |e| anyhow::anyhow!("GPU encoder (worker {w}): {e}"),
                                )?)
                            }
                            None => None,
                        };
                        let seqs =
                            match &scored {
                                Some(_) => None,
                                None => Some(enc.basecall_batch(windows).map_err(|e| {
                                    anyhow::anyhow!("GPU encoder (worker {w}): {e}")
                                })?),
                            };
                        if tracing_on {
                            GpuTrace::add(&trace.encode_decode_ms, t_enc);
                        }
                        // 96 references x one wavefront alignment each is small
                        // next to the decode, but it is still per-read work
                        // worth fanning out.
                        let t_match = std::time::Instant::now();
                        per_head_calls.push(match (&scored, &seqs) {
                            (Some(scored), _) => scored
                                .par_iter()
                                .map(|s| {
                                    s.as_ref().map_or_else(Call::unclassified, |s| {
                                        call_barcode_scored(head, s)
                                    })
                                })
                                .collect(),
                            (None, Some(seqs)) => seqs
                                .par_iter()
                                .map(|seq| {
                                    seq.as_deref()
                                        .map_or_else(Call::unclassified, |s| call_barcode(head, s))
                                })
                                .collect(),
                            (None, None) => unreachable!("one of the two arms always ran"),
                        });
                        if tracing_on {
                            GpuTrace::add(&trace.match_ms, t_match);
                        }
                    }

                    let n = items.len() as u64;
                    let t_route = std::time::Instant::now();
                    for (i, ((read, chunks, run_infos), adapter_end)) in
                        items.into_iter().enumerate()
                    {
                        // `Calls::One` for a single axis so that path keeps the
                        // allocation profile it had before axes existed.
                        let calls = match n_heads {
                            1 => Calls::One(std::mem::replace(
                                &mut per_head_calls[0][i],
                                Call::unclassified(),
                            )),
                            _ => Calls::Many(
                                per_head_calls
                                    .iter_mut()
                                    .map(|c| std::mem::replace(&mut c[i], Call::unclassified()))
                                    .collect(),
                            ),
                        };
                        route(
                            routers,
                            class_tx,
                            read.for_writing(read.run_info_index),
                            calls,
                            adapter_end,
                            chunks,
                            run_infos,
                        );
                    }
                    if tracing_on {
                        GpuTrace::add(&trace.route_ms, t_route);
                    }
                    pb.inc(n);
                }
                Ok(())
            }));
        }

        // CPU prep. A send failure means the encoder thread is gone; stop
        // feeding and let the join below report why rather than masking it with
        // a channel error.
        let mut hung_up = false;
        // The gap between leaving this closure and re-entering it is the
        // consumer loop's `recv` — i.e. the producer waiting on the readers.
        let mut left_at: Option<std::time::Instant> = None;
        let t_producer = std::time::Instant::now();
        let drive = drive_blocks(
            &args.input,
            decode_bound(
                detector,
                heads.iter().any(|h| h.encoder.metadata().needs_full_read()),
            ),
            detector,
            |sigs, items| {
                if hung_up {
                    return;
                }
                if tracing_on {
                    match left_at {
                        Some(t) => GpuTrace::add(&trace.read_blocked_ms, t),
                        // First call: time since `drive_blocks` was entered.
                        None => GpuTrace::add(&trace.first_block_ms, t_producer),
                    }
                }
                let t_closure = std::time::Instant::now();
                // Detect over the whole block (one batched GPU CNN call), then
                // hand the encoder bounded sub-blocks — see `CRF_GPU_BLOCK`.
                let t_det = std::time::Instant::now();
                let bounds = detector.detect_batch_traced(
                    &sigs,
                    tracing_on.then_some((&trace.detect_prep_ms, &trace.detect_infer_ms)),
                );
                if tracing_on {
                    GpuTrace::add(&trace.detect_ms, t_det);
                }
                let mut rows = sigs.into_iter().zip(bounds).zip(items);
                loop {
                    let t_chunk = std::time::Instant::now();
                    let chunk: Vec<_> = rows.by_ref().take(gpu_block).collect();
                    if tracing_on {
                        GpuTrace::add(&trace.chunk_ms, t_chunk);
                    }
                    if chunk.is_empty() {
                        break;
                    }
                    let t_prep = std::time::Instant::now();
                    // One window set per head: `signal.chunk` and the
                    // standardisation constants are per bundle, so there is no
                    // shared tensor and each head gets its own pass.
                    let windows: Vec<Vec<Option<Vec<f32>>>> = heads
                        .iter()
                        .map(|head| {
                            let meta = head.encoder.metadata();
                            chunk
                                .par_iter()
                                .map(|((signal, (_s, adapter_end)), (read, _, _))| {
                                    let Some(adc) = signal.as_ref() else {
                                        Refusals::bump(&head.refusals.no_signal);
                                        return None;
                                    };
                                    if is_detect_error(*adapter_end) {
                                        Refusals::bump(&head.refusals.detector_error);
                                        return None;
                                    }
                                    let mut w = Vec::new();
                                    // Same conversion as the CPU path: only the
                                    // `chunk` samples ending at the anchor are
                                    // calibrated.
                                    match meta.prep_adc_into(
                                        adc,
                                        *adapter_end,
                                        read.calibration_offset,
                                        read.calibration_scale,
                                        &mut w,
                                    ) {
                                        Ok(()) => Some(w),
                                        Err(why) => {
                                            head.refusals.window(why);
                                            None
                                        }
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    if tracing_on {
                        GpuTrace::add(&trace.prep_ms, t_prep);
                    }
                    // Also frees this sub-block's decoded signal, on this
                    // thread, while the encoders wait behind it.
                    let t_drop = std::time::Instant::now();
                    let items: Vec<(BlockItem, usize)> = chunk
                        .into_iter()
                        .map(|((_, (_, adapter_end)), item)| (item, adapter_end))
                        .collect();
                    if tracing_on {
                        GpuTrace::add(&trace.drop_ms, t_drop);
                    }
                    let t_send = std::time::Instant::now();
                    let sent = block_tx.send((windows, items));
                    if tracing_on {
                        GpuTrace::add(&trace.send_blocked_ms, t_send);
                    }
                    if sent.is_err() {
                        hung_up = true;
                        return;
                    }
                }
                if tracing_on {
                    GpuTrace::add(&trace.closure_ms, t_closure);
                    left_at = Some(std::time::Instant::now());
                }
            },
        );
        if tracing_on {
            GpuTrace::add(&trace.producer_wall_ms, t_producer);
        }

        drop(block_tx);
        // An encoder's error is the root cause when the channel hung up, so
        // report it ahead of whatever `drive_blocks` returned.
        for (w, g) in gpus.into_iter().enumerate() {
            g.join()
                .map_err(|e| anyhow::anyhow!("GPU encoder worker {w} panicked: {e:?}"))??;
        }
        // The last parity check (#448) may still be in flight; under
        // `--device gpu` its verdict is the run's.
        for e in encoders.iter().copied().chain(extra.iter().flatten()) {
            e.finish_parity()
                .map_err(|e| anyhow::anyhow!("GPU encoder: {e}"))?;
        }
        if tracing_on {
            trace.report(t_wall.elapsed(), workers);
        }
        drive
    })
}

/// GBM counterpart to [`classify_one_cpu`]: fingerprint → GBM tree walk from a
/// decoded signal and precomputed boundaries. Returns `(barcode, confidence)`;
/// unfingerprintable reads route to `unclassified` (matching the SVM path).
/// Fingerprint one read for the GBM path. `None` when the adapter window is
/// empty or the read cannot produce a full-width fingerprint.
fn fingerprint_for_gbm(
    read: &ReadData,
    signal: &[i16],
    s: usize,
    e: usize,
    fp: FpParams,
) -> Option<Vec<f64>> {
    if e <= s || is_detect_error(e) {
        return None;
    }
    extract_fingerprint_from_signal(
        signal,
        s,
        e,
        fp.num_segments,
        fp.window_width,
        NormMethod::ZScore,
        read.read_id,
        fp.min_separation,
        fp.keep_last,
        false,
    )
    .map(|f| f.values)
}

/// GPU producer: parallel CPU prep (decode + detect + fingerprint) feeds a
/// dedicated GPU classify thread through a bounded channel, so the GPU is kept
/// continuously fed (double-buffered) rather than going idle between batches.
#[cfg(feature = "gpu")]
fn produce_gpu(
    args: &RunArgs,
    detector: &Detector,
    model: &DtwSvmModel,
    fp: FpParams,
    routers: &Routers,
    class_tx: Option<&ClassTx>,
    pb: &indicatif::ProgressBar,
) -> anyhow::Result<()> {
    use escapepod_signal::dtw::GpuDtwContext;

    type Meta = (
        ReadData,
        Vec<CompressedSignalChunk>,
        Arc<Vec<RunInfoData>>,
        usize,
    );
    type Block = (Vec<Vec<f64>>, Vec<Meta>);
    const GPU_BATCH: usize = 65_536;

    // Bounded so CPU prep stays ~2 blocks ahead of the GPU (double-buffering)
    // without unbounded memory.
    let (block_tx, block_rx) = std::sync::mpsc::sync_channel::<Block>(2);

    // GPU classify thread: pull blocks, classify, route. Runs concurrently with
    // CPU prep.
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let model_ref = &*model;
        let routers_ref = routers;
        let class_ref = class_tx;
        let gpu = scope.spawn(move || -> anyhow::Result<()> {
            let ctx = GpuDtwContext::new().map_err(|e| anyhow::anyhow!("GPU init: {e}"))?;
            for (fps, metas) in block_rx.iter() {
                let results = escapepod_demux::classify_with_svm_batch_gpu_with_ctx(
                    &ctx,
                    model_ref,
                    &fps,
                    escapepod_demux::DEFAULT_GPU_CHUNK_CELLS,
                )
                .map_err(|e| anyhow::anyhow!("GPU classify: {e}"))?;
                for ((read, chunks, run_infos, adapter_end), (_p, result)) in
                    metas.into_iter().zip(results)
                {
                    route(
                        routers_ref,
                        class_ref,
                        read,
                        Calls::One(Call::scoreless(
                            barcode_label(result.predicted_barcode),
                            result.confidence,
                        )),
                        adapter_end,
                        chunks,
                        run_infos,
                    );
                }
            }
            Ok(())
        });

        // CPU prep (parallel) — accumulate fingerprint blocks and push them.
        let mut fps: Vec<Vec<f64>> = Vec::with_capacity(GPU_BATCH);
        let mut metas: Vec<Meta> = Vec::with_capacity(GPU_BATCH);
        for path in &args.input {
            let reader = Reader::open(path)?;
            let run_infos = Arc::new(reader.run_infos().to_vec());
            for batch in reader.read_batches()? {
                let batch = batch?;
                let view = ReadsBatchView::new(&batch, false)?;
                let reads: Vec<ReadData> = (0..view.num_rows())
                    .filter_map(|row| super::utils::read_row_or_warn(&view, row))
                    .filter(|r| !r.signal_rows.is_empty())
                    .collect();

                // One sequential sweep pulls this read-batch's compressed signal
                // (see produce_cpu for why single-stream I/O beats per-worker
                // faulting on a network FS, #72), then the CPU prep parallelizes
                // over the in-memory chunks.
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

                type Prepped = (
                    ReadData,
                    Option<Vec<f64>>,
                    Vec<CompressedSignalChunk>,
                    usize,
                );
                // Windowed: decode once, batch-detect (GPU CNN = one call/window;
                // LLR / CPU-CNN = parallel per read), then parallel fingerprint.
                // A fingerprint head reads the adapter region itself, never the
                // read end.
                let decode_to = decode_bound(detector, false);
                for window in bulk.chunks(DETECT_WINDOW) {
                    let signals: Vec<Option<Vec<i16>>> = window
                        .par_iter()
                        .map(|(_, chunks)| super::utils::decode_chunks_to(chunks, decode_to))
                        .collect();
                    let bounds = detector.detect_batch(&signals);
                    detector.health.check()?;
                    let prepped: Vec<Option<Prepped>> = window
                        .par_iter()
                        .enumerate()
                        .map(|(k, (i, chunks))| -> Option<Prepped> {
                            let read = &reads[*i];
                            let signal = signals[k].as_ref()?;
                            let (s, e) = bounds[k];
                            let features = if e > s && !is_detect_error(e) {
                                extract_fingerprint_from_signal(
                                    signal,
                                    s,
                                    e,
                                    fp.num_segments,
                                    fp.window_width,
                                    NormMethod::ZScore,
                                    read.read_id,
                                    fp.min_separation,
                                    fp.keep_last,
                                    false,
                                )
                                .map(|f| f.values)
                            } else {
                                None
                            };
                            Some((
                                read.for_writing(read.run_info_index),
                                features,
                                chunks.clone(),
                                e,
                            ))
                        })
                        .collect();
                    pb.inc(window.len() as u64);

                    for (read, fp_opt, chunks, adapter_end) in prepped.into_iter().flatten() {
                        match fp_opt {
                            Some(values) => {
                                fps.push(values);
                                metas.push((read, chunks, run_infos.clone(), adapter_end));
                            }
                            None => route(
                                routers,
                                class_tx,
                                read,
                                Calls::One(Call::unclassified()),
                                adapter_end,
                                chunks,
                                run_infos.clone(),
                            ),
                        }
                    }
                    if fps.len() >= GPU_BATCH {
                        let block = (std::mem::take(&mut fps), std::mem::take(&mut metas));
                        block_tx
                            .send(block)
                            .map_err(|_| anyhow::anyhow!("GPU thread hung up"))?;
                    }
                }
            }
        }
        if !fps.is_empty() {
            let _ = block_tx.send((fps, metas));
        }
        drop(block_tx);
        gpu.join()
            .map_err(|e| anyhow::anyhow!("GPU thread panicked: {e:?}"))?
    })
}

/// Per-barcode writer thread: lazily create the output POD5 on the first read
/// (so empty barcodes produce no file), block-copy each read, remap run_info.
fn writer_thread(
    rx: std::sync::mpsc::Receiver<Routed>,
    path: &Path,
    predefined: PredefinedDictionaries,
) -> anyhow::Result<usize> {
    let mut writer: Option<Writer> = None;
    let mut ri_index: HashMap<String, u32> = HashMap::new();
    let mut count = 0usize;
    for Routed {
        read,
        chunks,
        run_infos,
    } in rx.iter()
    {
        let w = match writer.as_mut() {
            Some(w) => w,
            None => {
                // Raise only the *signal* batch size. At the writer's default
                // of 100 it flushes a signal batch every 100 reads, rebuilding
                // the Arrow schema and emitting an IPC message + footer entry
                // each time, which every downstream reader then pays for.
                //
                // The *reads* batch size stays at the library default of
                // 1,000, because demux shards its readers by batch index: a
                // split output with few batches is one this very pipeline
                // cannot parallelise when it reads it back (#297).
                let opts = WriterOptions {
                    predefined_dictionaries: Some(predefined.clone()),
                    signal_batch_size: 1_000,
                    ..Default::default()
                };
                writer = Some(Writer::create(path, opts)?);
                writer.as_mut().unwrap()
            }
        };
        let src = &run_infos[read.run_info_index as usize];
        let widx = match ri_index.get(&src.acquisition_id) {
            Some(&i) => i,
            None => {
                let i = w.add_run_info(src.clone())?;
                ri_index.insert(src.acquisition_id.clone(), i);
                i
            }
        };
        w.add_read_with_compressed_signal(read.for_writing(widx), &chunks)?;
        count += 1;
    }
    if let Some(w) = writer {
        w.finish()?;
    }
    Ok(count)
}

/// What `--annotate` records in the sidecar, accumulated by the classifications
/// writer thread as rows go past.
///
/// Sidecar-only demux writes no CSV, so without this the lattice scores would
/// be computed and then dropped on exactly the runs that have nowhere else to
/// keep them (#241).
///
/// Struct of arrays: one `index` (read id to slot) shared by every column, and
/// each axis's columns are plain `Vec`s indexed by slot. Five `HashMap<Uuid,_>`
/// per axis held the 16-byte id five times over, ~40 B per entry each — ~10 GB
/// at 57 M reads with `--ref-scores` (#468).
#[derive(Default)]
struct Collected {
    /// Read id to slot in every column below. Slots are handed out in arrival
    /// order; a repeated id reuses its slot, as the maps it replaces overwrote.
    index: HashMap<Uuid, u32>,
    /// One entry per axis, in head order.
    axes: Vec<CollectedAxis>,
}

/// One axis's accumulated calls.
#[derive(Default)]
struct CollectedAxis {
    /// The sidecar column this axis is written to.
    name: String,
    /// Distinct barcode labels, indexed by the codes in `barcode`.
    labels: Vec<String>,
    /// Reverse of `labels`, for interning.
    label_ids: HashMap<String, u32>,
    /// Per slot, an index into `labels` — never the label itself. This column
    /// lives for the whole run (sidecars are written once every input has been
    /// classified), so a `String` per read to say `nbc07` is one 32-byte heap
    /// chunk per read for one of sixteen values: ~4 GB at 57 M reads, which is
    /// most of a demux job's non-reclaimable memory. Same reasoning as
    /// [`CollectedScores::best`], which has always done this.
    barcode: Vec<u32>,
    /// Only populated under `--ref-scores`.
    crf: Option<CollectedScores>,
}

/// The lattice columns, held as reference *indices* for `crf_best` and resolved
/// to names once at the end — a million short `String`s to say `nbc07` is a
/// million allocations for sixteen distinct values.
#[derive(Default)]
struct CollectedScores {
    names: Vec<String>,
    /// Per slot; [`ABSENT_CODE`] for a read that never decoded.
    best: Vec<u32>,
    /// Per slot; [`ABSENT_SCORE`] where there is no value.
    logp: Vec<f32>,
    margin: Vec<f32>,
    mean_logpost: Vec<f32>,
}

impl CollectedScores {
    /// A new slot, empty in every column.
    fn grow(&mut self) {
        self.best.push(ABSENT_CODE);
        self.logp.push(ABSENT_SCORE);
        self.margin.push(ABSENT_SCORE);
        self.mean_logpost.push(ABSENT_SCORE);
    }
}

impl CollectedAxis {
    /// Intern a barcode label, returning its code.
    ///
    /// Borrowed, not owned: the hit path is every read after the first of each
    /// label and now allocates nothing at all, where taking a `String` meant
    /// the caller allocated one per read for this function to drop.
    fn intern(&mut self, label: &str) -> u32 {
        if let Some(&id) = self.label_ids.get(label) {
            return id;
        }
        let id = self.labels.len() as u32;
        self.labels.push(label.to_string());
        self.label_ids.insert(label.to_string(), id);
        id
    }

    /// How many reads each label got, as `(label, count)`.
    ///
    /// The sidecar-only summary needs this and nothing else from the map, so it
    /// is tallied over the codes rather than by cloning the map — which at one
    /// entry per read was the single largest allocation in the run.
    fn label_counts(&self) -> Vec<(String, usize)> {
        let mut counts = vec![0usize; self.labels.len()];
        for &code in &self.barcode {
            counts[code as usize] += 1;
        }
        let mut out: Vec<(String, usize)> = self
            .labels
            .iter()
            .cloned()
            .zip(counts)
            .filter(|&(_, n)| n > 0)
            .collect();
        out.sort();
        out
    }

    /// This axis's sidecar columns, in write order.
    ///
    /// Both label columns hand over codes plus a dictionary rather than a
    /// `String` per read: materializing them here would put back, all at once
    /// and for every column simultaneously, exactly the allocation the codes
    /// exist to avoid.
    fn into_columns(self, sole: bool, index: &Arc<HashMap<Uuid, u32>>) -> Vec<ColumnWrite> {
        let mut out = vec![ColumnWrite {
            name: self.name.clone(),
            values: ColumnValues::LabelCodesIndexed {
                dictionary: self.labels,
                index: Arc::clone(index),
                codes: self.barcode,
            },
        }];
        let Some(crf) = self.crf else { return out };
        // A single-axis run keeps the historical unprefixed score columns, so
        // every sidecar and every reader of one written before axes existed is
        // untouched; only a multi-axis run has two sets to tell apart.
        let col = |suffix: &str| match sole {
            true => suffix.to_string(),
            false => format!("{}_{suffix}", self.name),
        };
        out.push(ColumnWrite {
            name: col("crf_best"),
            values: ColumnValues::LabelCodesIndexed {
                dictionary: crf.names,
                index: Arc::clone(index),
                codes: crf.best,
            },
        });
        for (suffix, values) in [
            ("crf_logp", crf.logp),
            ("crf_margin", crf.margin),
            ("mean_logpost", crf.mean_logpost),
        ] {
            out.push(ColumnWrite {
                name: col(suffix),
                values: ColumnValues::ScoresIndexed {
                    index: Arc::clone(index),
                    values,
                },
            });
        }
        out
    }
}

impl Collected {
    /// Every axis's sidecar columns, in head order.
    fn into_columns(self) -> Vec<ColumnWrite> {
        let sole = self.axes.len() == 1;
        let index = Arc::new(self.index);
        self.axes
            .into_iter()
            .flat_map(|a| a.into_columns(sole, &index))
            .collect()
    }

    /// Record one read's calls, one per axis in head order.
    fn record<'a>(&mut self, read_id: Uuid, calls: impl Iterator<Item = &'a Call>) {
        let next = self.index.len() as u32;
        let slot = *self.index.entry(read_id).or_insert(next) as usize;
        let fresh = slot == next as usize;
        for (dst, call) in self.axes.iter_mut().zip(calls) {
            let code = dst.intern(&call.barcode);
            if fresh {
                dst.barcode.push(code);
                if let Some(s) = dst.crf.as_mut() {
                    s.grow();
                }
            } else {
                dst.barcode[slot] = code;
            }
            // Recorded for gated reads too, matching the CSV: a sidecar
            // that says `unclassified` should still say what it was
            // rejected for. A repeated id keeps the earlier scores where this
            // call has none, as the per-column maps did.
            if let (Some(scores), Some(c)) = (dst.crf.as_mut(), call.crf) {
                scores.best[slot] = c.best;
                scores.logp[slot] = c.logp;
                if let Some(m) = c.margin {
                    scores.margin[slot] = m;
                }
                scores.mean_logpost[slot] = c.mean_logpost;
            }
        }
    }
}

/// What the output side needs to know about one axis.
///
/// `ref_names` is the axis's reference panel, empty unless that head scores
/// (`--ref-scores`). It is both the lookup that turns a `crf_best` index back
/// into a name and, by being non-empty, the thing that says to emit the score
/// columns at all.
struct AxisOut {
    name: String,
    ref_names: Vec<String>,
}

/// The classifications CSV header for these axes.
///
/// One axis keeps the historical `barcode,confidence[,crf_*]` spelling
/// verbatim, so existing consumers of this CSV are untouched; several need
/// each column to say which axis it belongs to. `adapter_end` comes last, and
/// only when a boundary detector ran: consumers read this file by column name,
/// so a trailing column is the one addition that cannot shift anything.
fn class_header(axes: &[AxisOut], with_adapter_end: bool) -> String {
    let sole = axes.len() == 1;
    let mut header = String::from("read_id");
    for axis in axes {
        if sole {
            header.push_str(",barcode,confidence");
        } else {
            header.push_str(&format!(",{0},{0}_confidence", axis.name));
        }
        if !axis.ref_names.is_empty() {
            for suffix in ["crf_logp", "crf_margin", "crf_best", "mean_logpost"] {
                header.push(',');
                if sole {
                    header.push_str(suffix);
                } else {
                    header.push_str(&format!("{}_{suffix}", axis.name));
                }
            }
        }
    }
    if with_adapter_end {
        header.push_str(",adapter_end");
    }
    header
}

/// Optional classifications-CSV writer thread. With `collect` it also
/// accumulates what the `--annotate` sidecar write records, returned through
/// the join handle. `with_adapter_end` adds the detector's `adapter_end` as
/// the last CSV column — see [`class_header`].
#[allow(clippy::type_complexity)]
fn spawn_class_writer(
    path: Option<&Path>,
    collect: bool,
    axes: Vec<AxisOut>,
    with_adapter_end: bool,
) -> anyhow::Result<(
    Option<ClassTx>,
    Option<std::thread::JoinHandle<anyhow::Result<Option<Collected>>>>,
)> {
    if path.is_none() && !collect {
        return Ok((None, None));
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<ClassRow>(16_384);
    let path = path.map(Path::to_path_buf);
    let handle = std::thread::spawn(move || -> anyhow::Result<Option<Collected>> {
        use std::io::Write;
        // Whether an axis scores is a property of its head, not of a read, so
        // the header is settled once here rather than per row.
        let mut writer = match &path {
            Some(path) => {
                let file = std::fs::File::create(path)?;
                let mut w = std::io::BufWriter::with_capacity(256 * 1024, file);
                writeln!(w, "{}", class_header(&axes, with_adapter_end))?;
                Some(w)
            }
            None => None,
        };
        let mut collected = collect.then(|| Collected {
            index: HashMap::new(),
            axes: axes
                .iter()
                .map(|axis| CollectedAxis {
                    name: axis.name.clone(),
                    crf: (!axis.ref_names.is_empty()).then(|| CollectedScores {
                        names: axis.ref_names.clone(),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
        });
        for row in rx.iter() {
            let ClassRow {
                read_id,
                calls,
                adapter_end,
            } = row;
            if let Some(w) = &mut writer {
                write!(w, "{read_id}")?;
                for (axis, call) in axes.iter().zip(calls.iter()) {
                    write!(w, ",{},{:.6}", call.barcode, call.confidence)?;
                    if axis.ref_names.is_empty() {
                        continue;
                    }
                    // Empty rather than absent for a read that never decoded:
                    // the column count has to stay constant, and a zero would
                    // read as a confident score of 1.0.
                    match call.crf {
                        Some(c) => write!(
                            w,
                            ",{:.4},{},{},{:.4}",
                            c.logp,
                            c.margin.map(|m| format!("{m:.4}")).unwrap_or_default(),
                            axis.ref_names
                                .get(c.best as usize)
                                .map_or("", String::as_str),
                            c.mean_logpost,
                        )?,
                        None => write!(w, ",,,,")?,
                    }
                }
                if with_adapter_end {
                    // Empty for a detector error: `0` would read as the
                    // detector's own "no adapter" answer (#445).
                    if is_detect_error(adapter_end) {
                        write!(w, ",")?;
                    } else {
                        write!(w, ",{adapter_end}")?;
                    }
                }
                writeln!(w)?;
            }
            if let Some(out) = &mut collected {
                out.record(read_id, calls.iter());
            }
        }
        if let Some(w) = &mut writer {
            w.flush()?;
        }
        Ok(collected)
    });
    Ok((Some(tx), Some(handle)))
}

/// Build the adapter detector: the model bundle's pinned choice, or an explicit
/// `--method`, and an error rather than a silent guess when neither says.
///
/// `pin` is the detector a CRF bundle declares itself calibrated against
/// (`(method, Some(onnx_path))`). The training window is defined relative to
/// that detector's `adapter_end`, so a pin is a hard requirement rather than a
/// preference.
///
/// LLR is never inferred. It costs 17.2 points of barcode recall against the
/// same classifier and fails silently (escapepod-models#16), so it has to be
/// asked for by name. Explicit `--method` overrides a pin — that has to stay
/// possible to evaluate a new boundary model — except that a bundle pinning
/// `cnn` refuses the downgrade, which is #16's runtime guard.
/// What a CRF bundle pins for boundary detection, lifted out of the sidecar
/// with the ONNX path resolved against the bundle directory.
struct BoundaryPin {
    method: String,
    onnx: Option<PathBuf>,
    input: Option<escapepod_demux::crf::BoundaryInputSpec>,
    sha256: Option<String>,
}

impl BoundaryPin {
    /// Whether two bundles ask for the same detector, closely enough that one
    /// detection pass serves both.
    ///
    /// Compared on what changes the *answer*: the method, the exact weights,
    /// and the input geometry. Deliberately not the ONNX **path** — two bundles
    /// legitimately ship their own copy of the same detector (every published
    /// one carries `adapter_rna004.onnx`, byte-identical), and the sha256 is
    /// what says whether those copies agree. A bundle that declares no sha256
    /// falls back to the path, which is the strictest check still available.
    fn agrees_with(&self, other: &Self) -> bool {
        if self.method != other.method {
            return false;
        }
        // `BoundaryInputSpec` is a plain field bag; differing `max_obs_trace`
        // alone changes how much signal is decoded per read.
        let same_input = match (&self.input, &other.input) {
            (Some(a), Some(b)) => {
                a.min_obs_adapter == b.min_obs_adapter
                    && a.max_obs_trace == b.max_obs_trace
                    && a.downscale_factor == b.downscale_factor
                    && a.input_len == b.input_len
                    && a.pad_value == b.pad_value
            }
            (None, None) => true,
            // One declares the contract and one does not. They may well be the
            // same model, but nothing here says so.
            _ => false,
        };
        if !same_input {
            return false;
        }
        match (&self.sha256, &other.sha256) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => self.onnx == other.onnx,
        }
    }
}

fn build_detector(
    args: &RunArgs,
    pin: Option<BoundaryPin>,
    device: crate::device::Device,
    needs_boundary: bool,
) -> anyhow::Result<Detector> {
    // `--device gpu` is a requirement, not a preference: a detector error then
    // aborts the run instead of becoming a plausible `unclassified` (#445).
    let strict = matches!(device, crate::device::Device::Gpu);
    if !needs_boundary {
        // Refuse rather than ignore. `--method cnn` here would build a detector
        // whose `signal_decode_bound` truncates each read to its leading 16 000
        // samples, and a read-end model would then window "the read end" at
        // sample 16 000 — running, and wrong, with nothing to show for it.
        if args.method.is_some() {
            anyhow::bail!(
                "--method is not applicable: this model anchors its window on the read \
                 end and consumes no boundary detector. Passing one would also bound how \
                 much of each read is decoded, which moves where the read ends."
            );
        }
        #[cfg(feature = "cnn-detect")]
        if args.cnn_model.is_some() {
            anyhow::bail!(
                "--cnn-model is not applicable: this model anchors its window on the \
                 read end and consumes no boundary detector."
            );
        }
        info!(
            "{} none (this model anchors its window on the read end)",
            style::label("Adapter detection:")
        );
        return Ok(Detector::new(DetectorKind::None, false));
    }
    let (pinned_method, pinned_onnx, pinned_input, pinned_sha) = match pin {
        Some(p) => (Some(p.method), p.onnx, p.input, p.sha256),
        None => (None, None, None, None),
    };
    let pinned_method = pinned_method.as_deref();
    let method = match (args.method.as_deref(), pinned_method) {
        (Some("llr"), Some("cnn")) => anyhow::bail!(
            "this model is calibrated against CNN adapter boundaries and refuses \
             `--method llr`: LLR costs 17.2 points of barcode recall on the same \
             classifier (0.9928 -> 0.8196) and fails silently. Drop `--method llr`, \
             or use a model that does not pin a detector."
        ),
        (Some(m), _) => m,
        (None, Some(m)) => m,
        (None, None) => anyhow::bail!(
            "--method {{cnn,llr}} is required: this model does not pin a boundary \
             detector, and LLR is never chosen for you. Use `--method cnn --cnn-model \
             <FILE>` for the accuracy the shipped barcode models were measured at, or \
             `--method llr` to opt into the classical detector (17.2 points worse on \
             barcode recall — escapepod-models#16)."
        ),
    };
    match method {
        "llr" => {
            // Not a placement: LLR is a CPU changepoint search with no device
            // path, so there is nothing for `place` to decide.
            crate::device::note_cpu_only(
                device,
                "`--method llr`",
                "the LLR detector has no GPU path. `--method cnn` is the detector \
                 that runs on the device, and it is also the one the shipped barcode \
                 models were measured against.",
            );
            Ok(Detector::new(
                DetectorKind::Llr {
                    min_adapter: args.min_adapter,
                    border_trim: args.border_trim,
                    downscale: args.downscale.max(1),
                },
                strict,
            ))
        }
        "cnn" => {
            #[cfg(feature = "cnn-detect")]
            {
                // Decided before the ONNX file is opened so the CPU-cost warning
                // lands at second one, not after a 37-minute run (#270).
                let on_gpu =
                    crate::device::place_and_report(device, crate::device::Stage::CnnDetect)?
                        .is_gpu();
                let path = args
                    .cnn_model
                    .as_ref()
                    .or(pinned_onnx.as_ref())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "--method cnn requires --cnn-model <FILE> (this model bundle \
                             does not ship a boundary model)"
                        )
                    })?;
                // The bundle names the exact bytes it pinned; refuse to run
                // different ones (a truncated fetch, a hand-edited bundle).
                // Only when the pinned file is what loads — an explicit
                // --cnn-model already chose different weights deliberately.
                #[cfg(feature = "model-fetch")]
                if args.cnn_model.is_none()
                    && let (Some(expect), Some(p)) = (pinned_sha.as_deref(), pinned_onnx.as_ref())
                {
                    verify_pinned_sha256(p, expect)?;
                }
                #[cfg(not(feature = "model-fetch"))]
                if pinned_sha.is_some() && args.cnn_model.is_none() {
                    tracing::warn!(
                        "the bundle declares its pinned boundary model's sha256, but this \
                         build lacks `model-fetch` and cannot verify it"
                    );
                }
                // Prep with the geometry the bundle declares for its pinned
                // model (#187) — but only when that model is what's running.
                // An explicit --cnn-model is a different set of weights, whose
                // geometry the bundle cannot speak for; those get the legacy
                // defaults, as does a bundle from before the contract existed
                // (the defaults are what its model trained with).
                let config = match (&args.cnn_model, pinned_input) {
                    (None, Some(spec)) => {
                        escapepod_demux::AdapterCnnConfig::from_bundle_input(&spec)
                            .map_err(|e| anyhow::anyhow!("bundle boundary.input: {e}"))?
                    }
                    _ => escapepod_demux::AdapterCnnConfig::default(),
                };
                // GPU detection is one batched onnxruntime call per block.
                #[cfg(feature = "gpu")]
                if on_gpu {
                    return Ok(Detector::new(
                        DetectorKind::CnnGpu(Box::new(
                            escapepod_demux::AdapterCnnGpu::load_with_config(path, config)
                                .map_err(|e| anyhow::anyhow!("loading CNN model on GPU: {e}"))?,
                        )),
                        strict,
                    ));
                }
                // True only on the branch above, which returned. Reading it
                // here keeps the binding live in a `cnn-detect`-without-`gpu`
                // build and states the invariant in one place.
                debug_assert!(!on_gpu, "GPU detection reached the CPU loader");
                Ok(Detector::new(
                    DetectorKind::Cnn(Box::new(
                        escapepod_demux::AdapterCnn::load_with_config(path, config)
                            .map_err(|e| anyhow::anyhow!("loading CNN model: {e}"))?,
                    )),
                    strict,
                ))
            }
            #[cfg(not(feature = "cnn-detect"))]
            {
                let _ = (pinned_onnx, pinned_input, pinned_sha, device);
                anyhow::bail!("--method cnn requires a build with `--features cnn-detect`")
            }
        }
        other => anyhow::bail!("unknown --method `{other}`; expected `llr` or `cnn`"),
    }
}

/// Refuse to run pinned boundary weights whose bytes are not the ones the
/// bundle was built with. The pinned copy is the one bundle file the registry
/// manifest does not hash, which is why the sidecar declares it
/// (escapepod-models#56); a mismatch means a corrupt or edited bundle, and
/// running it anyway would silently degrade every downstream barcode call.
#[cfg(all(feature = "cnn-detect", feature = "model-fetch"))]
fn verify_pinned_sha256(path: &Path, expect: &str) -> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("reading pinned boundary model {}: {e}", path.display()))?;
    // Same formatting as models.rs::sha256_hex, not a call to it: that helper
    // sits behind `demux-models`, a feature this path does not otherwise need.
    let digest = Sha256::digest(&bytes);
    let mut got = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(got, "{b:02x}");
    }
    if !got.eq_ignore_ascii_case(expect) {
        anyhow::bail!(
            "pinned boundary model {} hashes {got} but the bundle declares {expect}: the \
             bundle is corrupt or was edited after it was built; re-fetch it (`escpod demux \
             models fetch`)",
            path.display()
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cnn-detect", feature = "model-fetch"))]
mod pinned_sha_tests {
    use super::*;

    #[test]
    fn verify_accepts_the_built_bytes_and_refuses_others() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("adapter.onnx");
        std::fs::write(&p, b"weights").unwrap();

        // sha256("weights"), computed independently of the code under test.
        let expect = "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c";
        verify_pinned_sha256(&p, expect).expect("matching bytes verify");
        verify_pinned_sha256(&p, &expect.to_uppercase()).expect("hex case is not a mismatch");

        let err = verify_pinned_sha256(&p, "deadbeef")
            .unwrap_err()
            .to_string();
        assert!(err.contains("declares deadbeef"), "unhelpful error: {err}");

        let err = verify_pinned_sha256(&dir.path().join("missing.onnx"), expect)
            .unwrap_err()
            .to_string();
        assert!(err.contains("reading pinned boundary model"), "{err}");
    }
}

#[derive(Default)]
struct DemuxSummary {
    per_barcode: Vec<(String, usize)>,
    /// Per CRF axis, why its reads went `unclassified`: `(axis, [(reason,
    /// count)])`, reasons with a zero count already dropped. Empty for the
    /// fingerprint heads, which have no window rules to report on.
    refusals: Vec<(String, Vec<(String, usize)>)>,
    /// How many axes the rows span. Above one the counts are per axis, so they
    /// sum to `reads x axes` and a single "total reads" line over them would be
    /// a multiple of the run's actual read count.
    axes: usize,
    /// Whether the counts came from POD5 writer threads (so "file(s)" is
    /// literal) or from the sidecar collector (where nothing was written).
    wrote_files: bool,
}

fn print_summary(summary: &DemuxSummary) {
    // Styled multi-line report; gate on verbosity instead of per-line tracing events.
    if tracing::enabled!(tracing::Level::INFO) {
        let total: usize = summary.per_barcode.iter().map(|(_, n)| n).sum();
        println!("\n{}", style::action("Demux summary:"));
        for (barcode, n) in &summary.per_barcode {
            println!("  {} {}", style::label(barcode), style::count(*n));
        }
        for line in refusal_lines(&summary.refusals, summary.axes > 1) {
            println!("{line}");
        }
        let labels = summary.per_barcode.len();
        match (summary.axes > 1, summary.wrote_files) {
            // Per-axis counts: report the reads once and the labels per axis,
            // rather than a total that double-counts every read.
            (true, _) => println!(
                "{} {} reads x {} axes across {} labels",
                style::action("Total:"),
                style::count(total / summary.axes.max(1)),
                summary.axes,
                labels,
            ),
            (false, true) => println!(
                "{} {} reads across {} barcode file(s)",
                style::action("Total:"),
                style::count(total),
                labels,
            ),
            (false, false) => println!(
                "{} {} reads across {} label(s)",
                style::action("Total:"),
                style::count(total),
                labels,
            ),
        }
    }
}

/// The `unclassified` breakdown under the barcode table: one line per
/// `(axis, reason)`, the axis named only when there are several.
///
/// Plain text rather than styled, and a function rather than inline in
/// `print_summary`, so the exact wording is pinned by a test — this is the
/// line a pipeline greps to decide whether a bundle's window rules are worth
/// revisiting.
fn refusal_lines(refusals: &[(String, Vec<(String, usize)>)], name_axes: bool) -> Vec<String> {
    let mut out = Vec::new();
    if refusals.is_empty() {
        return out;
    }
    out.push("  unclassified, by reason:".to_string());
    for (axis, reasons) in refusals {
        for (reason, n) in reasons {
            if name_axes {
                out.push(format!("    {axis}: {reason} {n}"));
            } else {
                out.push(format!("    {reason} {n}"));
            }
        }
    }
    out
}

/// Which heads `--boundary-margin` / `--clamp-max-shift` reach.
///
/// Both describe how far a window may sit from a *detector's* `adapter_end`,
/// so a read-end head has nothing for them to relax. With only such models the
/// flags are refused — accepting them would print a "Boundary margin:" line
/// for a bound that never runs. In a run that also has heads with a detector
/// the flags go to those, and the read-end heads are named as ignoring them:
/// refusing there made the flags unusable on any dual-indexed library, which
/// is exactly where a bundle that declares no margin of its own needs them
/// (#323).
#[cfg(feature = "crf-decode")]
#[derive(Debug, Default, PartialEq, Eq)]
struct WindowFlagScope {
    /// Heads the overrides apply to.
    applies: Vec<String>,
    /// Read-end heads that ignore them.
    ignored: Vec<String>,
}

#[cfg(feature = "crf-decode")]
impl WindowFlagScope {
    /// Decide from the command line and each bundle's sidecar, warning once for
    /// the heads that ignore the flags. Loads no encoder.
    fn plan(args: &RunArgs, specs: &[ModelSpec], names: &[String]) -> anyhow::Result<Self> {
        let given: Vec<&str> = [
            ("--boundary-margin", args.boundary_margin.is_some()),
            ("--clamp-max-shift", args.clamp_max_shift.is_some()),
        ]
        .into_iter()
        .filter_map(|(flag, given)| given.then_some(flag))
        .collect();
        if given.is_empty() {
            return Ok(Self::default());
        }
        let mut heads = Vec::with_capacity(specs.len());
        for (spec, name) in specs.iter().zip(names) {
            // The fingerprint heads never had these flags; they are ignored
            // there as before and are not what this decides.
            let Some(dir) = crf_bundle_dir(&spec.path) else {
                continue;
            };
            let meta = CrfMetadata::load(dir.join("metadata.json"))?;
            heads.push((name.clone(), meta.needs_boundary()));
        }
        let scope = Self::resolve(&given, heads)?;
        if !scope.ignored.is_empty() {
            tracing::warn!(
                "{} appl{} to {}; {} anchor{} on the read end and ignore{} {}",
                given.join(" and "),
                if given.len() == 1 { "ies" } else { "y" },
                scope.applies.join(", "),
                scope.ignored.join(", "),
                if scope.ignored.len() == 1 { "s" } else { "" },
                if scope.ignored.len() == 1 { "s" } else { "" },
                if given.len() == 1 { "it" } else { "them" },
            );
        }
        Ok(scope)
    }

    /// The decision itself, over `(head, has a boundary detector)` pairs — pure,
    /// so it is testable without bundles on disk.
    fn resolve(given: &[&str], heads: Vec<(String, bool)>) -> anyhow::Result<Self> {
        let (applies, ignored): (Vec<_>, Vec<_>) = heads
            .into_iter()
            .partition(|(_, has_boundary)| *has_boundary);
        let applies: Vec<String> = applies.into_iter().map(|(name, _)| name).collect();
        let ignored: Vec<String> = ignored.into_iter().map(|(name, _)| name).collect();
        if applies.is_empty() && !ignored.is_empty() {
            anyhow::bail!(
                "{} {} not applicable: {} anchors its window on the read end, so no \
                 boundary margin or window shift is involved.",
                given.join(" and "),
                if given.len() == 1 { "is" } else { "are" },
                if ignored.len() == 1 {
                    "this model"
                } else {
                    "every model given"
                },
            );
        }
        Ok(Self { applies, ignored })
    }

    fn applies_to(&self, head: &str) -> bool {
        self.applies.iter().any(|h| h == head)
    }
}

#[cfg(test)]
mod window_rule_tests {
    use super::{AxisOut, class_header, refusal_lines};

    fn axis(name: &str, scored: bool) -> AxisOut {
        AxisOut {
            name: name.to_string(),
            ref_names: if scored {
                vec!["a".to_string(), "b".to_string()]
            } else {
                Vec::new()
            },
        }
    }

    /// `adapter_end` is a trailing column, present only when a detector ran,
    /// and the historical single-axis spelling stays byte-identical without it.
    #[test]
    fn adapter_end_is_a_trailing_column() {
        assert_eq!(
            class_header(&[axis("barcode", false)], false),
            "read_id,barcode,confidence"
        );
        assert_eq!(
            class_header(&[axis("barcode", false)], true),
            "read_id,barcode,confidence,adapter_end"
        );
        assert_eq!(
            class_header(&[axis("barcode", true)], true),
            "read_id,barcode,confidence,crf_logp,crf_margin,crf_best,mean_logpost,adapter_end"
        );
        assert_eq!(
            class_header(&[axis("ldx", false), axis("fdx", true)], true),
            "read_id,ldx,ldx_confidence,fdx,fdx_confidence,fdx_crf_logp,fdx_crf_margin,\
             fdx_crf_best,fdx_mean_logpost,adapter_end"
        );
    }

    /// The breakdown names the axis only when there are several, and prints
    /// nothing at all when nothing was refused.
    #[test]
    fn refusal_lines_name_axes_only_when_several() {
        assert!(refusal_lines(&[], true).is_empty());
        let one = vec![(
            "barcode".to_string(),
            vec![("adapter_end within the boundary margin".to_string(), 7)],
        )];
        assert_eq!(
            refusal_lines(&one, false),
            [
                "  unclassified, by reason:",
                "    adapter_end within the boundary margin 7"
            ]
        );
        let two = vec![
            (
                "ldx".to_string(),
                vec![("read shorter than the window".to_string(), 1)],
            ),
            (
                "fdx".to_string(),
                vec![("read shorter than the window".to_string(), 2)],
            ),
        ];
        assert_eq!(
            refusal_lines(&two, true),
            [
                "  unclassified, by reason:",
                "    ldx: read shorter than the window 1",
                "    fdx: read shorter than the window 2"
            ]
        );
    }

    /// The flags go to the heads with a detector and are refused only when no
    /// head has one — the case the original single-model refusal was for.
    #[cfg(feature = "crf-decode")]
    #[test]
    fn window_flags_scope_to_boundary_heads() {
        use super::WindowFlagScope;
        let scope = WindowFlagScope::resolve(
            &["--clamp-max-shift"],
            vec![("ldx".to_string(), true), ("fdx".to_string(), false)],
        )
        .unwrap();
        assert_eq!(scope.applies, ["ldx"]);
        assert_eq!(scope.ignored, ["fdx"]);
        assert!(scope.applies_to("ldx"));
        assert!(!scope.applies_to("fdx"));

        let err = WindowFlagScope::resolve(
            &["--boundary-margin", "--clamp-max-shift"],
            vec![("fdx".to_string(), false)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--boundary-margin and --clamp-max-shift are not applicable"),
            "{err}"
        );
        assert!(
            err.contains("this model anchors its window on the read end"),
            "{err}"
        );

        // Two read-end heads: still refused, and the wording says so.
        let err = WindowFlagScope::resolve(
            &["--clamp-max-shift"],
            vec![("a".to_string(), false), ("b".to_string(), false)],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("every model given anchors"), "{err}");

        // No CRF head at all (fingerprint models): nothing to scope, nothing refused.
        assert_eq!(
            WindowFlagScope::resolve(&["--clamp-max-shift"], Vec::new()).unwrap(),
            WindowFlagScope::default()
        );
    }
}

#[cfg(all(test, feature = "gpu"))]
mod gpu_placement_tests {
    use super::{crf_encoder_devices, crf_gpu_workers};

    /// The encoder pool spans every visible device; detection shares device 0.
    ///
    /// This replaces a test that pinned the opposite, so the policy could not
    /// change silently. It has now changed twice: to this, then back, then to
    /// this again. The middle step was reverted on an A/B run against a file
    /// that left the GPUs 5-10% busy, which cannot measure GPU placement at
    /// all. On real input the reservation leaves device 0 at 12% busy and
    /// costs 1.69x at two cards (#297) — see `crf_encoder_devices`.
    #[test]
    fn every_visible_device_encodes() {
        assert_eq!(crf_encoder_devices(1), vec![0]);
        // The row that mattered: a second GPU adds encoder capacity rather
        // than only offloading detection.
        assert_eq!(crf_encoder_devices(2), vec![0, 1]);
        assert_eq!(crf_encoder_devices(4), vec![0, 1, 2, 3]);
        // A zero count can only come from a failed probe; never hand back an
        // empty pool, since the caller indexes into it.
        assert_eq!(crf_encoder_devices(0), vec![0]);
    }

    /// The pool must divide evenly over the devices it is spread across, or the
    /// per-device row budget is computed against the wrong denominator.
    #[test]
    fn workers_spread_evenly_over_the_encoder_devices() {
        // Presence check only (test skip guard) — the real read is
        // `escapepod_signal::pod5::env::positive_usize` above.
        #[allow(clippy::disallowed_methods)]
        if std::env::var("ESCAPEPOD_CRF_GPU_WORKERS").is_ok() {
            return;
        }
        for visible in [1usize, 2, 4] {
            let devices = crf_encoder_devices(visible);
            let workers = crf_gpu_workers(devices.len());
            assert_eq!(
                workers % devices.len(),
                0,
                "{workers} workers do not divide over {} devices",
                devices.len()
            );
            // Two per device is what overlaps one worker's per-call setup with
            // another's device work; the row budget is sized for it.
            assert_eq!(workers / devices.len(), 2);
        }
    }
}

#[cfg(all(test, feature = "crf-decode"))]
mod tests {
    use super::{Arc, CollectedAxis, ColumnValues, HashMap, PathBuf, crf_bundle_dir};
    use uuid::Uuid;

    /// The sidecar-only barcode summary used to be built by cloning the whole
    /// per-read map and counting its values — one entry per read, to report a
    /// number per label. `label_counts` tallies the codes instead, and has to
    /// agree with what that clone-and-count produced: same pairs, same order
    /// (sorted), and labels nothing was assigned to left out.
    #[test]
    fn label_counts_match_counting_the_labels() {
        let mut c = CollectedAxis::default();
        let mut expected: std::collections::HashMap<String, usize> = Default::default();
        for label in ["nbc02", "nbc01", "nbc02", "unclassified", "nbc02"] {
            let code = c.intern(label);
            c.barcode.push(code);
            *expected.entry(label.to_string()).or_default() += 1;
        }
        // A label that was interned but that no read ended up with — the code
        // path exists because `intern` runs before the insert can fail a gate.
        c.intern("nbc09");

        let mut want: Vec<(String, usize)> = expected.into_iter().collect();
        want.sort();
        assert_eq!(c.label_counts(), want);
        assert_eq!(c.labels.len(), 4, "nbc09 is interned but uncounted");
    }

    /// Interning is what keeps one `String` per read out of the map; the same
    /// label twice must reuse its code, and the dictionary handed to the
    /// sidecar must resolve every code back to the label it came from.
    #[test]
    fn interning_reuses_codes_and_round_trips_through_columns() {
        let mut c = CollectedAxis {
            name: "barcode".to_string(),
            ..Default::default()
        };
        let a = c.intern("nbc01");
        let b = c.intern("nbc02");
        assert_eq!(c.intern("nbc01"), a, "same label, same code");
        assert_ne!(a, b);

        let ids: Vec<Uuid> = (0..2).map(Uuid::from_u128).collect();
        c.barcode.push(a);
        c.barcode.push(b);
        let index: Arc<HashMap<Uuid, u32>> = Arc::new(
            ids.iter()
                .enumerate()
                .map(|(i, &u)| (u, i as u32))
                .collect(),
        );

        let columns = c.into_columns(true, &index);
        assert_eq!(columns[0].name, "barcode");
        let ColumnValues::LabelCodesIndexed {
            dictionary,
            index,
            codes,
        } = &columns[0].values
        else {
            panic!("barcode column must hand over codes, not materialized labels");
        };
        assert_eq!(dictionary[codes[index[&ids[0]] as usize] as usize], "nbc01");
        assert_eq!(dictionary[codes[index[&ids[1]] as usize] as usize], "nbc02");
    }

    /// `NAME=PATH` is resolved against the filesystem first, so a path that
    /// genuinely contains `=` — versioned bundle directories are full of them —
    /// is not silently read as a name plus a shorter path.
    #[test]
    fn model_spec_prefers_a_path_that_exists() {
        use super::ModelSpec;
        let dir = tempfile::tempdir().unwrap();
        let awkward = dir.path().join("barcode_crf_ldx32_rna004@v0.2.1=beta");
        std::fs::create_dir(&awkward).unwrap();

        let spec = ModelSpec::parse(awkward.to_str().unwrap());
        assert_eq!(spec.name, None, "an existing path is a path, not NAME=PATH");
        assert_eq!(spec.path, awkward);

        // The same text with a name in front still splits, because the whole
        // thing does not exist.
        let named = format!("ldx={}", awkward.display());
        let spec = ModelSpec::parse(&named);
        assert_eq!(spec.name.as_deref(), Some("ldx"));
        assert_eq!(spec.path, awkward);

        // No `=` at all, and nothing on disk: the path is reported verbatim so
        // the "no such file" error names what was typed.
        let spec = ModelSpec::parse("/nope/ldx32");
        assert_eq!(spec.name, None);
        assert_eq!(spec.path, PathBuf::from("/nope/ldx32"));
    }

    /// One model keeps writing the `barcode` column; several must each be
    /// named, and the names must be usable as sidecar columns.
    #[test]
    fn head_names_default_for_one_model_and_are_required_for_several() {
        use super::{ModelSpec, resolve_head_names};
        let bare = |p: &str| ModelSpec {
            name: None,
            path: PathBuf::from(p),
        };
        let named = |n: &str, p: &str| ModelSpec {
            name: Some(n.to_string()),
            path: PathBuf::from(p),
        };

        assert_eq!(resolve_head_names(&[bare("m")]).unwrap(), ["barcode"]);
        assert_eq!(resolve_head_names(&[named("ldx", "m")]).unwrap(), ["ldx"]);
        assert_eq!(
            resolve_head_names(&[named("ldx", "a"), named("fdx", "b")]).unwrap(),
            ["ldx", "fdx"]
        );

        // Unnamed among several: there is no defensible second default.
        assert!(resolve_head_names(&[named("ldx", "a"), bare("b")]).is_err());
        // A collision would have the second axis overwrite the first's column.
        assert!(resolve_head_names(&[named("ldx", "a"), named("ldx", "b")]).is_err());
        // Reserved by the sidecar schema, and by the routing sentinel.
        for reserved in ["read_id", "batch_idx", "row_idx", super::UNCLASSIFIED] {
            assert!(
                resolve_head_names(&[named(reserved, "a"), named("fdx", "b")]).is_err(),
                "{reserved} must be refused as an axis name"
            );
        }
    }

    /// Two bundles shipping their own byte-identical copy of the same detector
    /// must share one detection pass; anything that changes `adapter_end` or
    /// how much signal is decoded must not.
    #[test]
    fn boundary_pins_agree_on_the_weights_not_the_path() {
        use super::BoundaryPin;
        let spec = |max_obs_trace| escapepod_demux::crf::BoundaryInputSpec {
            min_obs_adapter: 1000,
            max_obs_trace,
            downscale_factor: 10,
            input_len: 1500,
            pad_value: -5.0,
        };
        let pin = |onnx: &str, sha: Option<&str>, input| BoundaryPin {
            method: "cnn".to_string(),
            onnx: Some(PathBuf::from(onnx)),
            input,
            sha256: sha.map(str::to_string),
        };
        let a = pin("ldx32/adapter_rna004.onnx", Some("AB12"), Some(spec(16000)));
        let b = pin("fdx4/adapter_rna004.onnx", Some("ab12"), Some(spec(16000)));
        assert!(a.agrees_with(&b), "same sha, different copy of one file");

        let other_weights = pin("fdx4/adapter.onnx", Some("ffff"), Some(spec(16000)));
        assert!(!a.agrees_with(&other_weights));

        let other_geometry = pin("fdx4/adapter_rna004.onnx", Some("AB12"), Some(spec(8000)));
        assert!(
            !a.agrees_with(&other_geometry),
            "decodes a different prefix"
        );

        // Undeclared sha falls back to the path, the strictest check left.
        let undeclared_a = pin("x/adapter.onnx", None, Some(spec(16000)));
        let undeclared_b = pin("y/adapter.onnx", None, Some(spec(16000)));
        assert!(undeclared_a.agrees_with(&undeclared_a));
        assert!(!undeclared_a.agrees_with(&undeclared_b));

        // One declares the input contract and one does not: they may be the
        // same model, but nothing here says so.
        assert!(
            !pin("a.onnx", Some("AB12"), Some(spec(16000))).agrees_with(&pin(
                "a.onnx",
                Some("AB12"),
                None
            ))
        );
    }

    /// A second axis must get its own columns, and a single axis must keep the
    /// exact historical names — sidecars written before axes existed are read
    /// by name.
    #[test]
    fn axis_columns_are_prefixed_only_when_there_is_more_than_one() {
        let axis = |name: &str| {
            let mut a = CollectedAxis {
                name: name.to_string(),
                crf: Some(super::CollectedScores {
                    names: vec!["nbc01".to_string()],
                    ..Default::default()
                }),
                ..Default::default()
            };
            let code = a.intern("nbc01");
            a.barcode.push(code);
            a
        };

        let sole = super::Collected {
            index: Default::default(),
            axes: vec![axis("barcode")],
        };
        let got: Vec<String> = sole.into_columns().into_iter().map(|c| c.name).collect();
        assert_eq!(
            got,
            [
                "barcode",
                "crf_best",
                "crf_logp",
                "crf_margin",
                "mean_logpost"
            ],
            "one axis keeps the pre-existing column names verbatim"
        );

        let dual = super::Collected {
            index: Default::default(),
            axes: vec![axis("ldx"), axis("fdx")],
        };
        let got: Vec<String> = dual.into_columns().into_iter().map(|c| c.name).collect();
        assert_eq!(
            got,
            [
                "ldx",
                "ldx_crf_best",
                "ldx_crf_logp",
                "ldx_crf_margin",
                "ldx_mean_logpost",
                "fdx",
                "fdx_crf_best",
                "fdx_crf_logp",
                "fdx_crf_margin",
                "fdx_mean_logpost",
            ]
        );
    }

    /// `--model` sniffing must not depend on the extension or the file name
    /// alone: a CRF bundle is identified by its sidecar's `format` key, so a
    /// classifier JSON living next to one, or a directory without a sidecar,
    /// still routes to `load_any_model`.
    #[test]
    fn crf_bundle_detected_by_format_key_not_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // Not a bundle: no metadata.json at all.
        assert!(crf_bundle_dir(root).is_none());

        // Not a bundle: metadata.json exists but declares something else.
        let meta = root.join("metadata.json");
        std::fs::write(&meta, r#"{"format":"something-else/1"}"#).unwrap();
        assert!(crf_bundle_dir(root).is_none());
        assert!(crf_bundle_dir(&meta).is_none());

        // A bundle: recognised via the directory and via the sidecar itself,
        // and both resolve to the directory the ONNX is loaded from.
        std::fs::write(&meta, r#"{"format":"escapepod-crf-encoder/1"}"#).unwrap();
        assert_eq!(crf_bundle_dir(root).as_deref(), Some(root));
        assert_eq!(crf_bundle_dir(&meta).as_deref(), Some(root));

        // A classifier JSON is never mistaken for a bundle, even beside one.
        let svm = root.join("model.json");
        std::fs::write(&svm, r#"{"label_mapper":{}}"#).unwrap();
        assert!(crf_bundle_dir(&svm).is_none());

        // Malformed sidecar: fall through to the JSON loader rather than
        // failing here, so the error the user sees comes from the real parse.
        std::fs::write(&meta, "not json").unwrap();
        assert!(crf_bundle_dir(root).is_none());
    }
}

/// #445: a detector that *errors* must not be indistinguishable from one that
/// found no adapter.
#[cfg(test)]
mod detector_error_tests {
    use super::*;

    fn signals() -> Vec<Option<Vec<i16>>> {
        vec![Some(vec![0i16; 100]), None, Some(vec![1i16; 100])]
    }

    #[test]
    fn detector_error_is_not_no_adapter() {
        let det = Detector::new(DetectorKind::Failing { msg: "cuda wedged" }, false);
        let bounds = det.detect_batch(&signals());
        // A read with no decoded signal is a decode failure, not a detector one.
        assert_eq!(bounds[1], (0, 0));
        for i in [0, 2] {
            assert!(
                is_detect_error(bounds[i].1),
                "read {i} must carry the error marker, not adapter_end = 0 (got {:?})",
                bounds[i]
            );
            assert_ne!(bounds[i].1, 0);
        }
        assert_eq!(det.health.errors(), 2);
        // Non-strict: the run carries on.
        assert!(det.health.check().is_ok());

        // And the head counts it under its own reason, not `no adapter`.
        let r = Refusals::default();
        Refusals::bump(&r.detector_error);
        let report = r.report();
        assert_eq!(report, vec![("boundary detector error".to_string(), 1)]);
        assert!(
            !report
                .iter()
                .any(|(l, _)| l == WindowRefusal::NoAdapter.label())
        );
    }

    #[test]
    fn gpu_device_detector_error_aborts() {
        let det = Detector::new(DetectorKind::Failing { msg: "cuda wedged" }, true);
        assert!(det.health.check().is_ok(), "nothing has failed yet");
        let _ = det.detect_batch(&signals());
        let err = det.health.check().expect_err("--device gpu must abort");
        assert!(err.to_string().contains("cuda wedged"), "{err}");
        assert!(err.to_string().contains("--device gpu"), "{err}");
    }

    #[test]
    fn healthy_detector_records_nothing() {
        let det = Detector::new(DetectorKind::None, true);
        let bounds = det.detect_batch(&signals());
        assert!(bounds.iter().all(|b| *b == (0, 0)));
        assert_eq!(det.health.errors(), 0);
        assert!(det.health.check().is_ok());
    }

    #[cfg(feature = "cnn-detect")]
    #[test]
    fn too_short_is_no_adapter_but_inference_failure_is_an_error() {
        use escapepod_demux::AdapterCnnError as E;
        assert_eq!(
            end_or_error(Err(E::SignalTooShort {
                len: 3,
                required: 9
            })),
            Ok(0)
        );
        assert_eq!(end_or_error(Ok(42)), Ok(42));
        assert!(end_or_error(Err(E::Run("cudaErrorLaunchFailure".into()))).is_err());
    }
}
