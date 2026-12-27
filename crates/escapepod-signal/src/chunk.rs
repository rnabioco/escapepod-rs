// SPDX-License-Identifier: MIT

//! Windowed model inputs: one read reduced to per-sample channels and
//! per-base rows, then cut into fixed-size chunks around a chosen base.
//!
//! This is the assembly step every signal-level network needs and nothing
//! above it should own: take a read's raw samples and its base-to-signal map,
//! put both in one frame, optionally refine the map against expected k-mer
//! levels, derive the channels the model reads, and cut a window of fixed
//! width around a base the caller nominates. The primitives it is built from
//! already live in this crate — [`crate::mapping`] produces the maps,
//! [`crate::features::span_stats`] reduces the spans,
//! [`crate::seq_encoding`] encodes the sequence, [`crate::resquiggle`]
//! refines the map and looks up the levels — and this module is the one
//! place they are wired together in the order a trained model was fitted on.
//!
//! It exists because that wiring is exactly the kind of rule that fails
//! *silently*. A window placed on the wrong side of a base, a channel list in
//! a different order, a k-mer context split `(4, 4)` instead of `(3, 5)`: each
//! produces a tensor of precisely the right shape, full of plausible numbers,
//! that scores every read confidently and wrongly. The rule had two
//! implementations already (leech's Python dataset and leech-core's Rust
//! pipeline) and a third was about to be written in `escapepod-classify`, so
//! it moved down here instead (rnabioco/escapepod-rs#306).
//!
//! # Nothing here knows what it is measuring
//!
//! The anchor is a base index the caller computes, the window is
//! `(left, right)` samples, and the channels are a *list the caller supplies*
//! — [`FeatureChannel`] and [`SignalChannel`] name signal quantities (dwell,
//! level, k-mer residual), never assay concepts. Two models that read the
//! same twelve rows in a different order are two different `Vec`s here, not
//! two code paths, and a model that wants nine of them pays for nine. That is
//! the whole reason the channel list is data: `leech`'s
//! `merge_feature_channels` says plainly that reordering it "silently feeds
//! `level_mean` into the filter that learned `dwell_log`", and a hard-coded
//! order cannot be checked against what a bundle declares.
//!
//! # Shape of a call
//!
//! ```no_run
//! use escapepod_signal::chunk::{
//!     Anchor, ChunkSpec, FeatureChannel, ProcessConfig, ReadInputs, SignalChannel,
//!     cut_chunk, process_read, read_rows,
//! };
//!
//! # fn demo(raw: &[i16], moves: &[u8], sequence: &[u8]) -> Option<()> {
//! let cfg = ProcessConfig::default();
//! let read = process_read(
//!     ReadInputs { raw, moves, stride: 5, trim: 0, num_samples: raw.len() as u64 },
//!     Anchor::Query { sequence },
//!     &cfg,
//! )?;
//! let spec = ChunkSpec {
//!     signal_channels: vec![SignalChannel::Current],
//!     feature_channels: vec![FeatureChannel::Dwell, FeatureChannel::LevelMean],
//!     ..ChunkSpec::default()
//! };
//! let rows = read_rows(&read, &spec);
//! let chunk = cut_chunk(&read, &rows, &spec, 100)?;
//! assert_eq!(chunk.signal.len(), spec.signal_len);
//! # Some(())
//! # }
//! ```

use std::collections::HashMap;

use crate::features::{
    MedianConvention, Normalization, SpanBounds, SpanConfig, SpanFill, SpanScratch, SpanStatsOut,
    span_stats,
};
use crate::mapping::{CigarOp, ref_to_signal, seq_to_signal_from_moves};
use crate::resquiggle::{RefineRevision, RefineSettings, extract_levels, refine_signal_map};
use crate::segmentation::mad_normalize_robust;
use crate::seq_encoding::{
    KmerContext, encode_signal_kmer, sequence_bases_with_context, sequence_to_int,
};

/// Where in a base's signal span the window is centred.
///
/// The three are not interchangeable and the difference is a *shift*, not an
/// error: a window justified to the centre of a base sits roughly half a dwell
/// from one justified to its end, which is tens of samples on a slow base. A
/// model reads whichever one it was trained with, and the other still scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BaseJustify {
    /// First sample of the base's span.
    Start,
    /// Midpoint, `(start + end) / 2` (floor).
    #[default]
    Center,
    /// One past the base's last sample — the boundary with the next base.
    End,
}

impl BaseJustify {
    /// Parse the spelling a config file uses (`start`, `center`, `end`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "start" => Some(Self::Start),
            "center" | "centre" => Some(Self::Center),
            "end" => Some(Self::End),
            _ => None,
        }
    }

    /// The spelling [`from_name`](Self::from_name) accepts.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Center => "center",
            Self::End => "end",
        }
    }

    /// Alias of [`as_str`](Self::as_str).
    pub fn name(self) -> &'static str {
        self.as_str()
    }

    /// The focus sample for a base spanning `[start, end)`.
    #[inline]
    pub fn focus(self, start: i64, end: i64) -> i64 {
        match self {
            Self::Start => start,
            Self::End => end,
            Self::Center => (start + end) / 2,
        }
    }
}

impl std::str::FromStr for BaseJustify {
    type Err = String;

    /// Strict: only `start|center|end` (unlike [`BaseJustify::from_name`],
    /// which also accepts `centre`). This is the Python-facing spelling.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "start" => Ok(Self::Start),
            "center" => Ok(Self::Center),
            "end" => Ok(Self::End),
            other => Err(format!(
                "base_justify must be start|center|end, got {other:?}"
            )),
        }
    }
}

/// A per-sample channel of the signal tensor, one row of `[C, signal_len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalChannel {
    /// The normalised current itself.
    Current,
    /// Current minus the expected level of the base that sample belongs to.
    ///
    /// Zero where the base has no expected level (an unknown k-mer, or a
    /// position with no full k-mer window), which is also how a level of
    /// exactly zero is treated — the two are indistinguishable in the level
    /// table and the reference implementation does not distinguish them.
    KmerResidual,
}

impl SignalChannel {
    /// Parse the name a config file uses.
    ///
    /// `signal`/`signal_kmer_residual` are the spellings a model bundle ships;
    /// `current`/`kmer_residual` are accepted as the names this crate would
    /// have chosen. The canonical form is the bundle's, because that is the
    /// one a declaration is checked against.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "signal" | "current" => Some(Self::Current),
            "signal_kmer_residual" | "kmer_residual" => Some(Self::KmerResidual),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Current => "signal",
            Self::KmerResidual => "signal_kmer_residual",
        }
    }

    /// Does this channel need expected k-mer levels?
    pub fn needs_levels(self) -> bool {
        matches!(self, Self::KmerResidual)
    }
}

/// A per-base row of the feature tensor, one row of `[F, width]`.
///
/// The names are `leech`'s, because they are what a bundle declares and the
/// point of naming them at all is that the declaration can be checked. Adding
/// a variant is adding a row a model may ask for; renaming one silently
/// re-points every bundle that names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureChannel {
    /// Samples in the base's span, as an exact integer count.
    Dwell,
    /// `ln(dwell + 1e-6)`.
    DwellLog,
    /// Centred rolling mean of `dwell` over [`ChunkSpec::dwell_window`] bases,
    /// edges padded by repeating the first and last dwell.
    DwellMean,
    /// Population standard deviation over the same rolling window.
    DwellStd,
    /// `dwell / (dwell_mean + 1e-6)`.
    DwellRatio,
    /// Mean signal level over the base's span.
    LevelMean,
    /// Median signal level over the base's span (`numpy.median` convention).
    LevelMedian,
    /// Population standard deviation of the level over the span.
    LevelStd,
    /// `max - min` of the level over the span.
    LevelRange,
    /// Population skewness of the level over the span: the third standardised
    /// central moment, `scipy.stats.skew` at its defaults. `0.0`, not `NaN`,
    /// for a span with zero variance (constant, or a single sample). Scale-
    /// free, so a near-constant span with one flickering sample reads an
    /// extreme value rather than a small one — the definition's answer, and
    /// the reason a consumer standardises the row per channel.
    LevelSkew,
    /// Fisher (excess) kurtosis of the level over the span: the fourth
    /// standardised central moment minus 3, `scipy.stats.kurtosis` at its
    /// defaults (a Gaussian span reads `0.0`). `0.0`, not `NaN`, for a span
    /// with zero variance; a single flicker in an otherwise constant span of
    /// `n` samples reads about `n - 2`, by the same scale-freedom.
    LevelKurtosis,
    /// Expected level of the base's k-mer, from the level table.
    KmerExpected,
    /// `level_mean - kmer_expected`.
    KmerResidual,
    /// `|level_mean - kmer_expected|`.
    KmerResidualAbs,
}

impl FeatureChannel {
    /// Every row this crate can compute, in declaration order: the one table
    /// a hint or a test enumerates from, so a new variant cannot be left out
    /// of either.
    pub const ALL: &[FeatureChannel] = &[
        Self::Dwell,
        Self::DwellLog,
        Self::DwellMean,
        Self::DwellStd,
        Self::DwellRatio,
        Self::LevelMean,
        Self::LevelMedian,
        Self::LevelStd,
        Self::LevelRange,
        Self::LevelSkew,
        Self::LevelKurtosis,
        Self::KmerExpected,
        Self::KmerResidual,
        Self::KmerResidualAbs,
    ];

    /// Parse the name a config file uses.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "dwell" => Self::Dwell,
            "dwell_log" => Self::DwellLog,
            "dwell_mean" => Self::DwellMean,
            "dwell_std" => Self::DwellStd,
            "dwell_ratio" => Self::DwellRatio,
            "level_mean" => Self::LevelMean,
            "level_median" => Self::LevelMedian,
            "level_std" => Self::LevelStd,
            "level_range" => Self::LevelRange,
            "level_skew" => Self::LevelSkew,
            "level_kurtosis" => Self::LevelKurtosis,
            "kmer_expected" => Self::KmerExpected,
            "kmer_residual" => Self::KmerResidual,
            "kmer_residual_abs" => Self::KmerResidualAbs,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Dwell => "dwell",
            Self::DwellLog => "dwell_log",
            Self::DwellMean => "dwell_mean",
            Self::DwellStd => "dwell_std",
            Self::DwellRatio => "dwell_ratio",
            Self::LevelMean => "level_mean",
            Self::LevelMedian => "level_median",
            Self::LevelStd => "level_std",
            Self::LevelRange => "level_range",
            Self::LevelSkew => "level_skew",
            Self::LevelKurtosis => "level_kurtosis",
            Self::KmerExpected => "kmer_expected",
            Self::KmerResidual => "kmer_residual",
            Self::KmerResidualAbs => "kmer_residual_abs",
        }
    }

    /// Does this row need expected k-mer levels?
    pub fn needs_levels(self) -> bool {
        matches!(
            self,
            Self::KmerExpected | Self::KmerResidual | Self::KmerResidualAbs
        )
    }
}

/// How the sequence is presented to the model, if at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeqEncoding {
    /// No sequence tensor.
    #[default]
    None,
    /// One-hot over the `2 * context + 1` bases around the anchor, shape
    /// `[4, 2 * context + 1]`. Bases past either end of the sequence are `N`
    /// and encode as an all-zero column.
    BaseOneHot { context: usize },
    /// The k-mer context of every base, scattered along the *signal* axis:
    /// shape `[4 * ctx.kmer_len(), signal_len]`. See
    /// [`crate::seq_encoding::encode_signal_kmer`].
    SignalKmer { ctx: KmerContext },
}

/// How the raw signal is put on a common scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SignalNorm {
    /// Leave the samples as they are.
    None,
    /// Per-read median/MAD with the Gaussian factor 1.4826
    /// ([`crate::segmentation::mad_normalize_robust`]).
    #[default]
    MedianMad,
}

/// The k-mer level table and how to index it.
#[derive(Clone, Copy, Debug)]
pub struct LevelModel<'a> {
    /// k-mer (uppercase, `U` folded to `T`) → expected level.
    pub table: &'a HashMap<String, f64>,
    pub kmer_len: usize,
    /// Which base of the k-mer the level is assigned to.
    pub center_idx: usize,
}

/// Banded-DP refinement of the base-to-signal map, before any feature is taken.
///
/// Refinement moves the boundaries the whole feature set is measured over, so
/// a model trained on refined spans and scored on move-table spans reads a
/// different stretch of signal for every base — the failure
/// `escapepod-classify` used to refuse outright rather than approximate.
#[derive(Clone, Copy, Debug)]
pub struct RefineParams {
    pub half_bandwidth: usize,
    /// Rescaling iterations; `0` is one DP pass with no rescale.
    pub scale_iters: usize,
    /// Seed for the Theil-Sen subsample, so a long read refines reproducibly.
    pub seed: Option<u64>,
    /// DP revision. [`RefineRevision::Current`] unless a consumer's model was
    /// trained on the pre-#546 frame and must keep predicting in it.
    pub revision: RefineRevision,
}

/// Fixed seed the reference implementations both use.
pub const DEFAULT_REFINE_SEED: u64 = 42;

/// Width of the centred rolling window behind [`FeatureChannel::DwellMean`]
/// and [`FeatureChannel::DwellStd`] in every corpus built so far.
pub const DEFAULT_DWELL_WINDOW: usize = 5;

impl Default for RefineParams {
    fn default() -> Self {
        Self {
            half_bandwidth: 5,
            scale_iters: 2,
            seed: Some(DEFAULT_REFINE_SEED),
            revision: RefineRevision::Current,
        }
    }
}

/// Everything [`process_read`] needs that is a property of the *model*, not of
/// the read.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessConfig<'a> {
    /// Reverse the trimmed signal (and flip the map through its length) before
    /// anything else, i.e. put the samples in 5'→3' order.
    pub reverse_signal: bool,
    pub normalization: SignalNorm,
    /// Expected levels, needed by any residual channel and by refinement.
    pub levels: Option<LevelModel<'a>>,
    /// Refine the map before the features are taken. Requires `levels`.
    pub refine: Option<RefineParams>,
}

/// What the base-to-signal map indexes, and therefore what the anchor base
/// index counts in.
#[derive(Clone, Copy, Debug)]
pub enum Anchor<'a> {
    /// Basecall coordinates: the move-table map is used as it is, and
    /// `sequence` is the read's own basecall.
    Query { sequence: &'a [u8] },
    /// Reference coordinates: the move-table map is walked through the CIGAR
    /// ([`ref_to_signal`]), the signal is cropped to the aligned span, and
    /// `sequence` is the reference over exactly that span (i.e.
    /// `reference[alignment_start..alignment_end]`).
    ///
    /// This is what lets a window be placed on a base the basecaller got
    /// wrong: the coordinate comes from the reference and the CIGAR
    /// interpolates across the indel rather than the read having to spell it.
    Reference {
        sequence: &'a [u8],
        cigar: &'a [CigarOp],
    },
}

/// Raw per-read inputs: the signal and the move table that indexes it.
#[derive(Clone, Copy, Debug)]
pub struct ReadInputs<'a> {
    /// Raw ADC samples straight from the POD5 signal table.
    ///
    /// Deliberately *not* calibrated picoamps. Under
    /// [`SignalNorm::MedianMad`] the two differ only by the affine calibration,
    /// which median/MAD divides straight back out, so calibrating first would
    /// buy nothing and cost a rounding difference against the reference
    /// implementation, which reads the ADC values.
    pub raw: &'a [i16],
    /// The `mv` tag's move vector (without its leading stride element).
    pub moves: &'a [u8],
    /// The `mv` tag's stride.
    pub stride: u32,
    /// The `ts` tag: samples trimmed from the front before basecalling.
    pub trim: i64,
    /// The `ns` tag: samples the basecaller saw, counted from sample 0.
    pub num_samples: u64,
}

/// One read, put in the model's frame: normalised samples, a base-to-signal
/// map over them, the sequence that map indexes, and the expected levels.
#[derive(Clone, Debug)]
pub struct ProcessedRead {
    /// Normalised signal in the anchor's frame.
    pub signal: Vec<f32>,
    /// Boundary sample per base, length `n_bases + 1`, indexing [`Self::signal`].
    pub seq_to_sig: Vec<i64>,
    /// The sequence [`Self::seq_to_sig`] indexes.
    pub sequence: Vec<u8>,
    /// Expected k-mer level per base of [`Self::sequence`], when the config
    /// supplied a level model.
    pub levels: Option<Vec<f64>>,
    /// `true` only when refinement was requested *and* moved the map through
    /// the DP. `false` means either it was not requested or it was skipped
    /// (empty/mismatched levels, a negative or out-of-range boundary) or failed,
    /// and `seq_to_sig` is still the move-table map. Callers that need a refined
    /// frame must check this rather than assume it.
    pub refined: bool,
}

impl ProcessedRead {
    /// Bases the map resolves, i.e. `seq_to_sig.len() - 1`.
    pub fn n_bases(&self) -> usize {
        self.seq_to_sig.len().saturating_sub(1)
    }
}

/// The geometry and channel list of the chunks a model reads.
#[derive(Clone, Debug)]
pub struct ChunkSpec {
    /// Samples taken before and after the focus sample; the requested window
    /// is `[focus - left, focus + right)`.
    pub signal_context: (i64, i64),
    /// Width of the emitted signal window. When it differs from
    /// `left + right` the window is centre-cropped (wider) or zero-padded
    /// (narrower) — see [`cut_chunk`].
    pub signal_len: usize,
    pub base_justify: BaseJustify,
    /// Rows of the `[C, signal_len]` signal tensor, in the model's order.
    pub signal_channels: Vec<SignalChannel>,
    pub seq_encoding: SeqEncoding,
    /// Base offsets the feature tensor covers, inclusive both ends.
    pub feature_offsets: (i64, i64),
    /// Rows of the `[F, width]` feature tensor, in the model's order.
    pub feature_channels: Vec<FeatureChannel>,
    /// Width of the centred rolling window behind [`FeatureChannel::DwellMean`]
    /// and [`FeatureChannel::DwellStd`].
    pub dwell_window: usize,
}

impl Default for ChunkSpec {
    fn default() -> Self {
        Self {
            signal_context: (0, 0),
            signal_len: 0,
            base_justify: BaseJustify::default(),
            signal_channels: Vec::new(),
            seq_encoding: SeqEncoding::None,
            feature_offsets: (0, 0),
            feature_channels: Vec::new(),
            dwell_window: DEFAULT_DWELL_WINDOW,
        }
    }
}

impl ChunkSpec {
    /// Bases the feature tensor spans, `feature_offsets` inclusive.
    pub fn feature_width(&self) -> usize {
        (self.feature_offsets.1 - self.feature_offsets.0 + 1).max(0) as usize
    }

    /// Does anything in this spec need expected k-mer levels?
    pub fn needs_levels(&self) -> bool {
        self.signal_channels.iter().any(|c| c.needs_levels())
            || self.feature_channels.iter().any(|c| c.needs_levels())
    }
}

/// The read-wide rows every chunk is cut from, computed once per read.
///
/// Separate from [`cut_chunk`] because a read usually yields several chunks
/// and every row here is read-wide: recomputing them per chunk would repeat
/// the whole per-base reduction for each window.
#[derive(Clone, Debug, Default)]
pub struct ReadRows {
    /// One entry per [`ChunkSpec::signal_channels`], each as long as the
    /// read's signal.
    pub sample_channels: Vec<Vec<f32>>,
    /// One entry per [`ChunkSpec::feature_channels`], each `n_bases` long.
    pub feature_rows: Vec<Vec<f32>>,
}

/// One assembled model input.
#[derive(Clone, Debug)]
pub struct Chunk {
    /// `[signal_channels.len(), signal_len]`, row-major.
    pub signal: Vec<f32>,
    /// The sequence tensor, row-major, `[sequence_rows, sequence_cols]`. Empty
    /// under [`SeqEncoding::None`].
    pub sequence: Vec<f32>,
    pub sequence_rows: usize,
    pub sequence_cols: usize,
    /// `[feature_channels.len(), feature_width]`, row-major.
    pub features: Vec<f32>,
    /// The base this chunk was cut around, in the anchor's coordinates.
    pub base_index: i64,
    /// The sample the window was centred on, in [`ProcessedRead::signal`].
    pub focus_signal_pos: i64,
}

// ---------------------------------------------------------------------------
// Per-read processing
// ---------------------------------------------------------------------------

/// Trim, orient, normalise, anchor and (optionally) refine one read.
///
/// Returns `None` for a read that cannot be put in the model's frame at all:
/// an empty trim window, an alignment that resolves fewer than two reference
/// boundaries, or a map that covers no signal. There is no partial answer to
/// return — every downstream coordinate is relative to this frame.
///
/// The order is load-bearing and matches the reference implementation:
/// trim → reverse → normalise → anchor-crop → refine. Normalising *before*
/// the crop is what makes the levels comparable across reads (the gauge is the
/// whole read, not the window), and refining after it is what puts the DP on
/// the same samples the features are taken from.
pub fn process_read(
    inputs: ReadInputs<'_>,
    anchor: Anchor<'_>,
    cfg: &ProcessConfig<'_>,
) -> Option<ProcessedRead> {
    let trim_start = inputs.trim.max(0) as usize;
    let trim_end = (inputs.num_samples as usize).min(inputs.raw.len());
    if trim_start >= trim_end {
        return None;
    }

    let mut signal: Vec<f32> = inputs.raw[trim_start..trim_end]
        .iter()
        .map(|&x| x as f32)
        .collect();
    let mut query_to_sig =
        seq_to_signal_from_moves(inputs.moves, inputs.stride, inputs.trim, inputs.num_samples);

    if cfg.reverse_signal {
        signal.reverse();
        let n = signal.len() as i64;
        query_to_sig.reverse();
        for v in &mut query_to_sig {
            *v = n - *v;
        }
    }

    let mut signal = match cfg.normalization {
        SignalNorm::None => signal,
        SignalNorm::MedianMad => mad_normalize_robust(&signal),
    };

    let (mut seq_to_sig, sequence) = match anchor {
        Anchor::Query { sequence } => (query_to_sig, sequence.to_vec()),
        Anchor::Reference { sequence, cigar } => {
            let ref_to_sig = ref_to_signal(&query_to_sig, cigar);
            if ref_to_sig.len() < 2 {
                return None;
            }
            let lo = ref_to_sig[0].max(0) as usize;
            let hi = (*ref_to_sig.last().expect("len >= 2")).min(signal.len() as i64);
            if hi <= lo as i64 {
                return None;
            }
            signal = signal[lo..hi as usize].to_vec();
            let shifted = ref_to_sig.iter().map(|&v| v - lo as i64).collect();
            (shifted, sequence.to_vec())
        }
    };

    if seq_to_sig.len() < 2 {
        return None;
    }

    let mut levels = None;
    let mut refined = false;
    if let Some(lm) = cfg.levels {
        // Computed once and shared with `refine_map` below: that function used
        // to call `extract_levels_bytes` again internally, so the `HashMap<
        // String, f64>` k-mer probe ran over the whole sequence twice per read
        // for the same answer both times.
        let f64_levels = extract_levels_bytes(&sequence, &lm);
        if let Some(rp) = cfg.refine {
            let f32_levels: Vec<f32> = f64_levels.iter().map(|&v| v as f32).collect();
            refined = refine_map(&signal, &mut seq_to_sig, &f32_levels, &rp);
        }
        // Extracted whether or not the boundaries moved: the residual channels
        // need them either way.
        levels = Some(f64_levels);
    }

    if seq_to_sig.len() < 2 {
        return None;
    }

    Some(ProcessedRead {
        signal,
        seq_to_sig,
        sequence,
        levels,
        refined,
    })
}

/// [`extract_levels`] over a byte sequence.
fn extract_levels_bytes(sequence: &[u8], lm: &LevelModel<'_>) -> Vec<f64> {
    let s = String::from_utf8_lossy(sequence);
    extract_levels(&s, lm.table, lm.kmer_len, Some(lm.center_idx))
}

/// Refine `seq_to_sig` in place against the expected levels, leaving it
/// untouched on any failure. Returns whether it was refined.
///
/// The fitted (shift, scale, drift) is deliberately **discarded**: the caller's
/// normalisation is one transform shared by every read, and re-applying a
/// per-read fit made on a window that sits largely in a constant adapter is
/// weakly identified — which destroys exactly the cross-read comparability the
/// residual channels depend on (measured in leech: level-vs-expected
/// correlation r = +0.72 keeping the read-wide gauge, +0.03 applying the fit).
fn refine_map(
    signal: &[f32],
    seq_to_sig: &mut Vec<i64>,
    levels: &[f32],
    rp: &RefineParams,
) -> bool {
    if levels.is_empty() || seq_to_sig.len() != levels.len() + 1 {
        return false;
    }
    if seq_to_sig.iter().any(|&v| v < 0) {
        return false;
    }
    let map: Vec<usize> = seq_to_sig.iter().map(|&v| v as usize).collect();
    let last = *map.last().expect("len >= 2 checked by the caller");
    if last > signal.len() || map[0] >= last {
        return false;
    }

    let settings = RefineSettings::move_table_refinement_with_revision(
        rp.half_bandwidth,
        rp.scale_iters,
        rp.seed,
        rp.revision,
    );
    // The signal is already normalised, so start from identity scaling and let
    // the rough rescale derive the level-matching transform.
    let Ok(result) = refine_signal_map(&settings, signal, &map, levels, 1.0, 0.0) else {
        return false;
    };
    if result.seq_to_signal_map.len() != seq_to_sig.len() {
        return false;
    }
    *seq_to_sig = result.seq_to_signal_map.iter().map(|&v| v as i64).collect();
    true
}

// ---------------------------------------------------------------------------
// Read-wide rows
// ---------------------------------------------------------------------------

/// Per-base spans of `read`, as [`span_stats`] wants them.
fn base_spans(read: &ProcessedRead) -> Vec<[i64; 2]> {
    (0..read.n_bases())
        .map(|i| [read.seq_to_sig[i], read.seq_to_sig[i + 1]])
        .collect()
}

/// Exact integer dwell per base, straight from the map.
///
/// Taken from the map rather than from [`span_stats`]'s `dwell`, which is the
/// *clamped* sample count: a base whose span starts before the signal must
/// still report the dwell the map gives it, because that is the number the
/// model was trained on.
fn dwells(read: &ProcessedRead) -> Vec<f32> {
    (0..read.n_bases())
        .map(|i| (read.seq_to_sig[i + 1] - read.seq_to_sig[i]) as f32)
        .collect()
}

/// Centred rolling mean and population sd of `dwell` over `window` bases, the
/// edges padded by repeating the first and last value.
fn rolling_dwell(dwell: &[f32], window: usize) -> (Vec<f32>, Vec<f32>) {
    let n = dwell.len();
    if n == 0 || window == 0 {
        return (vec![0.0; n], vec![0.0; n]);
    }
    let pad = window / 2;
    let mut padded = vec![dwell[0]; n + 2 * pad];
    padded[pad..pad + n].copy_from_slice(dwell);
    for v in &mut padded[pad + n..] {
        *v = dwell[n - 1];
    }

    let mut mean = vec![0.0f32; n];
    let mut sd = vec![0.0f32; n];
    for i in 0..n {
        let win = &padded[i..i + window];
        let m = win.iter().sum::<f32>() / window as f32;
        mean[i] = m;
        let var = win.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / window as f32;
        sd[i] = var.sqrt();
    }
    (mean, sd)
}

/// Small epsilon the log and ratio rows are defined with. Part of the trained
/// definition, not a guard we may tune.
const DWELL_EPS: f32 = 1e-6;

/// Per-sample channels and per-base rows for one read, in the spec's order.
///
/// Only what the spec names is computed; the shared intermediates (dwell, the
/// rolling window, the span statistics) are computed at most once each,
/// whatever order the rows are asked for.
pub fn read_rows(read: &ProcessedRead, spec: &ChunkSpec) -> ReadRows {
    let n_bases = read.n_bases();
    let levels = read.levels.as_deref();

    // --- per-base span statistics, on demand ---------------------------
    let wants = |c: FeatureChannel| spec.feature_channels.contains(&c);
    let need_mean = wants(FeatureChannel::LevelMean)
        || wants(FeatureChannel::KmerResidual)
        || wants(FeatureChannel::KmerResidualAbs);
    let want_median = wants(FeatureChannel::LevelMedian);
    let want_range = wants(FeatureChannel::LevelRange);
    let want_skew = wants(FeatureChannel::LevelSkew);
    let want_kurtosis = wants(FeatureChannel::LevelKurtosis);
    let need_spans = need_mean
        || want_median
        || wants(FeatureChannel::LevelStd)
        || want_range
        || want_skew
        || want_kurtosis;

    // `mean`/`sd` come from the prefix sums together; each per-span output is
    // allocated and requested only when a row names it, since every one of
    // them is an extra gather per base (and, for the median, a sort).
    let opt = |want: bool| vec![0.0f32; if want { n_bases } else { 0 }];
    let (mut mean, mut sd) = (vec![0.0f32; n_bases], vec![0.0f32; n_bases]);
    let (mut median, mut range, mut skew, mut kurtosis) = (
        opt(want_median),
        opt(want_range),
        opt(want_skew),
        opt(want_kurtosis),
    );
    if need_spans && n_bases > 0 {
        let spans = base_spans(read);
        let mut dwell_scratch = vec![0.0f32; n_bases];
        let mut scratch = SpanScratch::default();
        let mut out = SpanStatsOut::new(&mut dwell_scratch, &mut mean, &mut sd);
        if want_median {
            out = out.with_median(&mut median);
        }
        if want_range {
            out = out.with_range(&mut range);
        }
        if want_skew {
            out = out.with_skew(&mut skew);
        }
        if want_kurtosis {
            out = out.with_kurtosis(&mut kurtosis);
        }
        span_stats(
            &read.signal,
            &spans,
            SpanConfig {
                norm: Normalization::None,
                // These rows feed a network, where one NaN poisons the whole
                // forward pass; an unresolved base reads as an ordinary zero
                // and the mask, if the model has one, is the caller's.
                fill: SpanFill::Zero,
                // A reference-anchored map legitimately starts before the
                // cropped signal, and the truncated span still holds real
                // samples.
                bounds: SpanBounds::Clamp,
                median: MedianConvention::SortPartialCmp,
            },
            &mut scratch,
            out,
        );
    }

    // --- dwell rows, on demand -----------------------------------------
    let need_dwell = spec.feature_channels.iter().any(|c| {
        matches!(
            c,
            FeatureChannel::Dwell
                | FeatureChannel::DwellLog
                | FeatureChannel::DwellMean
                | FeatureChannel::DwellStd
                | FeatureChannel::DwellRatio
        )
    });
    let dwell = if need_dwell { dwells(read) } else { Vec::new() };
    let need_rolling = wants(FeatureChannel::DwellMean)
        || wants(FeatureChannel::DwellStd)
        || wants(FeatureChannel::DwellRatio);
    let (dwell_mean, dwell_sd) = if need_rolling {
        rolling_dwell(&dwell, spec.dwell_window)
    } else {
        (Vec::new(), Vec::new())
    };

    // --- k-mer rows -----------------------------------------------------
    //
    // `levels` is indexed by SEQUENCE base and the span statistics by MAPPED
    // base; under a reference anchor whose alignment ends in a non-match op
    // the second is shorter. Fitting the levels onto the mapped grid here is
    // what keeps every row the same width — leech emitted `kmer_expected` at
    // the full sequence length once, and the two derived rows at the shorter
    // one, so a single read produced rows of two different lengths and the
    // chunk cut zeroed some of them and not others.
    let expected = if spec.needs_levels() {
        let mut e = vec![0.0f32; n_bases];
        if let Some(l) = levels {
            for (dst, &src) in e.iter_mut().zip(l.iter()) {
                *dst = src as f32;
            }
        }
        e
    } else {
        Vec::new()
    };

    let feature_rows = spec
        .feature_channels
        .iter()
        .map(|&c| match c {
            FeatureChannel::Dwell => dwell.clone(),
            FeatureChannel::DwellLog => dwell.iter().map(|&d| (d + DWELL_EPS).ln()).collect(),
            FeatureChannel::DwellMean => dwell_mean.clone(),
            FeatureChannel::DwellStd => dwell_sd.clone(),
            FeatureChannel::DwellRatio => dwell
                .iter()
                .zip(&dwell_mean)
                .map(|(&d, &m)| d / (m + DWELL_EPS))
                .collect(),
            FeatureChannel::LevelMean => mean.clone(),
            FeatureChannel::LevelMedian => median.clone(),
            FeatureChannel::LevelStd => sd.clone(),
            FeatureChannel::LevelRange => range.clone(),
            FeatureChannel::LevelSkew => skew.clone(),
            FeatureChannel::LevelKurtosis => kurtosis.clone(),
            FeatureChannel::KmerExpected => expected.clone(),
            FeatureChannel::KmerResidual => {
                mean.iter().zip(&expected).map(|(&o, &e)| o - e).collect()
            }
            FeatureChannel::KmerResidualAbs => mean
                .iter()
                .zip(&expected)
                .map(|(&o, &e)| (o - e).abs())
                .collect(),
        })
        .collect();

    let sample_channels = spec
        .signal_channels
        .iter()
        .map(|&c| match c {
            SignalChannel::Current => read.signal.clone(),
            SignalChannel::KmerResidual => signal_residual(read, &expected),
        })
        .collect();

    ReadRows {
        sample_channels,
        feature_rows,
    }
}

/// Per-sample residual: each sample minus the expected level of its base.
///
/// A base whose expected level is (near) zero contributes nothing: the level
/// table has no entry for it, and zero is also a legitimate level, so the two
/// are not distinguished — which is the reference implementation's rule and
/// the reason it is written down here rather than inferred.
fn signal_residual(read: &ProcessedRead, expected: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; read.signal.len()];
    for i in 0..read.n_bases() {
        let start = read.seq_to_sig[i].max(0) as usize;
        let end = (read.seq_to_sig[i + 1].max(0) as usize).min(read.signal.len());
        let e = expected.get(i).copied().unwrap_or(0.0);
        if e.abs() > 1e-12 && end > start {
            for (o, &v) in out[start..end].iter_mut().zip(&read.signal[start..end]) {
                *o = v - e;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Chunk cutting
// ---------------------------------------------------------------------------

/// The window [`place_window`] actually lays out, after its centre-crop:
/// `(start, end)` unchanged when the requested width (`end - start`) is no
/// wider than `len`, or shifted to `(start + crop, start + crop + len)` for
/// `crop = (requested - len) / 2` when it is wider. Unclamped against `src`'s
/// bounds, same as the `start`/`end` passed in — a caller that needs
/// bounds-checked indices clamps as [`place_window`] does.
///
/// `pub` so a caller that needs to know *where* a window landed, not just
/// copy it — [`cut_chunk`]'s [`SeqEncoding::SignalKmer`] arm, which must feed
/// [`signal_kmer_inputs`] this placed origin rather than the raw request, or
/// a caller outside this crate mirroring the same window arithmetic — shares
/// this one-line crop instead of re-deriving it (rnabioco/escapepod-rs#388:
/// two of `place_window`'s callers once used this formula independently and
/// silently drifted apart).
pub fn placed_window(start: i64, end: i64, len: usize) -> (i64, i64) {
    let requested = (end - start).max(0) as usize;
    if requested <= len {
        (start, end)
    } else {
        let crop = ((requested - len) / 2) as i64;
        (start + crop, start + crop + len as i64)
    }
}

/// Copy one per-sample channel's window into `dst`, zero elsewhere.
///
/// `dst` is `spec.signal_len` long. When the requested window is no wider than
/// that it is placed at its own left edge; when it is wider it is
/// centre-cropped down to `signal_len` — see [`placed_window`] for the crop.
/// Either way sample `k` lands at `k - start` of the *placed* window, so one
/// that underflows the signal keeps its alignment and pads on the left. A
/// cropped window can underflow too, and used to be copied to index 0 there
/// (rnabioco/escapepod-rs#571).
fn place_window(src: &[f32], start: i64, end: i64, len: usize, dst: &mut [f32]) {
    dst.fill(0.0);
    if len == 0 {
        return;
    }
    let (start, end) = placed_window(start, end, len);
    let lo = start.max(0);
    let hi = end.min(src.len() as i64);
    if hi <= lo {
        return;
    }
    let off = (lo - start) as usize;
    if off >= len {
        return;
    }
    let n = ((hi - lo) as usize).min(len - off);
    dst[off..off + n].copy_from_slice(&src[lo as usize..lo as usize + n]);
}

/// Cut one chunk around `base_index`.
///
/// Returns `None` when the base has no signal boundaries (outside the map), or
/// when the spec asks for a [`SeqEncoding::SignalKmer`] tensor and the window
/// covers no base at all. A k-mer window that merely *overhangs* the sequence
/// is not a failure: it is `N`-padded, which the encoder renders as an
/// all-zero column — dropping those reads instead silently withheld a
/// prediction for every read whose alignment stops near the anchor.
pub fn cut_chunk(
    read: &ProcessedRead,
    rows: &ReadRows,
    spec: &ChunkSpec,
    base_index: i64,
) -> Option<Chunk> {
    let n_bases = read.n_bases();
    if base_index < 0 || base_index as usize >= n_bases {
        return None;
    }
    let bi = base_index as usize;

    let focus = spec
        .base_justify
        .focus(read.seq_to_sig[bi], read.seq_to_sig[bi + 1]);
    let (left, right) = spec.signal_context;
    let (sig_start, sig_end) = (focus - left, focus + right);

    // --- signal ---------------------------------------------------------
    let mut signal = vec![0.0f32; spec.signal_channels.len() * spec.signal_len];
    for (ci, channel) in rows.sample_channels.iter().enumerate() {
        let dst = &mut signal[ci * spec.signal_len..(ci + 1) * spec.signal_len];
        place_window(channel, sig_start, sig_end, spec.signal_len, dst);
    }

    // --- sequence -------------------------------------------------------
    let (sequence, sequence_rows, sequence_cols) = match spec.seq_encoding {
        SeqEncoding::None => (Vec::new(), 0, 0),
        SeqEncoding::BaseOneHot { context } => {
            let width = 2 * context + 1;
            let lo = base_index - context as i64;
            let bases: Vec<u8> = (0..width as i64)
                .map(|k| {
                    usize::try_from(lo + k)
                        .ok()
                        .and_then(|u| read.sequence.get(u).copied())
                        .unwrap_or(b'N')
                })
                .collect();
            (base_onehot(&bases), 4, width)
        }
        SeqEncoding::SignalKmer { ctx } => {
            // `place_window` (above) may have centre-cropped this same
            // window down to `spec.signal_len`; `signal_kmer_inputs` must be
            // told that placed origin, not the raw pre-crop request, or its
            // `map` indexes a position `signal` never placed anything at
            // (rnabioco/escapepod-rs#388).
            let (eff_start, eff_end) = placed_window(sig_start, sig_end, spec.signal_len);
            let (map, bases) = signal_kmer_inputs(read, eff_start, eff_end, spec.signal_len, ctx)?;
            let ints = sequence_to_int(&bases);
            (
                encode_signal_kmer(&ints, &map, spec.signal_len, ctx),
                ctx.channels(),
                spec.signal_len,
            )
        }
    };

    // --- features -------------------------------------------------------
    let width = spec.feature_width();
    let mut features = vec![0.0f32; spec.feature_channels.len() * width];
    if width > 0 {
        let fs = base_index + spec.feature_offsets.0;
        let fe = base_index + spec.feature_offsets.1 + 1;
        let safe_start = fs.max(0) as usize;
        let safe_end = fe.clamp(0, n_bases as i64) as usize;
        let left_pad = (-fs).max(0) as usize;
        if safe_start < safe_end && left_pad < width {
            for (fi, row) in rows.feature_rows.iter().enumerate() {
                if safe_end > row.len() {
                    continue;
                }
                let n = (safe_end - safe_start).min(width - left_pad);
                features[fi * width + left_pad..fi * width + left_pad + n]
                    .copy_from_slice(&row[safe_start..safe_start + n]);
            }
        }
    }

    Some(Chunk {
        signal,
        sequence,
        sequence_rows,
        sequence_cols,
        features,
        base_index,
        focus_signal_pos: focus,
    })
}

/// One-hot `[4, seq.len()]`, row-major; an unrecognised base is an all-zero
/// column.
fn base_onehot(seq: &[u8]) -> Vec<f32> {
    let n = seq.len();
    let mut out = vec![0.0f32; 4 * n];
    for (i, &b) in seq.iter().enumerate() {
        let row = match b.to_ascii_uppercase() {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' | b'U' => 3,
            _ => continue,
        };
        out[row * n + i] = 1.0;
    }
    out
}

/// The chunk-local map and `N`-padded context sequence
/// [`encode_signal_kmer`] takes.
///
/// Keyed off the **signal** window, not the k-mer window: the two select
/// different numbers of bases — the signal window spans however many bases
/// fall inside it, a k-mer window spans exactly `2 * context + 1` — so
/// deriving these from the k-mer window disagrees with the reference on every
/// chunk (leech#186).
///
/// `pub` so a caller that stores these two chunk-local values regardless of
/// [`SeqEncoding`] (leech's training format always writes the map and the
/// context sequence, even for a chunk cut with [`SeqEncoding::None`] or
/// [`SeqEncoding::BaseOneHot`]) can compute them without a second copy of the
/// window arithmetic — **but** `sig_start`/`sig_end` must be the window
/// [`place_window`] actually placed, not the raw request. `focus - left`/
/// `focus + right` from [`Chunk::focus_signal_pos`] and `spec.signal_context`
/// is that placed window only while it is no wider than `spec.signal_len`;
/// once it is wider, `place_window` centre-crops, and the placed origin is
/// [`placed_window`]`(focus - left, focus + right, spec.signal_len)`.
/// Passing the raw, pre-crop pair here reports `map` positions against an
/// origin `crop` samples away from where the signal actually landed in the
/// chunk's `signal` array (rnabioco/escapepod-rs#388).
pub fn signal_kmer_inputs(
    read: &ProcessedRead,
    sig_start: i64,
    sig_end: i64,
    chunk_len: usize,
    ctx: KmerContext,
) -> Option<(Vec<i64>, Vec<u8>)> {
    if read.seq_to_sig.len() < 2 {
        return None;
    }
    let n_bases = read.n_bases();

    // The window is clamped into the signal *before* the bases are located,
    // and it is the clamped window the searches use.
    let lo = sig_start.max(0);
    let hi = sig_end.min(read.signal.len() as i64);

    // `searchsorted(map, lo, side="right") - 1`: the base whose span holds it.
    let seq_start = read.seq_to_sig.partition_point(|&v| v <= lo) as i64 - 1;
    // `searchsorted(map, hi, side="left")`: the first boundary at or past it.
    let seq_end = read.seq_to_sig.partition_point(|&v| v < hi) as i64;

    let seq_start = seq_start.max(0) as usize;
    let seq_end = (seq_end.clamp(0, read.sequence.len() as i64) as usize).min(n_bases);
    if seq_start > seq_end {
        return None;
    }

    // Offsets are against the UNCLAMPED window start, so a chunk that
    // underflows the signal still reports positions relative to its own left
    // edge.
    let mut map: Vec<i64> = read.seq_to_sig[seq_start..=seq_end]
        .iter()
        .map(|&v| v - sig_start)
        .collect();
    // The first and last bases only partly overlap the window; snap them to
    // its edges rather than letting them poke outside.
    let last = map.len() - 1;
    map[0] = 0;
    map[last] = chunk_len as i64;

    let bases = sequence_bases_with_context(&read.sequence, seq_start, seq_end - seq_start, ctx);
    Some((map, bases))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_with(features: Vec<FeatureChannel>) -> ChunkSpec {
        ChunkSpec {
            signal_context: (2, 3),
            signal_len: 5,
            base_justify: BaseJustify::Start,
            signal_channels: vec![SignalChannel::Current],
            feature_offsets: (-1, 1),
            feature_channels: features,
            ..ChunkSpec::default()
        }
    }

    /// Four bases, spans of 2, 3, 1, 4 samples.
    fn read() -> ProcessedRead {
        ProcessedRead {
            signal: (0..10).map(|i| i as f32).collect(),
            seq_to_sig: vec![0, 2, 5, 6, 10],
            sequence: b"ACGT".to_vec(),
            levels: Some(vec![1.0, 2.0, 0.0, 4.0]),
            refined: false,
        }
    }

    #[test]
    fn channel_names_round_trip() {
        for &c in FeatureChannel::ALL {
            assert_eq!(FeatureChannel::from_name(c.name()), Some(c));
        }
        assert!(FeatureChannel::ALL.contains(&FeatureChannel::LevelKurtosis));
        for c in [SignalChannel::Current, SignalChannel::KmerResidual] {
            assert_eq!(SignalChannel::from_name(c.name()), Some(c));
        }
        for j in [BaseJustify::Start, BaseJustify::Center, BaseJustify::End] {
            assert_eq!(BaseJustify::from_name(j.name()), Some(j));
        }
        assert_eq!(FeatureChannel::from_name("dwell_median"), None);
    }

    /// The point of the channel list being data: the same read, asked for the
    /// same rows in a different order, is the same numbers transposed — never
    /// a different computation.
    #[test]
    fn row_order_follows_the_spec() {
        let r = read();
        let a = read_rows(
            &r,
            &spec_with(vec![FeatureChannel::Dwell, FeatureChannel::LevelMean]),
        );
        let b = read_rows(
            &r,
            &spec_with(vec![FeatureChannel::LevelMean, FeatureChannel::Dwell]),
        );
        assert_eq!(a.feature_rows[0], b.feature_rows[1]);
        assert_eq!(a.feature_rows[1], b.feature_rows[0]);
        assert_eq!(a.feature_rows[0], vec![2.0, 3.0, 1.0, 4.0]);
    }

    /// A row nobody asked for is not computed, and asking for one twice is
    /// legal (a model may repeat a channel).
    #[test]
    fn only_the_requested_rows_are_emitted() {
        let r = read();
        let rows = read_rows(&r, &spec_with(vec![FeatureChannel::DwellLog]));
        assert_eq!(rows.feature_rows.len(), 1);
        assert!((rows.feature_rows[0][0] - (2.0f32 + 1e-6).ln()).abs() < 1e-6);

        let rows = read_rows(
            &r,
            &spec_with(vec![FeatureChannel::Dwell, FeatureChannel::Dwell]),
        );
        assert_eq!(rows.feature_rows[0], rows.feature_rows[1]);
    }

    #[test]
    fn kmer_rows_are_observed_minus_expected() {
        let r = read();
        let rows = read_rows(
            &r,
            &spec_with(vec![
                FeatureChannel::LevelMean,
                FeatureChannel::KmerExpected,
                FeatureChannel::KmerResidual,
                FeatureChannel::KmerResidualAbs,
            ]),
        );
        let (mean, exp, resid, abs) = (
            &rows.feature_rows[0],
            &rows.feature_rows[1],
            &rows.feature_rows[2],
            &rows.feature_rows[3],
        );
        assert_eq!(exp, &vec![1.0, 2.0, 0.0, 4.0]);
        for i in 0..4 {
            assert!((resid[i] - (mean[i] - exp[i])).abs() < 1e-6);
            assert_eq!(abs[i], resid[i].abs());
        }
    }

    /// `level_skew`/`level_kurtosis` are exactly `span_stats`'s skew/kurtosis
    /// over each base's span -- the toy read's four spans are `[0,2)`, `[2,5)`,
    /// `[5,6)` and `[6,10)` of `0..10`, i.e. the issue's two-point, three-point,
    /// single-sample and four-point vectors.
    #[test]
    fn level_moment_rows_are_span_stats_moments() {
        let r = read();
        let rows = read_rows(
            &r,
            &spec_with(vec![
                FeatureChannel::LevelSkew,
                FeatureChannel::LevelKurtosis,
            ]),
        );
        let (skew, kurt) = (&rows.feature_rows[0], &rows.feature_rows[1]);
        for (i, &s) in skew.iter().enumerate() {
            assert!(s.abs() < 1e-7, "skew[{i}] = {s}");
        }
        let want_kurt = [-2.0f32, -1.5, 0.0, -1.36];
        for (i, (&k, &w)) in kurt.iter().zip(&want_kurt).enumerate() {
            assert!((k - w).abs() < 1e-6, "kurtosis[{i}]: {k} vs {w}");
        }

        // Asking for LevelSkew alone yields exactly one row.
        let rows = read_rows(&r, &spec_with(vec![FeatureChannel::LevelSkew]));
        assert_eq!(rows.feature_rows.len(), 1);
    }

    /// The rolling window pads its edges by repeating, so the first base's
    /// mean is not taken over a shorter window than the middle's.
    #[test]
    fn rolling_dwell_pads_by_repetition() {
        let (mean, sd) = rolling_dwell(&[2.0, 4.0, 6.0], 3);
        assert_eq!(
            mean,
            vec![(2.0 + 2.0 + 4.0) / 3.0, 4.0, (4.0 + 6.0 + 6.0) / 3.0]
        );
        assert!(sd[1] > 0.0);
    }

    #[test]
    fn a_window_inside_the_signal_is_copied_verbatim() {
        let r = read();
        let spec = spec_with(vec![FeatureChannel::Dwell]);
        let rows = read_rows(&r, &spec);
        // Base 1 starts at sample 2; the window is [0, 5).
        let c = cut_chunk(&r, &rows, &spec, 1).unwrap();
        assert_eq!(c.focus_signal_pos, 2);
        assert_eq!(c.signal, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    }

    /// A window that runs off either end pads with zeros and keeps its
    /// alignment: the samples that exist stay where the model expects them.
    #[test]
    fn an_overhanging_window_pads_rather_than_slides() {
        let r = read();
        let spec = spec_with(vec![FeatureChannel::Dwell]);
        let rows = read_rows(&r, &spec);
        // Base 0 starts at sample 0; the window is [-2, 3).
        let c = cut_chunk(&r, &rows, &spec, 0).unwrap();
        assert_eq!(c.signal, vec![0.0, 0.0, 0.0, 1.0, 2.0]);
        // Base 3 starts at sample 6; the window is [4, 9) — inside.
        let c = cut_chunk(&r, &rows, &spec, 3).unwrap();
        assert_eq!(c.signal, vec![4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    /// A feature window that runs off the start is padded on the LEFT, so
    /// offset 0 keeps landing on the anchor base rather than sliding onto its
    /// neighbour.
    #[test]
    fn feature_padding_keeps_the_anchor_in_place() {
        let r = read();
        let spec = spec_with(vec![FeatureChannel::Dwell]);
        let rows = read_rows(&r, &spec);
        // Offsets (-1, 1) at base 0: [-1, 0, 1] -> [pad, 2, 3].
        let c = cut_chunk(&r, &rows, &spec, 0).unwrap();
        assert_eq!(c.features, vec![0.0, 2.0, 3.0]);
        // ...and at base 3: [2, 3, off-the-end] -> [1, 4, pad].
        let c = cut_chunk(&r, &rows, &spec, 3).unwrap();
        assert_eq!(c.features, vec![1.0, 4.0, 0.0]);
    }

    #[test]
    fn a_base_outside_the_map_yields_no_chunk() {
        let r = read();
        let spec = spec_with(vec![FeatureChannel::Dwell]);
        let rows = read_rows(&r, &spec);
        assert!(cut_chunk(&r, &rows, &spec, 4).is_none());
        assert!(cut_chunk(&r, &rows, &spec, -1).is_none());
    }

    /// The residual channel is the current minus the base's expected level,
    /// and a base with no level contributes nothing rather than the raw
    /// current.
    #[test]
    fn the_residual_channel_zeroes_a_base_with_no_level() {
        let r = read();
        let spec = ChunkSpec {
            signal_channels: vec![SignalChannel::Current, SignalChannel::KmerResidual],
            ..spec_with(vec![])
        };
        let rows = read_rows(&r, &spec);
        let resid = &rows.sample_channels[1];
        // Base 2 spans sample 5 only and has expected level 0.
        assert_eq!(resid[5], 0.0);
        // Base 0 spans samples 0..2 with expected level 1.
        assert_eq!(&resid[0..2], &[-1.0, 0.0]);
    }

    /// Both tensors are laid out row-major with the spec's channels as rows,
    /// which is the only layout the caller can pin against a graph.
    #[test]
    fn tensors_are_channel_major() {
        let r = read();
        let spec = ChunkSpec {
            signal_channels: vec![SignalChannel::Current, SignalChannel::KmerResidual],
            ..spec_with(vec![FeatureChannel::Dwell, FeatureChannel::LevelMean])
        };
        let rows = read_rows(&r, &spec);
        let c = cut_chunk(&r, &rows, &spec, 1).unwrap();
        assert_eq!(c.signal.len(), 2 * spec.signal_len);
        assert_eq!(c.features.len(), 2 * spec.feature_width());
        assert_eq!(&c.signal[..spec.signal_len], &rows.sample_channels[0][0..5]);
    }

    #[test]
    fn base_onehot_encodes_n_as_a_cold_column() {
        let enc = base_onehot(b"ACN");
        assert_eq!(
            enc,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    fn signal_kmer_spec(
        signal_context: (i64, i64),
        signal_len: usize,
        ctx: KmerContext,
    ) -> ChunkSpec {
        ChunkSpec {
            signal_context,
            signal_len,
            base_justify: BaseJustify::Start,
            signal_channels: vec![SignalChannel::Current],
            seq_encoding: SeqEncoding::SignalKmer { ctx },
            ..ChunkSpec::default()
        }
    }

    /// rnabioco/escapepod-rs#388: when the requested window is wider than
    /// `signal_len`, `place_window` centre-crops it before copying — so
    /// `cut_chunk`'s `SignalKmer` arm must key `signal_kmer_inputs` off that
    /// same cropped origin, not the raw pre-crop request, or the emitted
    /// `sequence` tensor names a position `signal` never placed anything at.
    ///
    /// Deliberately checks `c.sequence` — what `cut_chunk` itself produced —
    /// rather than calling `signal_kmer_inputs` a second time with an
    /// independently recomputed window, which would pass even with the bug
    /// still in `cut_chunk` (it would just be testing `signal_kmer_inputs`
    /// and `placed_window` in isolation, not the call site that wires them
    /// together).
    #[test]
    fn signal_kmer_sequence_matches_the_cropped_signal_window() {
        let r = read();
        let ctx = KmerContext::new(1, 1);
        // Base 2 ('G') starts at sample 5; requested window [1, 9) is width
        // 8, three samples wider than signal_len=5 -> centre-cropped by 1 to
        // [2, 7) before place_window copies it.
        let spec = signal_kmer_spec((4, 4), 5, ctx);
        let rows = read_rows(&r, &spec);
        let c = cut_chunk(&r, &rows, &spec, 2).unwrap();

        assert_eq!(c.focus_signal_pos, 5);
        assert_eq!(c.signal, vec![2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(c.sequence_rows, ctx.channels());
        assert_eq!(c.sequence_cols, spec.signal_len);

        // Base 2's own-identity row (k-mer offset `before`, base 'G' = 2)
        // must be hot exactly where its real sample landed in `signal`
        // (index 3, == r.signal[5]) — not index 4, which is what `5 -
        // sig_start(1)` gives a caller that skips the crop (the pre-fix bug:
        // it names a position one past where the real sample is).
        let row = 4 * ctx.before + 2;
        assert_eq!(
            &c.sequence[row * spec.signal_len..(row + 1) * spec.signal_len],
            &[0.0, 0.0, 0.0, 1.0, 0.0]
        );
    }

    /// rnabioco/escapepod-rs#571: a centre-cropped window can still start
    /// before the signal does. Sample `k` lands at `k - start` there exactly as
    /// it does in the pad branch; copying `src[0..]` to `dst[0..]` instead
    /// slides the signal left by `-start`.
    #[test]
    fn a_cropped_window_that_underflows_the_signal_keeps_its_alignment() {
        // 1-based values, so a real sample is never mistaken for padding.
        let src: Vec<f32> = (1..=10).map(|v| v as f32).collect();
        let len = 6;
        for (start, end) in [(-3, 5), (-8, 4), (-3, 20), (-20, 2), (2, 12), (7, 19)] {
            let (placed, placed_end) = placed_window(start, end, len);
            assert!(end - start > len as i64, "[{start}, {end}) must crop");
            assert_eq!(placed_end - placed, len as i64);
            let want: Vec<f32> = (placed..placed_end)
                .map(|k| {
                    usize::try_from(k)
                        .ok()
                        .and_then(|k| src.get(k).copied())
                        .unwrap_or(0.0)
                })
                .collect();
            let mut dst = vec![f32::NAN; len];
            place_window(&src, start, end, len, &mut dst);
            assert_eq!(dst, want, "[{start}, {end}) placed at {placed}");
        }
    }

    /// The same defect seen from `cut_chunk`: `signal` and the `signal_kmer`
    /// tensor must agree about where a base sits (#571).
    #[test]
    fn signal_kmer_sequence_matches_a_cropped_window_that_underflows() {
        let r = read();
        let ctx = KmerContext::new(1, 1);
        // Base 1 ('C') spans samples [2, 5). The requested window [-3, 5) is
        // two samples wider than signal_len=6, so it is cropped to [-2, 4).
        let spec = signal_kmer_spec((5, 3), 6, ctx);
        let rows = read_rows(&r, &spec);
        let c = cut_chunk(&r, &rows, &spec, 1).unwrap();

        // Samples 0..4 at indices 2..6, after two padding zeros.
        assert_eq!(c.signal, vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let row = 4 * ctx.before + 1;
        assert_eq!(
            &c.sequence[row * spec.signal_len..(row + 1) * spec.signal_len],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        );
    }

    /// Regression: the narrower-or-equal (pad/underflow) branch never crops
    /// (`placed_window` returns the raw request unchanged), so this fix must
    /// leave its `sequence` tensor untouched.
    #[test]
    fn signal_kmer_sequence_is_unaffected_when_the_window_is_not_cropped() {
        let r = read();
        let ctx = KmerContext::new(1, 1);
        // Base 1 ('C') starts at sample 2; requested window [0, 5) is
        // exactly signal_len=5 wide, so this stays on the narrower-or-equal
        // branch (no crop).
        let spec = signal_kmer_spec((2, 3), 5, ctx);
        let rows = read_rows(&r, &spec);
        let c = cut_chunk(&r, &rows, &spec, 1).unwrap();

        assert_eq!(c.signal, vec![0.0, 1.0, 2.0, 3.0, 4.0]);

        // Base 1's own-identity row (k-mer offset `before`, base 'C' = 1)
        // spans samples [2, 5) — the base's whole span, since the window
        // isn't cropped and nothing pokes outside it.
        let row = 4 * ctx.before + 1;
        assert_eq!(
            &c.sequence[row * spec.signal_len..(row + 1) * spec.signal_len],
            &[0.0, 0.0, 1.0, 1.0, 1.0]
        );
    }
}
