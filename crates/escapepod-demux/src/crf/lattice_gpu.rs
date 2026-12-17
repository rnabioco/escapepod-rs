//! GPU CTC-CRF lattice decode — the batched counterpart to [`super::lattice`].
//!
//! Same two passes, same edge indexing, same tie-breaking; the difference is
//! that reads are decoded as one batch instead of one per rayon worker. See
//! [`super::lattice_gpu_kernel`] for why batching is what makes this a good GPU
//! fit when decoding a *single* read is not.
//!
//! Compiles its kernels with NVRTC at load time, exactly like
//! `escapepod_signal::dtw::cuda` — the CUDA driver and libnvrtc are needed at
//! run time, no toolkit at build time.
//!
//! The contract is the SIMD backends' contract: **same sequence**, not
//! bit-identical. `same_sequence_as_cpu` in the tests pins it against the scalar
//! reference over synthetic lattices.

use std::sync::{Arc, Mutex, MutexGuard};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use super::encoder::CrfError;
use super::lattice::CrfLayout;
use super::lattice_gpu_kernel as k;
use super::refchain::RefChains;

/// Threads per block for every kernel here.
///
/// Must be a power of two — the block reductions in the posterior and Viterbi
/// kernels halve the stride — and must equal `n_states` for the forward and
/// backward sweeps, which map one thread to one state. Every bonito CRF has
/// `n_states == 256`; a model with a different state count is rejected at load
/// rather than silently mis-launched.
const THREADS: usize = 256;

/// Widest `n_edges` the kernels size their per-thread accumulators for
/// (`CRF_MAX_EDGES`).
const MAX_EDGES: usize = 8;

/// Shared memory the reference scan will ask a block for.
///
/// It holds both of one read's chain-alpha buffers, so a panel fits when
/// `2 * n_cells * 4` bytes do. 48 KB is the per-block default every CUDA
/// architecture since Maxwell provides without an opt-in, which covers ~6 k
/// cells against the shipped 16-plex's 961. A wider panel is refused at upload
/// and keeps the CPU scan rather than raising the limit and depending on a
/// device attribute at launch.
const MAX_SHARED_BYTES: usize = 48 * 1024;

/// A reference panel's scan tables, resident on the device.
///
/// Uploaded once per panel by [`CrfLatticeGpu::upload_ref_chains`] and reused
/// for every batch; the panel does not change within a run.
pub struct RefScanDev {
    n_cells: usize,
    n_start: usize,
    n_refs: usize,
    stay: cudarc::driver::CudaSlice<u32>,
    move_off: cudarc::driver::CudaSlice<u32>,
    move_src: cudarc::driver::CudaSlice<u32>,
    move_score: cudarc::driver::CudaSlice<u32>,
    finals: cudarc::driver::CudaSlice<u32>,
}

impl RefScanDev {
    /// References scored per read — the width of one read's `ref_logp`.
    pub fn n_refs(&self) -> usize {
        self.n_refs
    }
}

/// What a scoring decode reads and writes, beyond the sequences.
///
/// Grouped rather than passed as three parameters because the two outputs are
/// only ever filled together, and only when `tables` is present: a decode
/// either scores references or it does not.
struct ScanArgs<'a> {
    tables: &'a RefScanDev,
    /// `batch * n_refs` values of `log P(reference | signal)`.
    ref_logp: &'a mut Vec<f32>,
    /// One mean per-timestep log-posterior per read, matching
    /// `CrfScratch::path_score() / t_len` on the CPU path.
    mean_logpost: &'a mut Vec<f32>,
}

/// How a score buffer packs its `(read, timestep)` rows.
///
/// The kernels address rows by stride rather than assuming a packing, so the
/// encoder's output can be decoded exactly as onnxruntime produced it. That
/// matters more than it sounds: de-interleaving `[T][batch]` into `[batch][T]`
/// on the host is 1.5 MB per read of pure memory movement, which is what the
/// CPU decode path had to do before it could start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreOrder {
    /// `[batch][t_len][n_score]`.
    BatchMajor,
    /// `[t_len][batch][n_score]` — onnxruntime's own time-major output.
    TimeMajor,
}

impl ScoreOrder {
    /// `(stride_b, stride_t)` in units of `n_score`-wide rows.
    fn strides(self, batch: usize, t_len: usize) -> (i32, i32) {
        match self {
            Self::BatchMajor => (t_len as i32, 1),
            Self::TimeMajor => (1, batch as i32),
        }
    }
}

/// How many CUDA devices this process can see, or `None` if the driver cannot
/// be reached at all.
///
/// This is the *visible* count, so it already honours `CUDA_VISIBLE_DEVICES`:
/// under SLURM `--gres=gpu:1` it is 1 no matter how many cards the node holds,
/// which is what makes multi-device placement safe to enable by default. Ordinals
/// `0..count` index the same devices onnxruntime's `device_id` does.
///
/// Kept as a re-export rather than a second implementation: `--device auto` asks
/// the same question from [`crate::cuda`] before any CRF code is reachable, and
/// two probes that could disagree about how many GPUs exist is not a thing worth
/// owning.
pub use crate::cuda::visible_device_count;

/// The decode's device buffers, kept between batches.
///
/// onnxruntime's arenas share this card and never give memory back, so a buffer
/// allocated per batch competes with them on every batch. On a 12 GB card they
/// eventually held everything, the decode could not get its own few hundred
/// megabytes, and halving the batch did not help: the memory was not the
/// batch's to free (#557). Holding the buffers means the decode cannot lose
/// them once it has them.
struct Workspace {
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    path: CudaSlice<u8>,
    score: CudaSlice<f32>,
    ref_logp: CudaSlice<f32>,
}

impl Workspace {
    fn fits(&self, lattice: usize, steps: usize, refs: usize) -> bool {
        self.alpha.len() >= lattice && self.path.len() >= steps && self.ref_logp.len() >= refs
    }
}

/// References per read the workspace is sized for before a panel is known. A
/// wider panel grows it once.
const RESERVE_REFS: usize = 128;

/// A CUDA device with the lattice kernels loaded.
///
/// Build once and reuse: NVRTC compilation and module load are amortised across
/// every batch.
pub struct CrfLatticeGpu {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    layout: CrfLayout,
    /// Device buffers every decode reuses; see [`Workspace`].
    workspace: Mutex<Option<Workspace>>,
    /// Held so the device's primary context outlives the stream and module.
    _ctx: Arc<CudaContext>,
}

impl CrfLatticeGpu {
    /// Initialise on CUDA device 0 and compile the kernels.
    pub fn new(layout: CrfLayout) -> Result<Self, CrfError> {
        Self::new_on_device(layout, 0)
    }

    /// Initialise on a specific CUDA device ordinal.
    pub fn new_on_device(layout: CrfLayout, ordinal: usize) -> Result<Self, CrfError> {
        if layout.n_states != THREADS {
            return Err(CrfError::Load(format!(
                "GPU lattice decode needs n_states == {THREADS}, got {}. This model's \
                 geometry ({}^{}) is valid but unsupported on the GPU path; it decodes \
                 correctly on the CPU.",
                layout.n_states, layout.n_base, layout.state_len
            )));
        }
        if layout.n_edges > MAX_EDGES {
            return Err(CrfError::Load(format!(
                "GPU lattice decode supports at most {MAX_EDGES} edges, got {}",
                layout.n_edges
            )));
        }
        let ctx =
            CudaContext::new(ordinal).map_err(|e| CrfError::Load(format!("CUDA init: {e}")))?;
        let stream = ctx.default_stream();
        let ptx = compile_ptx(k::KERNEL_SRC)
            .map_err(|e| CrfError::Load(format!("CRF lattice kernel compilation: {e}")))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| CrfError::Load(format!("CRF lattice module load: {e}")))?;
        Ok(Self {
            stream,
            module,
            layout,
            workspace: Mutex::new(None),
            _ctx: ctx,
        })
    }

    pub fn layout(&self) -> &CrfLayout {
        &self.layout
    }

    /// Take the device memory a `batch`-read decode needs now, before
    /// onnxruntime's arenas have grown into it.
    pub fn reserve(&self, batch: usize, t_len: usize) -> Result<(), CrfError> {
        let mut slot = self.lock_workspace();
        self.workspace_for(&mut slot, batch, t_len, RESERVE_REFS)
            .map(|_| ())
    }

    fn lock_workspace(&self) -> MutexGuard<'_, Option<Workspace>> {
        self.workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The workspace, grown if this batch needs more than it holds.
    ///
    /// Grown by replacement: the old buffers go first, so growing never needs
    /// both sets at once.
    fn workspace_for<'a>(
        &self,
        slot: &'a mut Option<Workspace>,
        batch: usize,
        t_len: usize,
        n_refs: usize,
    ) -> Result<&'a mut Workspace, CrfError> {
        let lattice = batch * (t_len + 1) * self.layout.n_states;
        let (steps, refs) = (batch * t_len, (batch * n_refs).max(1));
        if slot.as_ref().is_some_and(|w| w.fits(lattice, steps, refs)) {
            return Ok(slot.as_mut().expect("checked above"));
        }
        *slot = None;
        let dev = |e: cudarc::driver::DriverError| CrfError::Decode(e.to_string());
        Ok(slot.insert(Workspace {
            alpha: self.stream.alloc_zeros(lattice).map_err(dev)?,
            beta: self.stream.alloc_zeros(lattice).map_err(dev)?,
            path: self.stream.alloc_zeros(steps).map_err(dev)?,
            score: self.stream.alloc_zeros(steps).map_err(dev)?,
            ref_logp: self.stream.alloc_zeros(refs).map_err(dev)?,
        }))
    }

    fn func(&self, name: &'static str) -> Result<CudaFunction, CrfError> {
        self.module
            .load_function(name)
            .map_err(|e| CrfError::Decode(format!("kernel `{name}`: {e}")))
    }

    /// Decode a `[batch][t_len][n_score]` buffer.
    ///
    /// Halves and retries on device out-of-memory: the batch axis is
    /// independent, so a split batch decodes to the same sequences.
    pub fn decode_batch(
        &self,
        scores: &[f32],
        t_len: usize,
        alphabet: &[u8],
    ) -> Result<Vec<String>, CrfError> {
        self.decode(scores, t_len, alphabet, ScoreOrder::BatchMajor)
    }

    /// Decode onnxruntime's time-major `[t_len][batch][n_score]` output as it
    /// stands, with no host-side de-interleave.
    ///
    /// Unlike [`decode_batch`](Self::decode_batch) this cannot split itself on
    /// device out-of-memory — a sub-batch is strided rather than contiguous
    /// here — so the OOM is returned for the caller's own batch halving to
    /// handle. `CrfEncoderGpu::run_and_decode` already does exactly that, and
    /// halving there shrinks the encode as well as the decode.
    pub fn decode_time_major(
        &self,
        scores: &[f32],
        t_len: usize,
        alphabet: &[u8],
    ) -> Result<Vec<String>, CrfError> {
        self.decode(scores, t_len, alphabet, ScoreOrder::TimeMajor)
    }

    fn decode(
        &self,
        scores: &[f32],
        t_len: usize,
        alphabet: &[u8],
        order: ScoreOrder,
    ) -> Result<Vec<String>, CrfError> {
        let n_score = self.layout.n_score;
        if alphabet.len() != self.layout.n_edges {
            return Err(CrfError::Decode(format!(
                "alphabet has {} symbols, expected {}",
                alphabet.len(),
                self.layout.n_edges
            )));
        }
        let per_read = t_len
            .checked_mul(n_score)
            .ok_or_else(|| CrfError::Decode("t_len * n_score overflows".to_string()))?;
        if per_read == 0 || !scores.len().is_multiple_of(per_read) {
            return Err(CrfError::Decode(format!(
                "score buffer is {} floats, not a multiple of t_len * n_score = {per_read}",
                scores.len()
            )));
        }
        let batch = scores.len() / per_read;
        if batch == 0 {
            return Ok(Vec::new());
        }
        self.decode_chunked(scores, batch, t_len, alphabet, per_read, order)
    }

    fn decode_chunked(
        &self,
        scores: &[f32],
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
        per_read: usize,
        order: ScoreOrder,
    ) -> Result<Vec<String>, CrfError> {
        match self.decode_one(scores, batch, t_len, alphabet, order) {
            // Only batch-major buffers can be split here; see decode_time_major.
            Err(CrfError::Decode(msg))
                if is_oom(&msg) && batch > 1 && order == ScoreOrder::BatchMajor =>
            {
                let half = batch.div_ceil(2);
                let mut first = self.decode_chunked(
                    &scores[..half * per_read],
                    half,
                    t_len,
                    alphabet,
                    per_read,
                    order,
                )?;
                first.extend(self.decode_chunked(
                    &scores[half * per_read..],
                    batch - half,
                    t_len,
                    alphabet,
                    per_read,
                    order,
                )?);
                Ok(first)
            }
            other => other,
        }
    }

    /// Upload a panel's scan tables once, for reuse across every batch.
    ///
    /// They are a property of the reference panel, not of a batch — a few
    /// hundred kilobytes that would otherwise be re-uploaded per call.
    ///
    /// Fails, rather than mis-launching, when the panel's two alpha buffers
    /// would not fit in shared memory. The caller keeps the CPU scan for that
    /// case, so a wide panel is slower and never wrong.
    pub fn upload_ref_chains(&self, chains: &RefChains) -> Result<RefScanDev, CrfError> {
        let t = chains.gpu_tables(&self.layout);
        // The kernel accumulates a cell's terms in a fixed `float[CRF_MAX_EDGES]`,
        // so an over-wide fan-in would smash its own stack rather than fail. The
        // `n_edges` check in `new` already implies this bound (a move's source
        // drops one of `n_base` bases, so fan-in <= n_edges - 1), but that
        // coupling lives two types away from the array it protects.
        let fan = t
            .move_off
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0) as usize;
        if fan + 1 > MAX_EDGES {
            return Err(CrfError::Load(format!(
                "reference chains have fan-in {fan}, over the {} the GPU scan accumulates",
                MAX_EDGES - 1
            )));
        }
        let need = t.n_cells * 2 * 4;
        if need > MAX_SHARED_BYTES {
            return Err(CrfError::Load(format!(
                "reference panel needs {need} bytes of shared memory for the GPU scan \
                 ({} cells), over the {MAX_SHARED_BYTES} this path allocates; the CPU \
                 scan handles it",
                t.n_cells
            )));
        }
        let dev = |e: cudarc::driver::DriverError| CrfError::Load(e.to_string());
        Ok(RefScanDev {
            n_cells: t.n_cells,
            n_start: t.n_start,
            n_refs: chains.n_refs(),
            stay: self.stream.clone_htod(&t.stay).map_err(dev)?,
            move_off: self.stream.clone_htod(&t.move_off).map_err(dev)?,
            move_src: self.stream.clone_htod(&t.move_src).map_err(dev)?,
            move_score: self.stream.clone_htod(&t.move_score).map_err(dev)?,
            finals: self.stream.clone_htod(&t.finals).map_err(dev)?,
        })
    }

    /// [`decode_device_time_major`](Self::decode_device_time_major), also
    /// scoring every reference against the same lattice.
    ///
    /// This is what keeps `--ref-scores` on the device. Without it that flag
    /// copies the whole score tensor to the host and runs the CPU decode, which
    /// measured +57% wall and +5.5 cores while the card idled (#297).
    ///
    /// # Safety
    ///
    /// Identical to [`decode_device_time_major`](Self::decode_device_time_major).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_device_time_major_with_refs(
        &self,
        scores_dev: u64,
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
        tables: &RefScanDev,
        ref_logp: &mut Vec<f32>,
        mean_logpost: &mut Vec<f32>,
    ) -> Result<Vec<String>, CrfError> {
        if alphabet.len() != self.layout.n_edges {
            return Err(CrfError::Decode(format!(
                "alphabet has {} symbols, expected {}",
                alphabet.len(),
                self.layout.n_edges
            )));
        }
        ref_logp.clear();
        mean_logpost.clear();
        if batch == 0 || t_len == 0 {
            return Ok(Vec::new());
        }
        self.launch(
            Scores::Device(scores_dev),
            batch,
            t_len,
            alphabet,
            ScoreOrder::TimeMajor,
            Some(ScanArgs {
                tables,
                ref_logp,
                mean_logpost,
            }),
        )
    }

    /// [`decode_time_major`](Self::decode_time_major) with the reference scan,
    /// for scores still on the host.
    pub fn decode_time_major_with_refs(
        &self,
        scores: &[f32],
        t_len: usize,
        alphabet: &[u8],
        tables: &RefScanDev,
        ref_logp: &mut Vec<f32>,
        mean_logpost: &mut Vec<f32>,
    ) -> Result<Vec<String>, CrfError> {
        let per_read = t_len * self.layout.n_score;
        if per_read == 0 || !scores.len().is_multiple_of(per_read) {
            return Err(CrfError::Decode(format!(
                "score buffer is {} floats, not a multiple of t_len * n_score = {per_read}",
                scores.len()
            )));
        }
        ref_logp.clear();
        mean_logpost.clear();
        let batch = scores.len() / per_read;
        if batch == 0 {
            return Ok(Vec::new());
        }
        let mut work = self
            .stream
            .clone_htod(scores)
            .map_err(|e| CrfError::Decode(e.to_string()))?;
        self.launch(
            Scores::Owned(&mut work),
            batch,
            t_len,
            alphabet,
            ScoreOrder::TimeMajor,
            Some(ScanArgs {
                tables,
                ref_logp,
                mean_logpost,
            }),
        )
    }

    /// Decode scores that are **already on the device**, in onnxruntime's
    /// time-major `[t_len][batch][n_score]` order.
    ///
    /// This is the zero-copy path: onnxruntime's output is bound to CUDA memory
    /// and decoded where it lies, so the encoder's `t_len * n_score` floats per
    /// read never cross PCIe in either direction. That is ~1.5 MB per read each
    /// way at the RNA004 geometry, and it was the binding constraint once both
    /// the encoder and the decode were on the device.
    ///
    /// # Safety
    ///
    /// `scores_dev` must be
    /// - a CUDA device pointer on the **same device** this context was built on,
    /// - valid and unaliased for `batch * t_len * n_score` `f32`,
    /// - **writable** — pass 1 overwrites it in place with the log-posteriors,
    /// - and complete: any producing stream must have been synchronised, since
    ///   these kernels run on this context's own stream.
    ///
    /// The caller must keep the allocation alive until this returns.
    pub unsafe fn decode_device_time_major(
        &self,
        scores_dev: u64,
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
    ) -> Result<Vec<String>, CrfError> {
        if alphabet.len() != self.layout.n_edges {
            return Err(CrfError::Decode(format!(
                "alphabet has {} symbols, expected {}",
                alphabet.len(),
                self.layout.n_edges
            )));
        }
        if batch == 0 || t_len == 0 {
            return Ok(Vec::new());
        }
        self.launch(
            Scores::Device(scores_dev),
            batch,
            t_len,
            alphabet,
            ScoreOrder::TimeMajor,
            None,
        )
    }

    /// Upload a host buffer, then run the same launch sequence.
    fn decode_one(
        &self,
        scores: &[f32],
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
        order: ScoreOrder,
    ) -> Result<Vec<String>, CrfError> {
        // The encoder's own [dest][edge] order is what every kernel reads, so
        // this is uploaded once and worked on in place — no transpose pass and
        // no second score buffer.
        let mut work = self
            .stream
            .clone_htod(scores)
            .map_err(|e| CrfError::Decode(e.to_string()))?;
        self.launch(
            Scores::Owned(&mut work),
            batch,
            t_len,
            alphabet,
            order,
            None,
        )
    }

    /// The kernel sequence, plus the guarantee that nothing is still running
    /// over `scores` when this returns — including when it returns an error.
    ///
    /// The success path synchronises at the end anyway. The error path is the
    /// one that matters, and only on the zero-copy route: `scores` there is
    /// onnxruntime's own output allocation, borrowed. If a launch fails midway,
    /// earlier kernels are still enqueued and reading it, and returning
    /// immediately lets `run_zero_copy` drop the binding and hand that block
    /// back to ORT's BFC arena. `run_and_decode` then retries with half the
    /// rows, ORT hands the *same* block out for the retry's encoder output, and
    /// the orphaned kernels are still writing to it — corrupted scores decoded
    /// into confident, wrong barcode calls, or an illegal-access abort.
    ///
    /// A failed sync is discarded: the launch error is the useful one, and a
    /// sticky device error would only mask it.
    fn launch(
        &self,
        scores: Scores<'_>,
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
        order: ScoreOrder,
        scan: Option<ScanArgs<'_>>,
    ) -> Result<Vec<String>, CrfError> {
        let out = self.launch_kernels(scores, batch, t_len, alphabet, order, scan);
        if out.is_err() {
            let _ = self.stream.synchronize();
        }
        out
    }

    /// The kernel sequence, over scores that are on the device either way.
    #[allow(clippy::too_many_arguments)]
    fn launch_kernels(
        &self,
        scores: Scores<'_>,
        batch: usize,
        t_len: usize,
        alphabet: &[u8],
        order: ScoreOrder,
        mut scan: Option<ScanArgs<'_>>,
    ) -> Result<Vec<String>, CrfError> {
        let CrfLayout {
            n_states,
            n_edges,
            n_base,
            n_score,
            ..
        } = self.layout;
        let group = self.layout.group();
        let lattice = batch * (t_len + 1) * n_states;

        let dev = |e: cudarc::driver::DriverError| CrfError::Decode(e.to_string());

        let n_refs = scan.as_ref().map_or(0, |a| a.tables.n_refs);
        let mut slot = self.lock_workspace();
        let Workspace {
            alpha,
            beta,
            path,
            score,
            ref_logp,
        } = self.workspace_for(&mut slot, batch, t_len, n_refs)?;
        // Reused, so cleared: each batch starts from the zeros a fresh
        // allocation used to give it.
        self.stream
            .memset_zeros(&mut alpha.slice_mut(..lattice))
            .map_err(dev)?;
        self.stream
            .memset_zeros(&mut beta.slice_mut(..lattice))
            .map_err(dev)?;
        self.stream
            .memset_zeros(&mut path.slice_mut(..batch * t_len))
            .map_err(dev)?;
        // Only the scoring path reports `mean_logpost`; the kernel takes a null
        // pointer otherwise.
        let null_dev: u64 = 0;
        let scoring = scan.is_some();
        if scoring {
            self.stream
                .memset_zeros(&mut score.slice_mut(..batch * t_len))
                .map_err(dev)?;
            self.stream
                .memset_zeros(&mut ref_logp.slice_mut(..batch * n_refs))
                .map_err(dev)?;
        }

        let (t_i, ns_i, ne_i, nb_i, g_i) = (
            t_len as i32,
            n_states as i32,
            n_edges as i32,
            n_base as i32,
            group as i32,
        );
        let (sb_i, st_i) = order.strides(batch, t_len);
        // Forward and backward run in the same launch, as blockIdx.y 0 and 1.
        let sweep_cfg = LaunchConfig {
            grid_dim: (batch as u32, 2, 1),
            block_dim: (n_states as u32, 1, 1),
            shared_mem_bytes: (n_states * 4) as u32,
        };
        let step_cfg = LaunchConfig {
            grid_dim: (batch as u32, t_len as u32, 1),
            block_dim: (THREADS as u32, 1, 1),
            // edge scores + one reduction slot per thread (+ an int key slot
            // for the Viterbi argmax, which is the larger of the two).
            shared_mem_bytes: ((n_score + THREADS * 2) * 4) as u32,
        };

        // ---- Pass 1: posteriors under the log semiring ----
        self.sweep(
            &scores,
            alpha,
            beta,
            &sweep_cfg,
            t_i,
            ns_i,
            ne_i,
            nb_i,
            g_i,
            sb_i,
            st_i,
            k::SEMIRING_LOG,
        )?;
        // ---- The constrained reference scan, if asked for ----
        //
        // Here and nowhere else: it reads the *raw* scores, and the posterior
        // kernel below overwrites them in place. Same constraint, same slot, as
        // the CPU path's own scan.
        if let Some(args) = &mut scan {
            self.ref_scan(
                &scores,
                args.tables,
                alpha,
                ref_logp,
                batch,
                t_len,
                sb_i,
                st_i,
                args.ref_logp,
            )?;
        }

        {
            let floor = super::lattice::POSTERIOR_FLOOR;
            let f = self.func(k::POSTERIOR_KERNEL_NAME)?;
            let mut b = self.stream.launch_builder(&f);
            push_scores(&mut b, &scores);
            b.arg(&*alpha)
                .arg(&*beta)
                .arg(&t_i)
                .arg(&ns_i)
                .arg(&ne_i)
                .arg(&nb_i)
                .arg(&g_i)
                .arg(&sb_i)
                .arg(&st_i)
                .arg(&floor);
            unsafe { b.launch(step_cfg) }.map_err(dev)?;
        }

        // ---- Pass 2: Viterbi over the log-posteriors ----
        self.sweep(
            &scores,
            alpha,
            beta,
            &sweep_cfg,
            t_i,
            ns_i,
            ne_i,
            nb_i,
            g_i,
            sb_i,
            st_i,
            k::SEMIRING_MAX,
        )?;
        {
            let f = self.func(k::VITERBI_KERNEL_NAME)?;
            let mut b = self.stream.launch_builder(&f);
            push_scores(&mut b, &scores);
            b.arg(&*alpha).arg(&*beta).arg(&mut *path);
            if scoring {
                b.arg(&mut *score);
            } else {
                b.arg(&null_dev);
            }
            b.arg(&t_i)
                .arg(&ns_i)
                .arg(&ne_i)
                .arg(&nb_i)
                .arg(&g_i)
                .arg(&sb_i)
                .arg(&st_i);
            unsafe { b.launch(step_cfg) }.map_err(dev)?;
        }

        self.stream.synchronize().map_err(dev)?;
        let host_path = self
            .stream
            .clone_dtoh(&path.slice(..batch * t_len))
            .map_err(dev)?;

        // `path_score` per read: the max over timesteps, matching
        // `CrfScratch::path_score`. `batch * t_len` floats is 614 KB at batch
        // 512 — a thousandth of the score tensor this path exists not to copy.
        if let Some(out) = &mut scan {
            let raw = self
                .stream
                .clone_dtoh(&score.slice(..batch * t_len))
                .map_err(dev)?;
            out.mean_logpost.clear();
            out.mean_logpost.extend(raw.chunks(t_len).map(|c| {
                let best = c.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                best / (t_len.max(1) as f32)
            }));
        }

        Ok(host_path
            .chunks(t_len)
            .map(|p| {
                let mut s = String::with_capacity(t_len);
                for &c in p {
                    if c != 0 {
                        s.push(alphabet[c as usize] as char);
                    }
                }
                s
            })
            .collect())
    }

    /// Launch the constrained scan and bring back `log P(reference | signal)`.
    ///
    /// Normalisation by `logZ_full` happens inside the kernel, so the only
    /// thing crossing PCIe is `batch * n_refs` floats — **32 KB at batch 512
    /// and a 16-plex**, against the 786 MB of raw scores the host scan needs.
    /// Doing it on the host instead would mean gathering `alpha`'s last row per
    /// read, which is a strided read over a 157 MB buffer: larger than the
    /// transfer this path exists to remove.
    #[allow(clippy::too_many_arguments)]
    fn ref_scan(
        &self,
        scores: &Scores<'_>,
        tables: &RefScanDev,
        alpha: &CudaSlice<f32>,
        logp: &mut CudaSlice<f32>,
        batch: usize,
        t_len: usize,
        sb: i32,
        st: i32,
        out: &mut Vec<f32>,
    ) -> Result<(), CrfError> {
        let dev = |e: cudarc::driver::DriverError| CrfError::Decode(e.to_string());
        let n_states = self.layout.n_states;
        let n_refs = tables.n_refs;

        // One block per read, both alpha buffers on chip. A grid-stride loop
        // over cells means the block width does not have to reach `n_cells`.
        let threads = tables.n_cells.min(THREADS) as u32;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: (tables.n_cells * 2 * 4) as u32,
        };
        let (t_i, nsc_i, nsg_i, nc_i, nst_i, nr_i) = (
            t_len as i32,
            self.layout.n_score as i32,
            n_states as i32,
            tables.n_cells as i32,
            tables.n_start as i32,
            n_refs as i32,
        );
        {
            let f = self.func(k::REFSCAN_KERNEL_NAME)?;
            let mut b = self.stream.launch_builder(&f);
            push_scores(&mut b, scores);
            b.arg(alpha)
                .arg(&tables.stay)
                .arg(&tables.move_off)
                .arg(&tables.move_src)
                .arg(&tables.move_score)
                .arg(&tables.finals)
                .arg(&mut *logp)
                .arg(&t_i)
                .arg(&nsc_i)
                .arg(&nsg_i)
                .arg(&nc_i)
                .arg(&nst_i)
                .arg(&nr_i)
                .arg(&sb)
                .arg(&st);
            unsafe { b.launch(cfg) }.map_err(dev)?;
        }

        // Only the normalised scores come back: batch * n_refs floats.
        self.stream.synchronize().map_err(dev)?;
        *out = self
            .stream
            .clone_dtoh(&logp.slice(..batch * n_refs))
            .map_err(dev)?;
        Ok(())
    }

    /// The fused forward+backward launch: one grid, `blockIdx.y` picking the
    /// direction, so both sweeps of a pass go out together.
    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        scores: &Scores<'_>,
        alpha: &mut cudarc::driver::CudaSlice<f32>,
        beta: &mut cudarc::driver::CudaSlice<f32>,
        cfg: &LaunchConfig,
        t: i32,
        ns: i32,
        ne: i32,
        nb: i32,
        g: i32,
        sb: i32,
        st: i32,
        semiring: i32,
    ) -> Result<(), CrfError> {
        let f = self.func(k::SWEEP_KERNEL_NAME)?;
        let mut b = self.stream.launch_builder(&f);
        push_scores(&mut b, scores);
        b.arg(alpha)
            .arg(beta)
            .arg(&t)
            .arg(&ns)
            .arg(&ne)
            .arg(&nb)
            .arg(&g)
            .arg(&sb)
            .arg(&st)
            .arg(&semiring);
        unsafe { b.launch(*cfg) }
            .map(|_| ())
            .map_err(|e| CrfError::Decode(e.to_string()))
    }
}

/// Where a launch's score buffer lives.
///
/// Both variants reach the kernel as the same 8-byte device address — a
/// `CudaSlice` pushes its own pointer, a raw `u64` pushes itself — so one kernel
/// serves the uploaded and the zero-copy paths without a second signature.
enum Scores<'a> {
    /// Uploaded and owned by this decode.
    Owned(&'a mut cudarc::driver::CudaSlice<f32>),
    /// Device memory owned by someone else, e.g. onnxruntime's bound output.
    /// Validity is the caller's obligation — see
    /// [`CrfLatticeGpu::decode_device_time_major`].
    Device(u64),
}

fn push_scores<'b>(args: &mut cudarc::driver::LaunchArgs<'b>, scores: &'b Scores<'_>) {
    match scores {
        Scores::Owned(s) => args.arg(&**s),
        Scores::Device(p) => args.arg(p),
    };
}

/// CUDA reports device OOM as a message, not a typed error, and every layer
/// words it differently. Kept in step with `encoder_gpu::is_oom`.
///
/// Underscores are folded to spaces first so the driver's `CUDA_ERROR_OUT_OF_MEMORY`
/// and a prose "out of memory" are one pattern rather than two — matching the
/// driver form on the nose is easy to get wrong, and getting it wrong turns a
/// batch that only needed halving into a dead run.
pub(crate) fn is_oom(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase().replace('_', " ");
    m.contains("out of memory")
        || m.contains("outofmemory")
        || m.contains("oom")
        // The runtime API's spelling, via onnxruntime.
        || m.contains("cudaerrormemoryallocation")
        // onnxruntime's BFC arena, which never says "out of memory" at all.
        || m.contains("failed to allocate")
        // The same arena's *limit* check, worded differently: with a
        // `gpu_mem_limit` set (`ESCAPEPOD_GPU_MEM_LIMIT_MB`) the arena refuses
        // before the device does, as "Available memory of N is smaller than
        // requested bytes of M". Missing it killed a run at a 3 GB cap on its
        // first batch (#557) instead of halving.
        || m.contains("smaller than requested bytes")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oom_detection_covers_the_driver_shapes() {
        assert!(is_oom("CUDA_ERROR_OUT_OF_MEMORY"));
        assert!(is_oom(
            "DriverError(CUDA_ERROR_OUT_OF_MEMORY, out of memory)"
        ));
        assert!(is_oom(
            "bfc_arena.cc:359 void* onnxruntime::BFCArena::AllocateRawInternal(size_t, bool, \
             onnxruntime::Stream*) Available memory of 470396160 is smaller than requested \
             bytes of 786432000"
        ));
        assert!(!is_oom("invalid device ordinal"));
    }
}
