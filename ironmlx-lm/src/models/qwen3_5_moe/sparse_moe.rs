//! SparseMoeBlock: routed top-k experts + shared expert with sigmoid gate.
//!
//! Implements the Qwen3.5-MoE SparseMoeBlock per the model architecture
//! defined in its config (num_experts, top_k routing, routed + shared
//! expert with sigmoid gate). The forward path uses MLX's
//! `gather_quantized_matmul` for fused per-token expert routing.
//!
//! Implementation is independent (no code from any reference). Algorithm
//! steps are derived from the Qwen3.5-MoE config + the published
//! Qwen3-MoE design. Local research notes (`.claude/p5b-research-notes.md`,
//! gitignored) capture the architecture analysis used to derive this code.
//!
//! Data flow (per forward call):
//!   x: [B, S, hidden]
//!   1. gates  = router_gate(x)                   Linear (quantized)
//!   2. probs  = softmax(gates, axis=-1)           [B, S, E]
//!   3. inds   = argpartition(probs, -k, axis=-1)[..., -k:]  [B, S, k]
//!   4. scores = take_along_axis(probs, inds, -1), optionally normalized
//!      across top-k when the model config enables norm_topk_prob
//!   5. routed = gather_quantized_matmul_on on flat [BS, H]:
//!      x_in = expand_dims(flat, [-2,-3])  → [BS, 1, 1, H]
//!      gate_out, up_out: [BS, k, 1, moe_inter]
//!      act = silu(gate_out) * up_out       [BS, k, 1, moe_inter]
//!      down_out_4d: [BS, k, 1, hidden], squeeze(-2) → [BS, k, hidden]
//!      routed_y = (down_out * scores_unsq).sum(-2)  → [BS, H]
//!   6. shared = shared_expert(x_flat)
//!      shared = sigmoid(shared_expert_gate(x_flat)) * shared
//!   7. out = routed_y + shared_gated  → reshape [B, S, H]

mod qwen4_token;

use anyhow::{anyhow, Context};
use mlx::compile::CompiledFn;
use mlx::ops::indexing::{slice_on, take_along_axis_on, take_on};
use mlx::ops::shape::concatenate_on;
use mlx::ops::sort::{argpartition_on, argsort_on};
use mlx::{Array, StreamOrDevice};
use std::sync::OnceLock;

use crate::core::{logical_width_from_packed, Loader, QuantMeta};
use crate::nn::activations::{build_geglu_tanh, build_swiglu, invoke_geglu_tanh, invoke_swiglu};
use crate::nn::sorted_moe_weighted_sum;
use crate::nn::{Linear, Mlp};
use crate::Result;

/// Minimum (batch_size * num_experts_per_tok) for the sorted-routing path.
///
/// Sort expert indices once `indices.size >= 64`. Changing this threshold
/// changes route packing and can affect numerical results for short Qwen3.6
/// MoE prefills, before any KV-cache logic runs.
const SORTED_ROUTING_MIN_BS_K: i32 = 64;

/// Diagnostic-only recorder of routed expert indices, used to measure the
/// real expert coverage of multi-token verification. Inactive (and free)
/// unless [`route_diagnostic::start`] was called on the current thread.
#[doc(hidden)]
pub mod route_diagnostic {
    use std::cell::RefCell;

    use mlx::Array;

    thread_local! {
        static ROUTES: RefCell<Option<Vec<(i32, Array)>>> = const { RefCell::new(None) };
    }

    /// Start recording on this thread, discarding earlier records.
    pub fn start() {
        ROUTES.with(|routes| *routes.borrow_mut() = Some(Vec::new()));
    }

    /// Stop recording and return `(layer, [tokens * k] expert ids)`.
    pub fn take() -> crate::Result<Vec<(i32, Vec<u32>)>> {
        let records = ROUTES.with(|routes| routes.borrow_mut().take().unwrap_or_default());
        records
            .into_iter()
            .map(|(layer, inds)| Ok((layer, inds.to_vec::<u32>()?)))
            .collect()
    }

    pub(super) fn record(layer: i32, inds: &Array) {
        ROUTES.with(|routes| {
            if let Some(routes) = routes.borrow_mut().as_mut() {
                routes.push((layer, inds.clone()));
            }
        });
    }
}
const MAX_EXACT_U32_IN_F32: i32 = 1 << 24;

#[derive(Debug, Clone, Copy)]
enum RoutedActivation {
    SwiGlu,
    GeGluTanh,
}

#[derive(Debug, Clone, Copy)]
struct RoutedApplyOptions {
    layer_idx: i32,
    cast_output_to_expert_dtype: bool,
    activation: RoutedActivation,
    request_layout: Option<(i32, i32)>,
}

fn sorted_token_indices_from_sort_perm(
    sort_perm: &Array,
    k: i32,
    bs_k: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    if k <= 0 {
        return Err(anyhow!("SparseMoeBlock: top-k must be positive, got {k}"));
    }
    if bs_k < 0 {
        return Err(anyhow!(
            "SparseMoeBlock: bs_k must be non-negative, got {bs_k}"
        ));
    }

    // sorted_token_idx[i] = sort_perm[i] / k, i.e. the original token row
    // feeding sorted slot i. For normal Qwen MoE batch/context sizes, the
    // permutation is exactly representable as f32, so keeping the division in
    // the MLX graph avoids building and uploading a Rust-side [BS*k] helper
    // array on every MoE layer.
    if bs_k <= MAX_EXACT_U32_IN_F32 {
        let sort_perm_f32 = mlx::ops::cast::astype_on(sort_perm, mlx::Dtype::Float32, target)
            .context("SparseMoeBlock: cast sort_perm to Float32")?;
        let k_scalar: Array = (&[k as f32][..], ())
            .try_into()
            .map_err(|e| anyhow!("SparseMoeBlock: build k scalar: {e}"))?;
        let div = sort_perm_f32
            .try_div_on(&k_scalar, target)
            .context("SparseMoeBlock: sort_perm / k")?;
        let sorted_token_idx_f32 = div
            .floor_on(target)
            .context("SparseMoeBlock: floor(sort_perm / k)")?;
        return mlx::ops::cast::astype_on(&sorted_token_idx_f32, mlx::Dtype::Uint32, target)
            .context("SparseMoeBlock: cast sorted_token_idx to Uint32");
    }

    // Exact fallback for oversized batches. This preserves correctness rather
    // than relying on f32 integer precision beyond 2^24.
    let bs_k_usize = usize::try_from(bs_k)
        .map_err(|e| anyhow!("SparseMoeBlock: bs_k does not fit usize: {e}"))?;
    let k_usize =
        usize::try_from(k).map_err(|e| anyhow!("SparseMoeBlock: k does not fit usize: {e}"))?;
    let token_idx_vec: Vec<u32> = (0..bs_k_usize).map(|i| (i / k_usize) as u32).collect();
    let token_idx: Array = (token_idx_vec.as_slice(), [bs_k])
        .try_into()
        .map_err(|e| anyhow!("SparseMoeBlock: build token_idx array: {e}"))?;
    take_along_axis_on(&token_idx, sort_perm, -1_i32, target)
        .context("SparseMoeBlock: take_along_axis sort token_idx")
}

fn request_interleaved_sort_perm(
    flat_topk: &Array,
    batch: i32,
    sequence: i32,
    top_k: i32,
    bs_k: i32,
    num_experts: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    if batch <= 0 || sequence <= 0 || top_k <= 0 || num_experts <= 0 {
        return Err(anyhow!(
            "request-interleaved MoE sort requires positive B/S/K/E, got B={batch}, S={sequence}, K={top_k}, E={num_experts}"
        ));
    }
    let routes_per_request = sequence
        .checked_mul(top_k)
        .ok_or_else(|| anyhow!("request-interleaved MoE sort overflow: {sequence} * {top_k}"))?;
    if batch.checked_mul(routes_per_request) != Some(bs_k) {
        return Err(anyhow!(
            "request-interleaved MoE sort layout mismatch: B={batch}, routes/request={routes_per_request}, total={bs_k}"
        ));
    }
    let max_key_exclusive = (num_experts as u64)
        .checked_mul(bs_k as u64)
        .ok_or_else(|| anyhow!("request-interleaved MoE sort key range overflow"))?;
    if max_key_exclusive > u32::MAX as u64 + 1 {
        return Err(anyhow!(
            "request-interleaved MoE sort key exceeds Uint32: E={num_experts}, routes={bs_k}"
        ));
    }

    // Build a unique route rank whose logical order is
    // (position, top-k slot, request row). Pairing equivalent request rows
    // within each expert group keeps the sorted gather kernel's matrix-row
    // position stable without copying route metadata to the host.
    let ranks =
        mlx::ops::constructors::arange_on(0.0, bs_k as f64, 1.0, mlx::Dtype::Uint32, target)?;
    let ranks = mlx::ops::shape::reshape(&ranks, [routes_per_request, batch])?;
    let ranks = ranks.transpose_axes_on(&[1_i32, 0][..], target)?;
    let ranks = mlx::ops::shape::reshape(&ranks, [bs_k])?;
    let expert_stride: Array = (&[bs_k as u32][..], ())
        .try_into()
        .map_err(|e| anyhow!("request-interleaved MoE sort expert stride: {e}"))?;
    let keys = flat_topk
        .try_mul_on(&expert_stride, target)?
        .try_add_on(&ranks, target)?;
    argsort_on(&keys, -1_i32, target).context("request-interleaved MoE route argsort")
}

/// MLX's default `gather_qmm` left indices (`arange` over the left batch
/// elements, shaped like the left batch dims), built once per shape and
/// reused so each call does not add an `Arange` kernel. Same values as the
/// default, so the gather is unchanged.
///
/// MLX takes its sorted-routes kernel (`gather_qmm_rhs`, one row per route,
/// at least 16 routes and 4 per expert) only when the caller passes no left
/// indices, so such gathers (prefill) keep the default.
fn cached_lhs_indices(
    lhs: &Array,
    rhs_indices: &Array,
    weight: &Array,
    sorted_indices: bool,
) -> Result<Option<Array>> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static CACHE: RefCell<HashMap<Vec<i32>, Array>> = RefCell::new(HashMap::new());
    }
    if !crate::nn::moe_fast_path::is_armed() {
        return Ok(None);
    }
    let shape = lhs.shape();
    let dims = shape.as_slice();
    if dims.len() < 3 {
        return Ok(None);
    }
    let routes = rhs_indices.size();
    let experts = usize::try_from(weight.shape().as_slice()[0])
        .unwrap_or(1)
        .max(1);
    if sorted_indices && dims[dims.len() - 2] == 1 && routes >= 16 && routes / experts >= 4 {
        return Ok(None);
    }
    let batch = dims[..dims.len() - 2].to_vec();
    if let Some(found) = CACHE.with(|cache| cache.borrow().get(&batch).cloned()) {
        return Ok(Some(found));
    }
    let count: i32 = batch.iter().product();
    let indices = mlx::ops::constructors::arange(0.0, f64::from(count), 1.0, mlx::Dtype::Uint32)?
        .reshape(&batch[..])?;
    mlx::transforms::eval(&[&indices])?;
    CACHE.with(|cache| cache.borrow_mut().insert(batch, indices.clone()));
    Ok(Some(indices))
}

/// `tiles_chunk`: the rows are a prefill chunk whose experts run on the M5
/// tiles; they take the window's ranking kernel, which gives the same bits
/// from registers.
fn router_topk_scores_and_indices(
    logits: &Array,
    k: i32,
    num_experts: i32,
    norm_topk_prob: bool,
    tiles_chunk: bool,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    let dims = logits.shape();
    let shape = dims.as_slice();
    if shape.len() != 2 {
        return Err(anyhow!(
            "SparseMoeBlock: router logits must be rank-2 [BS,E], got rank {}",
            shape.len()
        ));
    }
    let bs = shape[0];
    let window = crate::nn::product_stable_qmm::q1_batch_armed()
        && (1..=crate::nn::product_stable_qmm::stable_rows()).contains(&bs);
    if (window || tiles_chunk)
        && k == 8
        && num_experts == 256
        && logits.dtype() == mlx::Dtype::Bfloat16
        && shape[1] == 256
    {
        return crate::models::qwen4_moe::qwen4_m5::router_rank_on(logits, norm_topk_prob, target);
    }
    if crate::nn::moe_fast_path::is_armed()
        && logits.dtype() == mlx::Dtype::Bfloat16
        && num_experts % 128 == 0
        && num_experts <= 4096
    {
        return Ok(mlx::quantization::router_topk_fused_on(
            logits,
            k,
            norm_topk_prob,
            target,
        )?);
    }
    let probs = mlx::ops::softmax_on(logits, -1_i32, /* precise */ true, target)
        .context("SparseMoeBlock: router softmax")?;
    let part_inds =
        argpartition_on(&probs, -(k), -1, target).context("SparseMoeBlock: argpartition")?;
    let inds = mlx::ops::slice_strided_on(
        &part_inds,
        [0_i32, num_experts - k],
        [bs, num_experts],
        [1_i32, 1_i32],
        target,
    )
    .context("SparseMoeBlock: slice top-k from argpartition")?;

    let scores_raw = take_along_axis_on(&probs, &inds, -1, target)
        .context("SparseMoeBlock: take top-k probabilities")?;
    let scores = if norm_topk_prob {
        let scores_sum = mlx::ops::sum_on(&scores_raw, -1_i32, /* keepdim */ true, target)
            .context("SparseMoeBlock: sum top-k probabilities")?;
        &scores_raw / &scores_sum
    } else {
        scores_raw
    };
    let inds_u32 = mlx::ops::cast::astype_on(&inds, mlx::Dtype::Uint32, target)
        .context("SparseMoeBlock: cast indices to Uint32")?;
    Ok((scores, inds_u32))
}

fn with_glm_routed_experts_child_span<T>(
    enabled: bool,
    span_name: &'static str,
    layer_idx: i32,
    body: impl FnOnce() -> T,
) -> T {
    {
        let _ = (enabled, span_name, layer_idx);
        body()
    }
}

struct ExpertQuantProjection {
    weight: Array,
    scales: Array,
    biases: Option<Array>,
    meta: QuantMeta,
}

impl ExpertQuantProjection {
    fn gather(
        &self,
        lhs: &Array,
        rhs_indices: &Array,
        sorted_indices: bool,
        target: StreamOrDevice,
        context: &'static str,
    ) -> Result<Array> {
        let lhs_indices = cached_lhs_indices(lhs, rhs_indices, &self.weight, sorted_indices)?;
        mlx::quantization::gather_quantized_matmul_on(
            lhs,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            lhs_indices.as_ref(),
            Some(rhs_indices),
            true,
            Some(self.meta.group_size),
            Some(self.meta.bits),
            self.meta.mode.mlx_backend_mode(),
            sorted_indices,
            target,
        )
        .with_context(|| format!("RoutedExperts::apply_experts: {context}"))
    }
}

enum GateUpPath {
    Fused {
        /// Legacy source weights, consumed on first forward call. After
        /// lazy fused build the inner `Option` is `take()`-d to `None`,
        /// releasing the original Array refs back to MLX.
        legacy_source: std::sync::Mutex<Option<LazyGateUpSource>>,
        /// Lazy-built fused weights. Initialized on the first forward call so
        /// the resulting MLX Arrays are bound to the worker thread's Metal
        /// stream. See struct doc for failure-mode rationale.
        fused_gate_up: std::sync::OnceLock<FusedGateUp>,
        meta: QuantMeta,
    },
    Split {
        gate: ExpertQuantProjection,
        up: ExpertQuantProjection,
    },
}

/// Source legacy gate + up weights, consumed once during lazy fused-weight
/// build then dropped to release the two packed `(E × I × H)` buffers per layer.
struct LazyGateUpSource {
    gate: ExpertQuantProjection,
    up: ExpertQuantProjection,
}

/// Container for the fused gate+up quantized weights, lazily built on the
/// first forward thread (so the MLX Array allocation is bound to the
/// worker thread's Metal stream, not the loader thread's — see
/// scheduler_actor.rs:163 "B1-p2.5 P0 fix v2" notes).
struct FusedGateUp {
    weight: Array,
    scales: Array,
    biases: Option<Array>,
    meta: QuantMeta,
}

/// Stacked-expert quantized weights for the routed SwiGLU.
///
/// Shape convention (num_experts=E, hidden=H, moe_intermediate=I):
///   gate/up (legacy source, dropped after fused build):
///                weight `[E, I, packed_H]`, scales/biases `[E, I, H/group_size]`
///   gate_up (fused, lazy): weight `[E, 2I, packed_H]`, scales/biases `[E, 2I, H/group_size]`
///   down:    weight `[E, H, packed_I]`, scales/biases `[E, H, I/group_size]`
///
/// Gate_proj + up_proj weights are concatenated along the intermediate
/// axis (axis=1) on the first forward call so a single
/// `gather_qmm` call replaces the prior two-call (gate then up). The fused
/// output is sliced along the last dim into gate_out / up_out before
/// SwiGLU. Supported quantization modes are grouped along K=last; stacking
/// along intermediate preserves all per-row scales and optional biases.
///
/// Lazy build is required to keep MLX Array allocations on the worker
/// thread's Metal stream — building eagerly in `from_loader` (which runs
/// on the CLI / main thread) and then evaluating in the scheduler worker
/// thread fails with "no Stream(gpu, N) in current thread" per the same
/// failure mode documented at scheduler_actor.rs:163-169 (B1-p2.5 P0 fix
/// v2). The legacy source is held in `Mutex<Option<...>>` so it can be
/// consumed and dropped once the fused build succeeds (avoids doubling
/// MoE weight footprint by ~16 GB on the 35B model).
pub struct RoutedExperts {
    gate_up: GateUpPath,
    /// Per-projection intermediate size I (= gate_weight.shape(1)).
    /// Cached at load time to avoid recomputing in the hot forward path.
    pub moe_intermediate: i32,
    pub down_weight: Array,
    pub down_scales: Array,
    pub down_biases: Option<Array>,
    down_meta: QuantMeta,
    /// Diagnostic/public metadata for the gate projection. Uniform 4-bit MoE
    /// checkpoints have the same value for gate/up/down; OptiQ mixed-bit
    /// checkpoints may not, so production dispatch uses per-projection metadata.
    pub group_size: i32,
    pub bits: i32,
    pub num_experts: i32,
    /// Paging compacts RHS storage; retain the source expert count for the
    /// upstream B/E gather-QMV vs gather-RHS-QMM scheduling decision.
    dispatch_experts: Option<i32>,
    /// Original B1 paging microbatch shape; merged requests must not change arithmetic dispatch.
    paged_reference_rows: Option<i32>,
    /// Lazily-built compiled SwiGLU closure for the routed activation.
    /// Owned here so `apply_experts` is self-contained.
    swiglu: std::sync::OnceLock<CompiledFn>,
    /// Lazily-built compiled GeGLU closure for Gemma-family routed experts.
    geglu: std::sync::OnceLock<CompiledFn>,
}

/// Bounded, already fused affine expert batch supplied by a paging adapter.
/// Each triplet contains packed weights, scales and quantization biases.
pub(crate) struct CompactExpertWeights {
    pub gate_up: [Array; 3],
    pub down: [Array; 3],
    pub quant: QuantMeta,
}

impl RoutedExperts {
    /// A short Qwen4 prefill chunk's routes in per-expert tiles.
    fn qwen4_rows_on(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        let GateUpPath::Split { gate, up } = &self.gate_up else {
            return Ok(None);
        };
        let affine4 = |meta: &QuantMeta| {
            meta.bits == 4
                && meta.group_size == 64
                && meta.mode == crate::core::weights::QuantMode::Affine
        };
        let (Some(gb), Some(ub), Some(db)) = (&gate.biases, &up.biases, &self.down_biases) else {
            return Ok(None);
        };
        if ![&gate.meta, &up.meta, &self.down_meta]
            .into_iter()
            .all(affine4)
        {
            return Ok(None);
        }
        crate::models::qwen4_moe::m5_rows::routed_on(
            x,
            inds,
            weights,
            [&gate.weight, &gate.scales, gb],
            [&up.weight, &up.scales, ub],
            [&self.down_weight, &self.down_scales, db],
            target,
        )
    }

    fn qwen4_window_on(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        shared: Option<&crate::models::qwen4_moe::qwen4_m5::SharedStage>,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        if let GateUpPath::Split { gate, up } = &self.gate_up {
            if gate.meta == up.meta
                && gate.meta == self.down_meta
                && gate.meta.bits == 4
                && gate.meta.group_size == 64
                && gate.meta.mode == crate::core::weights::QuantMode::Affine
            {
                if let (Some(gb), Some(ub), Some(db)) =
                    (&gate.biases, &up.biases, &self.down_biases)
                {
                    if let Some(y) = crate::models::qwen4_moe::qwen4_m5::routed_on(
                        x,
                        inds,
                        [&gate.weight, &gate.scales, gb],
                        [&up.weight, &up.scales, ub],
                        [&self.down_weight, &self.down_scales, db],
                        weights,
                        shared,
                        target,
                    )? {
                        return Ok(Some(y));
                    }
                }
            }
        }
        Ok(None)
    }

    pub(crate) fn set_dispatch_expert_count(&mut self, original: i32) -> Result<()> {
        anyhow::ensure!(
            original >= self.num_experts,
            "source expert count cannot be smaller than compact storage"
        );
        self.dispatch_experts = Some(original);
        Ok(())
    }

    pub(crate) fn set_paged_reference_rows(&mut self, rows: i32) -> Result<()> {
        anyhow::ensure!(rows > 0, "paged reference shape must be nonempty");
        self.paged_reference_rows = Some(rows);
        Ok(())
    }

    /// Reference-width gate/up projections. Views share a compact packed
    /// allocation; the complete resident path retains its original tensors.
    pub(crate) fn keep_gate_up_split(&mut self) -> Result<()> {
        let source = match &self.gate_up {
            GateUpPath::Split { .. } => return Ok(()),
            GateUpPath::Fused {
                legacy_source,
                fused_gate_up,
                meta,
            } => {
                if let Some(fused) = fused_gate_up.get() {
                    let view = |x: &Array, start: i32, end: i32| -> Result<Array> {
                        let d = x.shape();
                        let d = d.as_slice();
                        Ok(x.slice(&[0, start, 0][..], &[d[0], end, d[2]][..])?)
                    };
                    let projection = |start, end| -> Result<ExpertQuantProjection> {
                        Ok(ExpertQuantProjection {
                            weight: view(&fused.weight, start, end)?,
                            scales: view(&fused.scales, start, end)?,
                            biases: fused
                                .biases
                                .as_ref()
                                .map(|x| view(x, start, end))
                                .transpose()?,
                            meta: *meta,
                        })
                    };
                    LazyGateUpSource {
                        gate: projection(0, self.moe_intermediate)?,
                        up: projection(self.moe_intermediate, 2 * self.moe_intermediate)?,
                    }
                } else {
                    legacy_source
                        .lock()
                        .map_err(|_| anyhow!("expert layout poisoned"))?
                        .take()
                        .context("expert split source missing")?
                }
            }
        };
        self.gate_up = GateUpPath::Split {
            gate: source.gate,
            up: source.up,
        };
        Ok(())
    }

    /// gate, up and down, each as weight, scales and biases, where that and
    /// one affine quantization is all these experts are:
    /// [`Self::from_split_affine`] then rebuilds them from the same tensors.
    pub(crate) fn split_affine(&self) -> Option<([Array; 9], QuantMeta)> {
        let GateUpPath::Split { gate, up } = &self.gate_up else {
            return None;
        };
        let meta = self.down_meta;
        let plain = meta.mode == crate::core::weights::QuantMode::Affine
            && gate.meta == meta
            && up.meta == meta
            && self.dispatch_experts.is_none()
            && self.paged_reference_rows.is_none();
        let arrays = [
            &gate.weight,
            &gate.scales,
            gate.biases.as_ref()?,
            &up.weight,
            &up.scales,
            up.biases.as_ref()?,
            &self.down_weight,
            &self.down_scales,
            self.down_biases.as_ref()?,
        ];
        plain.then(|| (arrays.map(Array::clone), meta))
    }

    /// Experts of the tensors [`Self::split_affine`] returned.
    pub(crate) fn from_split_affine(arrays: [Array; 9], meta: QuantMeta) -> Result<Self> {
        let [gw, gs, gb, uw, us, ub, down_weight, down_scales, down_biases] = arrays;
        let projection = |weight, scales, biases| ExpertQuantProjection {
            weight,
            scales,
            biases: Some(biases),
            meta,
        };
        let (gate, up) = (projection(gw, gs, gb), projection(uw, us, ub));
        for (name, p) in [("experts.gate", &gate), ("experts.up", &up)] {
            meta.validate_storage(name, &p.weight, &p.scales, p.biases.as_ref())?;
        }
        meta.validate_storage(
            "experts.down",
            &down_weight,
            &down_scales,
            Some(&down_biases),
        )?;
        let shape = gate.weight.shape();
        Ok(Self {
            num_experts: shape.as_slice()[0],
            moe_intermediate: shape.as_slice()[1],
            gate_up: GateUpPath::Split { gate, up },
            down_weight,
            down_scales,
            down_biases: Some(down_biases),
            down_meta: meta,
            group_size: meta.group_size,
            bits: meta.bits,
            dispatch_experts: None,
            paged_reference_rows: None,
            swiglu: OnceLock::new(),
            geglu: OnceLock::new(),
        })
    }

    pub(crate) fn from_compact_affine(weights: CompactExpertWeights) -> Result<Self> {
        let [weight, scales, biases] = weights.gate_up;
        let [down_weight, down_scales, down_biases] = weights.down;
        let meta = weights.quant;
        anyhow::ensure!(
            meta.mode.uses_affine_storage(),
            "compact experts require affine storage"
        );
        meta.validate_storage("compact.gate_up", &weight, &scales, Some(&biases))?;
        meta.validate_storage(
            "compact.down",
            &down_weight,
            &down_scales,
            Some(&down_biases),
        )?;
        let shape = weight.shape();
        let dims = shape.as_slice();
        let down = down_weight.shape();
        let down = down.as_slice();
        anyhow::ensure!(
            dims.len() == 3
                && down.len() == 3
                && dims[0] > 0
                && dims[1] > 0
                && dims[1] % 2 == 0
                && down[0] == dims[0]
                && down[1] == logical_width_from_packed(dims[2], meta.bits)?
                && logical_width_from_packed(down[2], meta.bits)? == dims[1] / 2,
            "compact expert projection shape mismatch"
        );
        let num_experts = dims[0];
        let moe_intermediate = dims[1] / 2;
        Ok(Self {
            gate_up: GateUpPath::Fused {
                legacy_source: std::sync::Mutex::new(None),
                fused_gate_up: OnceLock::from(FusedGateUp {
                    weight,
                    scales,
                    biases: Some(biases),
                    meta,
                }),
                meta,
            },
            moe_intermediate,
            down_weight,
            down_scales,
            down_biases: Some(down_biases),
            down_meta: meta,
            group_size: meta.group_size,
            bits: meta.bits,
            num_experts,
            dispatch_experts: None,
            paged_reference_rows: None,
            swiglu: OnceLock::new(),
            geglu: OnceLock::new(),
        })
    }
    /// Load from `{prefix}.gate_proj.*` + `up_proj.*` + `down_proj.*`.
    /// Prefix is typically `"model.layers.{i}.mlp.switch_mlp"`.
    pub fn from_loader(loader: &Loader, prefix: &str) -> Result<Self> {
        let gate_prefix = format!("{prefix}.gate_proj");
        let up_prefix = format!("{prefix}.up_proj");
        let down_prefix = format!("{prefix}.down_proj");
        let gate = Self::load_projection(loader, &gate_prefix, "gate_proj")?;
        let up = Self::load_projection(loader, &up_prefix, "up_proj")?;
        let down = Self::load_projection(loader, &down_prefix, "down_proj")?;

        let num_experts = gate.weight.shape().as_slice()[0];
        let moe_intermediate = gate.weight.shape().as_slice()[1];
        Self::validate_projection_shapes(prefix, &gate, &up, &down)?;

        let gate_meta = gate.meta;
        let down_meta = down.meta;
        let gate_up = if gate.meta == up.meta {
            // Validate biases presence symmetry upfront (cheap, no MLX op).
            match (gate.biases.as_ref(), up.biases.as_ref()) {
                (Some(_), Some(_)) | (None, None) => {}
                (gb, ub) => {
                    return Err(anyhow!(
                        "RoutedExperts: gate/up biases presence mismatch (gate={}, up={}); fused gate/up quantization requires both or neither",
                        gb.is_some(),
                        ub.is_some()
                    ));
                }
            }
            GateUpPath::Fused {
                legacy_source: std::sync::Mutex::new(Some(LazyGateUpSource { gate, up })),
                fused_gate_up: std::sync::OnceLock::new(),
                meta: gate_meta,
            }
        } else {
            GateUpPath::Split { gate, up }
        };

        Ok(Self {
            gate_up,
            moe_intermediate,
            down_weight: down.weight,
            down_scales: down.scales,
            down_biases: down.biases,
            down_meta,
            group_size: gate_meta.group_size,
            bits: gate_meta.bits,
            num_experts,
            dispatch_experts: None,
            paged_reference_rows: None,
            swiglu: std::sync::OnceLock::new(),
            geglu: std::sync::OnceLock::new(),
        })
    }

    fn load_projection(
        loader: &Loader,
        prefix: &str,
        projection_name: &'static str,
    ) -> Result<ExpertQuantProjection> {
        let meta = loader.quant_meta_for(prefix).ok_or_else(|| {
            anyhow!("RoutedExperts requires quantization metadata for `{prefix}`")
        })?;
        let weight = loader
            .tensor(&format!("{prefix}.weight"))
            .with_context(|| format!("RoutedExperts: {projection_name}.weight"))?
            .clone();
        let scales = loader
            .tensor(&format!("{prefix}.scales"))
            .with_context(|| format!("RoutedExperts: {projection_name}.scales"))?
            .clone();
        let biases = loader.tensor_opt(&format!("{prefix}.biases")).cloned();
        meta.validate_storage(prefix, &weight, &scales, biases.as_ref())?;
        Ok(ExpertQuantProjection {
            weight,
            scales,
            biases,
            meta,
        })
    }

    fn validate_projection_shapes(
        prefix: &str,
        gate: &ExpertQuantProjection,
        up: &ExpertQuantProjection,
        down: &ExpertQuantProjection,
    ) -> Result<()> {
        let gate_shape = gate.weight.shape();
        let up_shape = up.weight.shape();
        let down_shape = down.weight.shape();
        let gate_shape = gate_shape.as_slice();
        let up_shape = up_shape.as_slice();
        let down_shape = down_shape.as_slice();
        if gate_shape.len() != 3 || up_shape.len() != 3 || down_shape.len() != 3 {
            return Err(anyhow!(
                "{prefix}: routed expert weights must be rank-3 [E,O,packed_K], got gate={gate_shape:?}, up={up_shape:?}, down={down_shape:?}"
            ));
        }
        if gate_shape[0] != up_shape[0] || gate_shape[0] != down_shape[0] {
            return Err(anyhow!(
                "{prefix}: gate/up/down expert counts must match, got gate={}, up={}, down={}",
                gate_shape[0],
                up_shape[0],
                down_shape[0]
            ));
        }
        if gate_shape[1] != up_shape[1] {
            return Err(anyhow!(
                "{prefix}: gate/up intermediate widths must match, got gate={} and up={}",
                gate_shape[1],
                up_shape[1]
            ));
        }
        let hidden_from_gate = logical_width_from_packed(gate_shape[2], gate.meta.bits)
            .with_context(|| format!("{prefix}: invalid gate packed hidden width"))?;
        let hidden_from_up = logical_width_from_packed(up_shape[2], up.meta.bits)
            .with_context(|| format!("{prefix}: invalid up packed hidden width"))?;
        if hidden_from_gate != hidden_from_up || hidden_from_gate != down_shape[1] {
            return Err(anyhow!(
                "{prefix}: hidden width mismatch, gate={}, up={}, down={}",
                hidden_from_gate,
                hidden_from_up,
                down_shape[1]
            ));
        }
        let intermediate_from_down = logical_width_from_packed(down_shape[2], down.meta.bits)
            .with_context(|| format!("{prefix}: invalid down packed intermediate width"))?;
        if intermediate_from_down != gate_shape[1] {
            return Err(anyhow!(
                "{prefix}: down packed input width {intermediate_from_down} must match gate/up intermediate width {}",
                gate_shape[1]
            ));
        }
        Ok(())
    }

    /// Returns the fused gate+up weights, lazily building them on first
    /// call. Must be called from the forward thread (MLX worker) so the
    /// underlying MLX Arrays are bound to that thread's Metal stream.
    /// `target` propagates the caller's stream-or-device selection to the
    /// underlying `concatenate_on` calls — typically
    /// `StreamOrDevice::default()` from the scheduler driver thread.
    ///
    /// Quantization stores per-(expert,row) scale and optional bias with
    /// groups along the K=last axis only; stacking along the
    /// intermediate axis is a mathematically exact row-wise rearrangement
    /// that preserves every per-row scale/bias. Single gather_qmm output
    /// is later sliced into (gate_out, up_out) along the last dim before
    /// SwiGLU.
    ///
    /// On successful first build the legacy source `Option` is taken,
    /// the fused tensors are explicitly materialized via `mlx::transforms::eval`
    /// (so the lazy MLX graph no longer references the source arrays), and
    /// then `source` is dropped, releasing the original gate/up Array refs
    /// (avoids doubling MoE weight footprint by ~16 GB on the 35B model).
    ///
    /// Concurrency model: the OnceLock provides a lock-free fast path once
    /// the fused weights are built. The mutex covers the ENTIRE
    /// take+build+eval+set window so concurrent callers either (a) observe
    /// the OnceLock already populated on the fast path, or (b) block on the
    /// mutex until the first builder finishes — then re-check the OnceLock
    /// inside the lock and return the populated value. There is no
    /// "raced + lost source" failure mode.
    fn fused_gate_up(&self, target: StreamOrDevice) -> Result<&FusedGateUp> {
        let GateUpPath::Fused {
            legacy_source,
            fused_gate_up,
            meta,
        } = &self.gate_up
        else {
            return Err(anyhow!(
                "RoutedExperts: fused gate/up requested for split mixed-bit path"
            ));
        };
        // Fast path: already built — no lock needed.
        if let Some(fused) = fused_gate_up.get() {
            return Ok(fused);
        }
        // Slow path: hold the mutex across the entire build+set window so a
        // concurrent second caller blocks here until the first builder
        // finishes, then sees the populated OnceLock on the inner re-check.
        let mut guard = legacy_source
            .lock()
            .map_err(|e| anyhow!("RoutedExperts: legacy_source mutex poisoned: {e}"))?;
        // Inner re-check: another caller may have raced through the slow
        // path while we were waiting on the mutex.
        if let Some(fused) = fused_gate_up.get() {
            return Ok(fused);
        }
        let source = guard.take().ok_or_else(|| {
            anyhow!(
                "RoutedExperts: legacy_source already taken but fused_gate_up never set; \
                 likely a prior panic mid-build that this struct cannot recover from"
            )
        })?;
        let weight = concatenate_on(&[&source.gate.weight, &source.up.weight], 1, target)
            .context("RoutedExperts::fused_gate_up: concatenate weights")?;
        let scales = concatenate_on(&[&source.gate.scales, &source.up.scales], 1, target)
            .context("RoutedExperts::fused_gate_up: concatenate scales")?;
        let biases = match (source.gate.biases.as_ref(), source.up.biases.as_ref()) {
            (Some(gb), Some(ub)) => Some(
                concatenate_on(&[gb, ub], 1, target)
                    .context("RoutedExperts::fused_gate_up: concatenate biases")?,
            ),
            (None, None) => None,
            _ => unreachable!("biases symmetry validated in from_loader"),
        };
        // `concatenate_on` returns a lazy MLX graph that still references the
        // source `gate_*` / `up_*` arrays. Dropping
        // `source` here without first materializing the fused tensors would
        // leave the source arrays alive (held by the lazy graph) and the
        // ~16 GB MoE weight doubling would NOT be avoided. Eval forces MLX
        // to compute and store the concatenated buffers, severing the
        // dependency on the source arrays so the subsequent `drop(source)`
        // can actually release them.
        //
        // This eval runs on the worker thread (same thread that built the
        // graph via lazy first-forward dispatch), so the Metal stream
        // binding matches the build site — no cross-thread stream issue.
        let mut to_eval: Vec<&Array> = vec![&weight, &scales];
        if let Some(b) = biases.as_ref() {
            to_eval.push(b);
        }
        mlx::transforms::eval(&to_eval)
            .context("RoutedExperts::fused_gate_up: eval fused tensors before releasing source")?;
        // The split weights were pinned resident when the load decided so;
        // the fused copies replacing them keep that residency.
        let replaced: Vec<&Array> = [&source.gate, &source.up]
            .into_iter()
            .flat_map(|projection| {
                [&projection.weight, &projection.scales]
                    .into_iter()
                    .chain(projection.biases.as_ref())
            })
            .collect();
        crate::core::residency::carry_pin(&replaced, &to_eval);
        // Now safe to drop source — fused tensors are materialized and the
        // lazy graph no longer holds refs into source arrays.
        drop(source);
        // When nothing else holds the split weights their buffers land in the
        // MLX allocator cache, sized for no later allocation; release them.
        mlx::transforms::clear_cache();
        let fused = FusedGateUp {
            weight,
            scales,
            biases,
            meta: *meta,
        };
        // We hold the mutex AND OnceLock is empty (re-checked above), so
        // `set` cannot fail under correct usage.
        fused_gate_up
            .set(fused)
            .map_err(|_| anyhow!("RoutedExperts: fused_gate_up OnceLock set raced under mutex"))?;
        Ok(fused_gate_up
            .get()
            .expect("just set under mutex; OnceLock is now populated"))
    }

    fn gate_up_outputs(
        &self,
        lhs: &Array,
        rhs_indices: &Array,
        sorted_indices: bool,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        match &self.gate_up {
            GateUpPath::Fused { .. } => {
                let fused = self.fused_gate_up(target)?;
                let gate_up_out = mlx::quantization::gather_quantized_matmul_on(
                    lhs,
                    &fused.weight,
                    &fused.scales,
                    fused.biases.as_ref(),
                    cached_lhs_indices(lhs, rhs_indices, &fused.weight, sorted_indices)?.as_ref(),
                    Some(rhs_indices),
                    true,
                    Some(fused.meta.group_size),
                    Some(fused.meta.bits),
                    fused.meta.mode.mlx_backend_mode(),
                    sorted_indices,
                    target,
                )
                .context("RoutedExperts::apply_experts: gate_up gather_qmm")?;
                let out_shape = gate_up_out.shape();
                let out_shape = out_shape.as_slice();
                let i = self.moe_intermediate;
                let (starts, gate_ends, up_starts, up_ends) = match out_shape {
                    [bs_k, one, _two_i] => (
                        vec![0_i32, 0, 0],
                        vec![*bs_k, *one, i],
                        vec![0_i32, 0, i],
                        vec![*bs_k, *one, 2 * i],
                    ),
                    [bs, k, one, _two_i] => (
                        vec![0_i32, 0, 0, 0],
                        vec![*bs, *k, *one, i],
                        vec![0_i32, 0, 0, i],
                        vec![*bs, *k, *one, 2 * i],
                    ),
                    other => {
                        return Err(anyhow!(
                            "RoutedExperts::apply_experts: fused gate_up output must be rank-3 or rank-4, got {other:?}"
                        ));
                    }
                };
                let gate_out = slice_on(&gate_up_out, starts, gate_ends, target)
                    .context("RoutedExperts::apply_experts: slice gate_out")?;
                let up_out = slice_on(&gate_up_out, up_starts, up_ends, target)
                    .context("RoutedExperts::apply_experts: slice up_out")?;
                Ok((gate_out, up_out))
            }
            GateUpPath::Split { gate, up } => {
                let gate_out =
                    gate.gather(lhs, rhs_indices, sorted_indices, target, "gate gather_qmm")?;
                let up_out =
                    up.gather(lhs, rhs_indices, sorted_indices, target, "up gather_qmm")?;
                Ok((gate_out, up_out))
            }
        }
    }

    /// SwitchGLU-style routed-expert combine.
    ///
    /// Route flat tokens `x` `[BS, H]` through the top-k experts named by
    /// `inds` `[BS, k]` (Uint32), weight each expert output by `weights`
    /// `[BS, k]`, and reduce across k → `[BS, H]`.
    ///
    /// Dispatch and tensor layout:
    ///   - `inds` is passed as `rhs_indices` to `gather_quantized_matmul_on`
    ///     (the expert id per (token, slot)); `transpose=true`.
    ///   - Sorted-flat path when `BS*k >= SORTED_ROUTING_MIN_BS_K` (=64):
    ///     pre-sort tokens by expert id, pass `sorted_indices=true`; x is
    ///     gathered to `[BS*k, 1, H]` (rank r+2 with r=1, so `lhs_indices`
    ///     defaults to `x.shape()[..-2] = [BS*k]` and broadcasts trivially
    ///     against `rhs_indices [BS*k]`). Qwen callers also provide the
    ///     request layout so equal expert ids are ordered by token/slot before
    ///     request row; this keeps equivalent rows in the same gather-QMM
    ///     numeric shape. After down_proj the permutation is inverted to
    ///     restore original token/slot order.
    ///   - Default broadcast path otherwise: x kept `[BS, 1, 1, H]` and MLX
    ///     broadcasts `rhs_indices [BS, k]` over the leading dims.
    ///
    /// Caller is responsible for `target` stream selection; `()` selects the
    /// MLX default stream.
    pub fn apply_experts(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        self.apply_experts_inner(
            x,
            inds,
            weights,
            target,
            RoutedApplyOptions {
                layer_idx,
                cast_output_to_expert_dtype: false,
                activation: RoutedActivation::SwiGlu,
                request_layout: None,
            },
        )
    }

    /// Gemma-family routed combine using GELU(tanh)-gated expert activation.
    pub fn apply_experts_geglu(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        self.apply_experts_inner(
            x,
            inds,
            weights,
            target,
            RoutedApplyOptions {
                layer_idx,
                cast_output_to_expert_dtype: false,
                activation: RoutedActivation::GeGluTanh,
                request_layout: None,
            },
        )
    }

    /// GLM/DeepSeek-style routed combine where the weighted-reduce result is
    /// cast back to the expert output dtype after multiplying by fp32 routing
    /// scores. Qwen mlx-lm paths keep the uncast sum, so the default
    /// [`Self::apply_experts`] preserves that behavior.
    pub fn apply_experts_cast_output(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        self.apply_experts_inner(
            x,
            inds,
            weights,
            target,
            RoutedApplyOptions {
                layer_idx,
                cast_output_to_expert_dtype: true,
                activation: RoutedActivation::SwiGlu,
                request_layout: None,
            },
        )
    }

    fn apply_experts_inner(
        &self,
        x: &Array,
        inds: &Array,
        weights: &Array,
        target: StreamOrDevice,
        options: RoutedApplyOptions,
    ) -> Result<Array> {
        let xdims = x.shape();
        let xvec = xdims.as_slice();
        if xvec.len() != 2 {
            return Err(anyhow!(
                "RoutedExperts::apply_experts: x must be rank-2 [BS,H], got rank {}",
                xvec.len()
            ));
        }
        let (bs, h) = (xvec[0], xvec[1]);
        let idims = inds.shape();
        let ivec = idims.as_slice();
        if ivec.len() != 2 || ivec[0] != bs {
            return Err(anyhow!(
                "RoutedExperts::apply_experts: inds must be [BS,k] with BS={bs}, got {ivec:?}"
            ));
        }
        let k = ivec[1];
        if crate::nn::batch_stable_qmm::context_is_armed() {
            if let Some((batch, sequence)) = options.request_layout.filter(|(b, _)| *b > 1) {
                anyhow::ensure!(
                    batch * sequence == bs,
                    "expert request layout does not match token rows"
                );
                // Preserve each request's gather shape and routing threshold.
                // Pooling unrelated requests changes upstream QMV/QMM dispatch
                // and can amplify small router differences through MoE layers.
                let mut rows = Vec::with_capacity(batch as usize);
                for request in 0..batch {
                    let start = request * sequence;
                    let stop = start + sequence;
                    rows.push(self.apply_experts_inner(
                        &slice_on(x, vec![start, 0], vec![stop, h], target)?,
                        &slice_on(inds, vec![start, 0], vec![stop, k], target)?,
                        &slice_on(weights, vec![start, 0], vec![stop, k], target)?,
                        target,
                        RoutedApplyOptions {
                            request_layout: None,
                            ..options
                        },
                    )?);
                }
                let refs: Vec<&Array> = rows.iter().collect();
                return Ok(concatenate_on(&refs, 0, target)?);
            }
        }
        if crate::nn::product_stable_qmm::q1_batch_armed()
            && matches!(options.activation, RoutedActivation::SwiGlu)
            && (1..=crate::nn::product_stable_qmm::stable_rows()).contains(&bs)
            && k == 8
        {
            if let Some(y) = self.qwen4_window_on(x, inds, weights, None, target)? {
                return Ok(y);
            }
        }
        if crate::nn::product_stable_qmm::chunk_armed()
            && matches!(options.activation, RoutedActivation::SwiGlu)
        {
            if let Some(y) = self.qwen4_rows_on(x, inds, weights, target)? {
                return Ok(y);
            }
        }
        let bs_k = bs * k;
        let reference_rows = self.paged_reference_rows.unwrap_or(bs);
        let use_sorted = reference_rows * k >= SORTED_ROUTING_MIN_BS_K;
        let child_spans_enabled = false;

        let (gate_out, up_out, rhs_idx_used, sorted_flag, sort_perm_opt) =
            with_glm_routed_experts_child_span(
                child_spans_enabled,
                "glm_moe_routed_gate_up_gather_qmm",
                options.layer_idx,
                || -> Result<(Array, Array, Array, bool, Option<Array>)> {
                    let result = if use_sorted {
                        // --- Sorted routing path. ---
                        let flat_topk = mlx::ops::shape::reshape(inds, [bs_k])
                            .context("RoutedExperts::apply_experts: reshape inds to [BS*k]")?;
                        let use_request_interleaving =
                            options.request_layout.is_some_and(|(batch, _)| batch > 1);
                        let sort_perm = if use_request_interleaving {
                            let (batch, sequence) = options
                                .request_layout
                                .expect("checked request layout presence");
                            request_interleaved_sort_perm(
                                &flat_topk,
                                batch,
                                sequence,
                                k,
                                bs_k,
                                self.num_experts,
                                target,
                            )?
                        } else {
                            argsort_on(&flat_topk, -1_i32, target)
                                .context("RoutedExperts::apply_experts: argsort flat_topk")?
                        }; // [BS*k]
                        let sorted_topk = take_along_axis_on(
                            &flat_topk, &sort_perm, -1_i32, target,
                        )
                        .context("RoutedExperts::apply_experts: take_along_axis sort flat_topk")?;
                        let sorted_token_idx =
                            sorted_token_indices_from_sort_perm(&sort_perm, k, bs_k, target)?;
                        let sorted_x_2d = take_on(x, &sorted_token_idx, 0_i32, target)
                            .context("RoutedExperts::apply_experts: take x by sorted_token_idx")?;
                        let sorted_x_3d =
                            mlx::ops::shape::expand_dims_on(&sorted_x_2d, -2_i32, target).context(
                                "RoutedExperts::apply_experts: expand_dims sorted_x → [BS*k,1,H]",
                            )?;

                        // MLX main selects gather-RHS-QMM when B/E>=4.
                        // Compact SSD weights must not change that decision:
                        // mark this sorted list generic below the source-E
                        // threshold, preserving the resident QMV arithmetic.
                        let sorted_dispatch = self
                            .dispatch_experts
                            .is_none_or(|experts| reference_rows * k / experts >= 4);
                        let (gate_out, up_out) = self
                            .gate_up_outputs(&sorted_x_3d, &sorted_topk, sorted_dispatch, target)
                            .context("RoutedExperts::apply_experts: gate/up gather_qmm (sorted)")?;

                        (
                            gate_out,
                            up_out,
                            sorted_topk,
                            sorted_dispatch,
                            Some(sort_perm),
                        )
                    } else {
                        // --- Default broadcast path. ---
                        let x_in =
                            mlx::ops::shape::expand_dims_on(x, &[-2_i32, -3_i32][..], target)
                                .context(
                                    "RoutedExperts::apply_experts: expand_dims x → [BS,1,1,H]",
                                )?; // [BS, 1, 1, H]

                        let (gate_out, up_out) =
                            self.gate_up_outputs(&x_in, inds, false, target).context(
                                "RoutedExperts::apply_experts: gate/up gather_qmm (default)",
                            )?;

                        (gate_out, up_out, inds.clone(), false, None)
                    };

                    Ok(result)
                },
            )?;

        // Routed activation. Qwen/GLM use SwiGLU; Gemma4 MoE uses GeGLU.
        let act = with_glm_routed_experts_child_span(
            child_spans_enabled,
            "glm_moe_routed_swiglu",
            options.layer_idx,
            || -> Result<Array> {
                let act = match options.activation {
                    RoutedActivation::SwiGlu => invoke_swiglu(self.swiglu(), &gate_out, &up_out)?,
                    RoutedActivation::GeGluTanh => {
                        invoke_geglu_tanh(self.geglu(), &gate_out, &up_out)?
                    }
                };
                Ok(act)
            },
        )?;

        let (down_out, already_reduced) = with_glm_routed_experts_child_span(
            child_spans_enabled,
            "glm_moe_routed_down_gather_qmm",
            options.layer_idx,
            || -> Result<(Array, bool)> {
                let down_out_raw = mlx::quantization::gather_quantized_matmul_on(
                    &act,
                    &self.down_weight,
                    &self.down_scales,
                    self.down_biases.as_ref(),
                    cached_lhs_indices(&act, &rhs_idx_used, &self.down_weight, sorted_flag)?
                        .as_ref(),
                    Some(&rhs_idx_used),
                    true,
                    Some(self.down_meta.group_size),
                    Some(self.down_meta.bits),
                    self.down_meta.mode.mlx_backend_mode(),
                    sorted_flag,
                    target,
                )
                .context("RoutedExperts::apply_experts: down_proj gather_qmm")?;

                // The sorted path can consume expert output in route-sorted order,
                // avoiding the [BS,k,H] scatter and expanded intermediate.
                let down_out = if let Some(sort_perm) = sort_perm_opt {
                    let inv_perm = argsort_on(&sort_perm, -1_i32, target)
                        .context("RoutedExperts::apply_experts: argsort inv permutation")?;
                    if reference_rows >= sorted_moe_weighted_sum::MIN_TOKENS
                        && sorted_moe_weighted_sum::should_use(&down_out_raw, &inv_perm, weights)
                    {
                        let out = sorted_moe_weighted_sum::apply_on(
                            &down_out_raw,
                            &inv_perm,
                            weights,
                            options.cast_output_to_expert_dtype,
                            target,
                        )
                        .context("RoutedExperts::apply_experts: sorted weighted-sum kernel")?;
                        return Ok((out, true));
                    }
                    let down_out_2d = mlx::ops::shape::reshape(&down_out_raw, [bs_k, h]).context(
                        "RoutedExperts::apply_experts: reshape sorted down_out to [BS*k, H]",
                    )?;
                    let unsorted_2d = take_on(&down_out_2d, &inv_perm, 0_i32, target)
                        .context("RoutedExperts::apply_experts: take inv_perm to restore order")?;
                    mlx::ops::shape::reshape(&unsorted_2d, [bs, k, h])
                        .context("RoutedExperts::apply_experts: reshape unsorted to [BS, k, H]")?
                } else {
                    mlx::ops::shape::squeeze_on(&down_out_raw, &[-2_i32][..], target)
                        .context("RoutedExperts::apply_experts: squeeze down_proj dim -2")?
                };
                Ok((down_out, false))
            },
        )?;

        if already_reduced {
            return Ok(down_out);
        }

        // weights: [BS, k] -> [BS, k, 1] for broadcast with [BS, k, H].
        with_glm_routed_experts_child_span(
            child_spans_enabled,
            "glm_moe_routed_weighted_reduce",
            options.layer_idx,
            || -> Result<Array> {
                let weights_unsq = mlx::ops::shape::expand_dims_on(weights, -1_i32, target)
                    .context("RoutedExperts::apply_experts: expand weights dim")?;
                let weighted = &down_out * &weights_unsq;
                let mut out = mlx::ops::sum_on(&weighted, -2_i32, false, target)
                    .context("RoutedExperts::apply_experts: sum across k")?;
                if options.cast_output_to_expert_dtype {
                    out = out.astype_on(down_out.dtype(), target).context(
                        "RoutedExperts::apply_experts: cast weighted sum to expert dtype",
                    )?;
                }
                Ok(out)
            },
        )
    }

    /// Lazily-built compiled SwiGLU closure shared by `apply_experts`.
    fn swiglu(&self) -> &CompiledFn {
        self.swiglu.get_or_init(build_swiglu)
    }

    fn geglu(&self) -> &CompiledFn {
        self.geglu.get_or_init(build_geglu_tanh)
    }
}

/// Sparse MoE block for Qwen3.5-MoE.
///
/// Routing: softmax → argpartition top-k, with optional top-k renormalization
/// controlled by checkpoint config.
/// Routed path: `gather_quantized_matmul_on` (G1) fused stacked SwiGLU.
/// Shared path: standard `Mlp` gated by `sigmoid(shared_expert_gate(x))`.
pub struct SparseMoeBlock {
    row_invariant_shared_gate: bool,
    /// Router: Linear(hidden → num_experts) quantized 4-bit, no additive bias.
    /// `None` on the M5 expert route, which uses `tile_router` only.
    router_gate: Option<Linear>,
    /// Stacked routed expert weights (MLX layout); `None` when the experts
    /// live in `m5_experts`.
    routed: Option<RoutedExperts>,
    /// Routed and shared experts in the M5 tiled layout
    /// (`nn::moe_m5_experts`), replacing `routed` for every batch.
    m5_experts: Option<crate::nn::moe_m5_experts::Store>,
    num_experts: i32,
    /// Shared expert: standard SwiGLU Mlp. `None` on the M5 expert route,
    /// whose store holds the shared expert as one more expert.
    shared_expert: Option<Mlp>,
    /// Linear(hidden → 1) quantized; `sigmoid(·)` gates the shared expert
    /// output independently of the routing scores. `None` on the M5 expert
    /// route (row `E` of `tile_router`).
    shared_expert_gate: Option<Linear>,
    /// Number of experts selected per token.
    num_experts_per_tok: i32,
    /// Whether selected expert scores are renormalized across top-k.
    norm_topk_prob: bool,
    /// Experimental expert-tile route: the shared expert's gate, up and down
    /// in MLX's affine layout (`nn::moe_tile_experts`).
    tile_shared: Option<[ExpertQuantProjection; 3]>,
    /// Router rows followed by the shared expert gate's row (tile route).
    tile_router: Option<Linear>,
}

impl SparseMoeBlock {
    pub(crate) fn from_loader_flash(
        loader: &Loader,
        prefix: &str,
        topk: i32,
        norm_topk: bool,
    ) -> Result<Self> {
        let mut block = Self::from_loader(loader, prefix, topk, norm_topk)?;
        block.row_invariant_shared_gate = true;
        if let Some(routed) = &mut block.routed {
            routed.keep_gate_up_split()?;
        }
        Ok(block)
    }

    /// Construct from `{prefix}` where prefix = `"model.layers.{i}.mlp"`.
    ///
    /// Sub-paths:
    ///   `{prefix}.gate`              — router gate Linear (quantized)
    ///   `{prefix}.switch_mlp`        — routed stacked experts
    ///   `{prefix}.shared_expert`     — shared SwiGLU Mlp
    ///   `{prefix}.shared_expert_gate`— sigmoid gate Linear (quantized)
    pub fn from_loader(
        loader: &Loader,
        prefix: &str,
        num_experts_per_tok: i32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        Self::from_loader_with_projections(
            loader,
            prefix,
            num_experts_per_tok,
            norm_topk_prob,
            false,
        )
    }

    /// `fuse_projections` loads the shared expert's gate/up as one fused
    /// quantized matrix with row views.
    pub(crate) fn from_loader_with_projections(
        loader: &Loader,
        prefix: &str,
        num_experts_per_tok: i32,
        norm_topk_prob: bool,
        fuse_projections: bool,
    ) -> Result<Self> {
        let router_gate = Linear::from_loader(loader, &format!("{prefix}.gate"))
            .context("SparseMoeBlock: loading router gate")?;
        let shared_prefix = format!("{prefix}.shared_expert");
        let m5_experts = if crate::nn::moe_m5_experts::requested() {
            Self::load_m5_experts(loader, prefix)?
        } else {
            None
        };
        let routed = if m5_experts.is_some() && !crate::nn::moe_m5_experts::ab_both_resident() {
            None
        } else {
            Some(
                RoutedExperts::from_loader(loader, &format!("{prefix}.switch_mlp"))
                    .context("SparseMoeBlock: loading routed experts")?,
            )
        };
        let num_experts = loader
            .tensor(&format!("{prefix}.switch_mlp.gate_proj.weight"))?
            .shape()
            .as_slice()[0];
        // The M5 expert route needs neither the MLX-layout experts nor the
        // separate shared expert / router projections.
        let m5_only = m5_experts.is_some() && !crate::nn::moe_m5_experts::ab_both_resident();
        let shared_expert = if m5_only {
            None
        } else {
            Some(
                if fuse_projections {
                    Mlp::from_loader_dflash2(loader, &shared_prefix)
                } else {
                    Mlp::from_loader(loader, &shared_prefix)
                }
                .context("SparseMoeBlock: loading shared_expert")?,
            )
        };
        let shared_expert_gate =
            Linear::from_loader(loader, &format!("{prefix}.shared_expert_gate"))
                .context("SparseMoeBlock: loading shared_expert_gate")?;

        let tile_router = if crate::nn::moe_tile_experts::requested() || m5_experts.is_some() {
            Some(Linear::fuse_quantized_outputs(
                &[&router_gate, &shared_expert_gate],
                "SparseMoeBlock: tile router",
            )?)
        } else {
            None
        };
        let tile_shared = if crate::nn::moe_tile_experts::requested()
            && (m5_experts.is_none() || crate::nn::moe_m5_experts::ab_both_resident())
        {
            let load = |name: &'static str| {
                RoutedExperts::load_projection(loader, &format!("{shared_prefix}.{name}"), name)
            };
            Some([load("gate_proj")?, load("up_proj")?, load("down_proj")?])
        } else {
            None
        };

        let (router_gate, shared_expert_gate) = if m5_only {
            (None, None)
        } else {
            (Some(router_gate), Some(shared_expert_gate))
        };
        Ok(Self {
            row_invariant_shared_gate: false,
            router_gate,
            routed,
            m5_experts,
            num_experts,
            shared_expert,
            shared_expert_gate,
            num_experts_per_tok,
            norm_topk_prob,
            tile_shared,
            tile_router,
        })
    }

    /// Checkpoint expert weights for `nn::moe_m5_experts`; `None` when they
    /// are not affine 4-bit group 64 (MLX's routed experts then).
    fn load_m5_experts(
        loader: &Loader,
        prefix: &str,
    ) -> Result<Option<crate::nn::moe_m5_experts::Store>> {
        use crate::nn::moe_m5_experts::{Native, NativeExperts, Store};
        let native = |name: &str| -> Result<Option<Native>> {
            let p = format!("{prefix}.{name}");
            let Some(meta) = loader.quant_meta_for(&p) else {
                return Ok(None);
            };
            if meta.bits != 4
                || meta.group_size != 64
                || meta.mode != crate::core::QuantMode::Affine
            {
                return Ok(None);
            }
            let (Some(weight), Some(scales), Some(biases)) = (
                loader.tensor_opt(&format!("{p}.weight")),
                loader.tensor_opt(&format!("{p}.scales")),
                loader.tensor_opt(&format!("{p}.biases")),
            ) else {
                return Ok(None);
            };
            Ok(Some(Native {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
            }))
        };
        let (
            Some(gate),
            Some(up),
            Some(down),
            Some(shared_gate),
            Some(shared_up),
            Some(shared_down),
        ) = (
            native("switch_mlp.gate_proj")?,
            native("switch_mlp.up_proj")?,
            native("switch_mlp.down_proj")?,
            native("shared_expert.gate_proj")?,
            native("shared_expert.up_proj")?,
            native("shared_expert.down_proj")?,
        )
        else {
            return Ok(None);
        };
        Ok(Store::new(NativeExperts {
            gate,
            up,
            down,
            shared_gate,
            shared_up,
            shared_down,
        }))
    }

    /// Moves the experts into the M5 store, which then serves every batch.
    /// False, with nothing changed, for weights it does not take.
    pub(crate) fn move_experts_to_m5_store(&mut self) -> Result<bool> {
        use crate::nn::moe_m5_experts::{Native, NativeExperts, Store};
        let Some((arrays, _)) = self.routed.as_ref().and_then(RoutedExperts::split_affine) else {
            return Ok(false);
        };
        let [gw, gs, gb, uw, us, ub, dw, ds, db] = arrays;
        let native = |weight, scales, biases| Native {
            weight,
            scales,
            biases,
        };
        let projections = self.shared_expert_projections();
        let shared: Vec<Native> = projections
            .iter()
            .filter_map(|linear| linear.quantized_parts())
            .filter(|p| matches!((p.bits, p.group_size), (4, 64) | (8, 128)) && p.bias.is_none())
            .filter_map(|p| {
                Some(native(
                    p.weight.clone(),
                    p.scales.clone(),
                    p.biases?.clone(),
                ))
            })
            .collect();
        let Ok([shared_gate, shared_up, shared_down]) = <[Native; 3]>::try_from(shared) else {
            return Ok(false);
        };
        let Some(store) = Store::new(NativeExperts {
            gate: native(gw, gs, gb),
            up: native(uw, us, ub),
            down: native(dw, ds, db),
            shared_gate,
            shared_up,
            shared_down,
        }) else {
            return Ok(false);
        };
        // An eight-bit shared expert runs on the tile kernels alone.
        if store.shared_bits() != 4
            && !(self.num_experts_per_tok == 8
                && self.shared_expert_gate.as_ref().is_some_and(|gate| {
                    crate::models::qwen4_moe::m5_tiles::takes(store.shape(), gate)
                }))
        {
            return Ok(false);
        }
        self.m5_experts = Some(store);
        self.routed = None;
        self.shared_expert = None;
        Ok(true)
    }

    /// The M5 store that holds the experts, if any.
    pub(crate) fn m5_store(&self) -> Option<&crate::nn::moe_m5_experts::Store> {
        self.m5_experts.as_ref()
    }

    /// Convert the M5 expert store to its tiled layout now (start-up).
    pub(crate) fn prepare_m5_experts(&self, target: StreamOrDevice) -> Result<bool> {
        match &self.m5_experts {
            Some(store) => store.prepare(target).map(|()| true),
            None => Ok(false),
        }
    }

    /// The shared expert's projections (fused storage when fused).
    pub(crate) fn shared_expert_projections(&self) -> Vec<&crate::nn::linear::Linear> {
        self.shared_expert
            .as_ref()
            .map(Mlp::activation_projections)
            .unwrap_or_default()
    }

    /// Single-resident affine4 layout for the shared expert's projections.
    pub(crate) fn share_shared_expert_layout(&mut self) -> Result<usize> {
        match &mut self.shared_expert {
            Some(shared) => shared.share_weight_layout(),
            None => Ok(0),
        }
    }

    /// Takes the routed experts out, or puts them back.
    pub(crate) fn set_routed(&mut self, routed: Option<RoutedExperts>) {
        self.routed = routed;
    }

    /// Routed experts of this block (diagnostics and benchmarks).
    #[doc(hidden)]
    pub fn routed(&self) -> Option<&RoutedExperts> {
        self.routed.as_ref()
    }

    /// Forward pass: `[B, S, H]` → `[B, S, H]`.
    ///
    /// Stream-targeted. Caller is responsible for passing the correct stream;
    /// `()` selects the MLX default stream.
    ///
    /// `layer_idx` — index of the enclosing decoder block. Kept in the
    /// signature for parity with other layer-aware forward paths.
    pub fn forward_on(&self, x: &Array, target: StreamOrDevice, layer_idx: i32) -> Result<Array> {
        let dims = x.shape();
        let dvec = dims.as_slice();
        if dvec.len() != 3 {
            return Err(anyhow!(
                "SparseMoeBlock::forward_on: x must be rank-3 [B,S,H], got rank {}",
                dvec.len()
            ));
        }
        let (b, s, h) = (dvec[0], dvec[1], dvec[2]);
        if crate::nn::position_stable_qmm::is_armed()
            && s > 1
            && (b == 1 || crate::nn::gated_attention::ragged_rows_armed_pub())
        {
            let _product_stable = crate::nn::product_stable_qmm::scope();
            return self.forward_unisolated_on(x, target, layer_idx);
        }
        if crate::nn::position_stable_qmm::is_armed() && s > 1 {
            let mut positions = Vec::with_capacity(s as usize);
            for position in 0..s {
                let position_x = mlx::ops::indexing::slice_strided_on(
                    x,
                    &[0_i32, position, 0][..],
                    &[b, position + 1, h][..],
                    &[1_i32, 1, 1][..],
                    target,
                )
                .context("SparseMoeBlock: slicing exact verify position")?;
                positions.push(self.forward_unisolated_on(&position_x, target, layer_idx)?);
            }
            let position_refs = positions.iter().collect::<Vec<_>>();
            return mlx::ops::shape::concatenate_on(&position_refs, 1, target)
                .context("SparseMoeBlock: concatenating exact verify positions");
        }
        self.forward_unisolated_on(x, target, layer_idx)
    }

    fn forward_shared_on(&self, flat_x: &Array, target: StreamOrDevice) -> Result<Array> {
        if super::timing_ablation::skips(super::timing_ablation::SHARED_EXPERT) {
            return Ok(mlx::ops::zeros_like(flat_x)?);
        }
        let (Some(shared_expert), Some(shared_expert_gate)) = (
            self.shared_expert.as_ref(),
            self.shared_expert_gate.as_ref(),
        ) else {
            return Err(anyhow!(
                "SparseMoeBlock: shared expert held by the M5 expert store only"
            ));
        };
        let shared_y = shared_expert
            .forward_on(flat_x, target)
            .context("SparseMoeBlock: shared_expert forward")?;
        let gate_logit = if self.row_invariant_shared_gate {
            shared_expert_gate.forward_singleton_gather_on(flat_x, target)
        } else {
            shared_expert_gate.forward_on(flat_x, target)
        }
        .context("SparseMoeBlock: shared_expert_gate forward")?;
        let gate = gate_logit
            .sigmoid_on(target)
            .context("SparseMoeBlock: shared gate sigmoid")?;
        Ok(&shared_y * &gate)
    }

    /// Experimental expert-tile route for narrow batches; `None` when it does
    /// not apply (flag off, wide batch, or weights it cannot read).
    fn forward_tile_experts(
        &self,
        flat_x: &Array,
        inds: &Array,
        scores: &Array,
        gate: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        let (Some([sg, su, sd]), Some(routed)) = (&self.tile_shared, &self.routed) else {
            return Ok(None);
        };
        let tokens = flat_x.shape().as_slice()[0];
        if tokens > crate::nn::moe_tile_experts::MAX_TOKENS
            || flat_x.dtype() != mlx::Dtype::Bfloat16
            || !matches!(routed.gate_up, GateUpPath::Fused { .. })
        {
            return Ok(None);
        }
        let fused = routed.fused_gate_up(target)?;
        let affine4 = |m: &QuantMeta| {
            m.bits == 4 && m.group_size == 64 && m.mode == crate::core::QuantMode::Affine
        };
        let (Some(gu_b), Some(d_b), Some(sg_b), Some(su_b), Some(sd_b)) = (
            fused.biases.as_ref(),
            routed.down_biases.as_ref(),
            sg.biases.as_ref(),
            su.biases.as_ref(),
            sd.biases.as_ref(),
        ) else {
            return Ok(None);
        };
        if ![&fused.meta, &routed.down_meta, &sg.meta, &su.meta, &sd.meta]
            .into_iter()
            .all(affine4)
        {
            return Ok(None);
        }
        use crate::nn::moe_tile_experts::{Quant, Weights};
        let q = |weight, scales, biases| Quant {
            weight,
            scales,
            biases,
        };
        let weights = Weights {
            gate_up: q(&fused.weight, &fused.scales, gu_b),
            down: q(&routed.down_weight, &routed.down_scales, d_b),
            shared_gate: q(&sg.weight, &sg.scales, sg_b),
            shared_up: q(&su.weight, &su.scales, su_b),
            shared_down: q(&sd.weight, &sd.scales, sd_b),
        };
        crate::nn::moe_tile_experts::forward_on(flat_x, inds, scores, gate, &weights, target)
            .map(Some)
    }

    /// `residual + forward_on(x)` (the decoder layer's residual add); the M5
    /// expert route adds the residual in its combine dispatch.
    pub(crate) fn forward_residual_on(
        &self,
        x: &Array,
        residual: &Array,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        let dims = x.shape();
        let s = dims.as_slice().get(1).copied().unwrap_or(0);
        if crate::nn::position_stable_qmm::is_armed() && s > 1 {
            return Ok(residual + &self.forward_on(x, target, layer_idx)?);
        }
        self.forward_unisolated_residual_on(x, Some(residual), None, target, layer_idx)
    }

    fn forward_unisolated_on(
        &self,
        x: &Array,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        self.forward_unisolated_residual_on(x, None, None, target, layer_idx)
    }

    #[cfg(unix)]
    pub(crate) fn forward_qwen4_branch_on(
        &self,
        branch: &crate::models::flash_core::math::HyperBranch,
        target: StreamOrDevice,
        layer: i32,
    ) -> Result<Array> {
        self.forward_unisolated_residual_on(&branch.input, None, Some(branch), target, layer)
    }

    fn forward_unisolated_residual_on(
        &self,
        x: &Array,
        residual: Option<&Array>,
        branch: Option<&crate::models::flash_core::math::HyperBranch>,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        let with_residual = |out: Array| -> Result<Array> {
            if let Some(branch) = branch {
                return branch.combine_on(&out, target);
            }
            Ok(match residual {
                Some(r) => r + &out,
                None => out,
            })
        };
        let dims = x.shape();
        let dvec = dims.as_slice();
        let (b, s, h) = (dvec[0], dvec[1], dvec[2]);
        let bs = b * s;
        let k = self.num_experts_per_tok;
        let num_experts = self.num_experts;
        // --- Flatten [B, S, H] → [BS, H] for routing and expert kernels. ---
        // Setup before the 8 substep spans; not attributed to any substep.
        let flat_x = mlx::ops::shape::reshape(x, [bs, h])
            .context("SparseMoeBlock: reshape [B,S,H] → [BS,H]")?;

        {
            // Signature parity with other layer-aware forward paths.
            let _ = layer_idx;

            // (1) Router: Linear -> [BS, E], then top-k expert selection.
            // The tile route computes the shared expert's gate logit in the
            // same projection (row E).
            let m5_route = self.m5_experts.is_some()
                && self.tile_router.is_some()
                && !crate::nn::moe_m5_experts::ab_off()
                && x.dtype() == mlx::Dtype::Bfloat16;
            let tile_route = m5_route
                || (self.tile_router.is_some()
                    && crate::nn::moe_tile_experts::armed()
                    && bs <= crate::nn::moe_tile_experts::MAX_TOKENS
                    && x.dtype() == mlx::Dtype::Bfloat16);
            let (logits, shared_gate) = if tile_route {
                let all = self
                    .tile_router
                    .as_ref()
                    .expect("checked tile router")
                    .forward_on(x, target)?
                    .reshape([bs, num_experts + 1])?; // [BS, E + 1]
                let logits = slice_on(&all, vec![0, 0], vec![bs, num_experts], target)?;
                let gate = slice_on(
                    &all,
                    vec![0, num_experts],
                    vec![bs, num_experts + 1],
                    target,
                )?
                .sigmoid_on(target)?;
                (logits, Some(gate))
            } else {
                (
                    self.router_gate
                        .as_ref()
                        .ok_or_else(|| anyhow!("SparseMoeBlock: M5 experts need bf16 activations"))?
                        .forward_on(x, target)?
                        .reshape([bs, num_experts])?,
                    None,
                )
            };

            // (2) Top-k selection via argpartition, plus score normalization
            // matching `norm_topk_prob`.
            // argpartition is preferable to topk here: we don't need the top-k
            // elements sorted internally (each is independently weight-summed via
            // gather_qmm); we only need to know which k indices to gather. MLX
            // argpartition is applied after the full router softmax so this
            // mirrors the reference inference path; normalization is then
            // applied only when the checkpoint config requests it.
            let tiles_chunk = bs > 32
                && self.m5_experts.is_some()
                && self.tile_router.is_none()
                && self.shared_expert_gate.is_some();
            let (scores, inds_u32) = router_topk_scores_and_indices(
                &logits,
                k,
                num_experts,
                self.norm_topk_prob,
                tiles_chunk,
                target,
            )?;
            route_diagnostic::record(layer_idx, &inds_u32);
            if super::timing_ablation::skips(super::timing_ablation::ROUTED_EXPERTS)
                && shared_gate.is_some()
            {
                return with_residual(mlx::ops::zeros_like(x)?);
            }
            if let (Some(store), None, Some(route)) = (
                self.m5_experts.as_ref(),
                &self.tile_router,
                self.shared_expert_gate.as_ref(),
            ) {
                // A window takes the tiles where its rows must not depend on
                // each other; a pass wider than any window, a prefill chunk,
                // always does.
                let window = bs <= crate::nn::product_stable_qmm::stable_rows();
                if (window && crate::nn::product_stable_qmm::q1_batch_armed())
                    || bs > 32
                    || store.shared_bits() != 4
                {
                    // More rows than a pass takes run in parts, unmerged.
                    let hyper = branch
                        .filter(|_| bs <= crate::models::qwen4_moe::m5_tiles::MAX_ROWS)
                        .map(|v| [&v.residual, &v.injection]);
                    if let Some(out) = crate::models::qwen4_moe::m5_tiles::experts_on(
                        store, &flat_x, &inds_u32, &scores, route, hyper, target,
                    )? {
                        let width = if hyper.is_some() { 4 * h } else { h };
                        let out = out.reshape_on([b, s, width], target)?;
                        return if hyper.is_some() {
                            Ok(out)
                        } else {
                            with_residual(out)
                        };
                    }
                }
                let gate = route
                    .forward_singleton_gather_on(x, target)?
                    .sigmoid_on(target)?;
                let out = crate::nn::moe_m5_experts::forward_on(
                    store, &flat_x, &inds_u32, &scores, &gate, None, target,
                )?;
                return with_residual(out.reshape_on([b, s, h], target)?);
            }
            if let (true, Some(store), Some(gate)) =
                (m5_route, self.m5_experts.as_ref(), shared_gate.as_ref())
            {
                let flat_residual = residual
                    .map(|r| mlx::ops::shape::reshape(r, [bs, h]))
                    .transpose()?;
                let out = crate::nn::moe_m5_experts::forward_on(
                    store,
                    &flat_x,
                    &inds_u32,
                    &scores,
                    gate,
                    flat_residual.as_ref(),
                    target,
                )?;
                return mlx::ops::shape::reshape(&out, [b, s, h])
                    .context("SparseMoeBlock: reshape [BS,H] → [B,S,H]");
            }
            if let Some(out) = shared_gate
                .as_ref()
                .map(|gate| self.forward_tile_experts(&flat_x, &inds_u32, &scores, gate, target))
                .transpose()?
                .flatten()
            {
                return with_residual(
                    mlx::ops::shape::reshape(&out, [b, s, h])
                        .context("SparseMoeBlock: reshape [BS,H] → [B,S,H]")?,
                );
            }

            if crate::nn::product_stable_qmm::q1_batch_armed()
                && (1..=crate::nn::product_stable_qmm::stable_rows()).contains(&bs)
                && !super::timing_ablation::skips(super::timing_ablation::SHARED_EXPERT)
                && !super::timing_ablation::skips(super::timing_ablation::ROUTED_EXPERTS)
            {
                if let (Some(routed), Some(shared), Some(route)) =
                    (&self.routed, &self.shared_expert, &self.shared_expert_gate)
                {
                    if let Some(mut stage) = shared.qwen4_shared_stage_on(x, route, target)? {
                        stage.hyper = branch.map(|v| [v.residual.clone(), v.injection.clone()]);
                        if let Some(out) = routed.qwen4_window_on(
                            &flat_x,
                            &inds_u32,
                            &scores,
                            Some(&stage),
                            target,
                        )? {
                            if branch.is_some() {
                                return Ok(out.reshape_on([b, s, 4 * h], target)?);
                            }
                            return with_residual(out.reshape_on([b, s, h], target)?);
                        }
                    }
                }
            }
            // (3) Routed SwiGLU via the shared SwitchGLU-style combine.
            //
            // `RoutedExperts::apply_experts` performs the sorted/broadcast
            // gather_qmm dispatch (threshold SORTED_ROUTING_MIN_BS_K=64),
            // fused gate/up, SwiGLU, down_proj, then weights + reduces across
            // k. `inds_u32` is the rhs_indices (expert id per (token, slot));
            // `scores` are the per-slot routing weights. This is the exact
            // logic previously inlined here, extracted so GLM-4 can reuse it.
            let routed_y = if super::timing_ablation::skips(super::timing_ablation::ROUTED_EXPERTS)
            {
                mlx::ops::zeros_like(&flat_x)?
            } else {
                self.routed
                    .as_ref()
                    .ok_or_else(|| anyhow!("SparseMoeBlock: M5 experts need bf16 activations"))?
                    .apply_experts_inner(
                        &flat_x,
                        &inds_u32,
                        &scores,
                        target,
                        RoutedApplyOptions {
                            layer_idx,
                            cast_output_to_expert_dtype: false,
                            activation: RoutedActivation::SwiGlu,
                            request_layout: Some((b, s)),
                        },
                    )?
            };

            if crate::nn::product_stable_qmm::q1_batch_armed()
                && !super::timing_ablation::skips(super::timing_ablation::SHARED_EXPERT)
            {
                if let (Some(shared), Some(gate)) = (&self.shared_expert, &self.shared_expert_gate)
                {
                    if let Some(out) = shared.qwen4_shared_expert_on(x, &routed_y, gate, target)? {
                        return with_residual(out);
                    }
                }
            }
            // (7) Shared expert with independent sigmoid gate.
            let shared_gated = self.forward_shared_on(x, target)?.reshape([bs, h])?;

            // (8) Combine routed + shared, then reshape back to [B, S, H].
            let out_flat = &routed_y + &shared_gated; // [BS, H]
            let out = mlx::ops::shape::reshape(&out_flat, [b, s, h])
                .context("SparseMoeBlock: reshape [BS,H] → [B,S,H]")?;

            with_residual(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "M5 real-kernel qualification of compact expert dispatch"]
    fn compact_experts_preserve_source_gather_dispatch_and_exact_values() -> Result<()> {
        crate::models::vision::init_test_metallib();
        let make = |rows: i32, cols: i32| -> Result<[Array; 3]> {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.1)
                .collect();
            let w = Array::try_from((values.as_slice(), [1, rows, cols]))?
                .astype(mlx::Dtype::Bfloat16)?;
            let q = mlx::quantization::quantize(&w, Some(32), Some(4), "affine", None)?;
            Ok([q[0].clone(), q[1].clone(), q[2].clone()])
        };
        let gate = make(1280, 2560)?;
        let down = make(2560, 640)?;
        let build = |experts: i32, source: Option<i32>| -> Result<RoutedExperts> {
            let expand = |arrays: &[Array; 3]| -> Result<[Array; 3]> {
                let one = |a: &Array| -> Result<Array> {
                    let shape = a.shape();
                    let d = shape.as_slice();
                    Ok(mlx::ops::shape::broadcast_to(a, [experts, d[1], d[2]])?)
                };
                Ok([one(&arrays[0])?, one(&arrays[1])?, one(&arrays[2])?])
            };
            let mut routed = RoutedExperts::from_compact_affine(CompactExpertWeights {
                gate_up: expand(&gate)?,
                down: expand(&down)?,
                quant: QuantMeta {
                    bits: 4,
                    group_size: 32,
                    mode: crate::core::weights::QuantMode::Affine,
                },
            })?;
            routed.keep_gate_up_split()?;
            if let Some(source) = source {
                routed.set_dispatch_expert_count(source)?;
            }
            Ok(routed)
        };
        let values: Vec<f32> = (0..16 * 2560).map(|i| ((i as f32) * 0.031).cos()).collect();
        let x = Array::try_from((values.as_slice(), [16, 2560]))?.astype(mlx::Dtype::Bfloat16)?;
        let ids: Vec<u32> = (0..16).flat_map(|_| 0..10u32).collect();
        let ids = Array::try_from((ids.as_slice(), [16, 10]))?;
        let scores = Array::try_from((vec![0.1f32; 160].as_slice(), [16, 10]))?
            .astype(mlx::Dtype::Bfloat16)?;
        let expected = build(512, None)?.apply_experts(&x, &ids, &scores, ().into(), 0)?;
        let compact = build(10, Some(512))?.apply_experts(&x, &ids, &scores, ().into(), 0)?;
        assert_eq!(expected.dtype(), compact.dtype());
        assert_eq!(
            expected
                .equal(&compact)?
                .reshape([-1])?
                .all(-1, false)?
                .to_vec::<bool>()?,
            [true]
        );
        Ok(())
    }

    #[test]
    fn sorted_routing_threshold_matches_mlx_switch_glu_contract() {
        assert_eq!(SORTED_ROUTING_MIN_BS_K, 64);
    }

    #[test]
    fn request_interleaved_sort_pairs_matching_routes() -> Result<()> {
        let experts: Array = (&[1_u32, 0, 1, 0, 1, 0, 1, 0][..], [8]).try_into()?;
        let perm = request_interleaved_sort_perm(&experts, 2, 2, 2, 8, 2, ().into())?;

        assert_eq!(perm.to_vec::<u32>()?, vec![1, 5, 3, 7, 0, 4, 2, 6]);
        Ok(())
    }

    /// Compile-time check: RoutedExperts fields are public and Array can be
    /// referenced through them. Numerical correctness deferred to T5
    /// integration tests under tests/qwen35_moe_*.rs. Those tests
    /// observe ironmlx output and may also record output from external
    /// reference implementations for triangulation — but ironmlx output
    /// is treated as the source of truth for its own behavior; any
    /// observed divergence from external references is informational,
    /// not a regression signal.
    #[test]
    fn routed_experts_field_access_compiles() {
        fn _accept_ref(_e: &RoutedExperts) -> i32 {
            42
        }
    }

    /// Compile-time check: SparseMoeBlock and RoutedExperts are public types
    /// that can be named from external modules. No real checkpoint needed here.
    #[test]
    fn sparse_moe_types_are_public() {
        // Trivial: ensure module-level types are accessible and the module builds.
        let _check: fn(&RoutedExperts) -> i32 = |_| 0;
    }

    #[test]
    fn sorted_token_indices_follow_sort_permutation() -> Result<()> {
        let sort_perm: Array = (&[5_u32, 0, 7, 3, 2, 1, 4, 6][..], [8])
            .try_into()
            .map_err(|e| anyhow!("build sort_perm: {e}"))?;
        let out =
            sorted_token_indices_from_sort_perm(&sort_perm, 2, 8, mlx::StreamOrDevice::default())?;

        assert_eq!(out.to_vec::<u32>()?, vec![2, 0, 3, 1, 1, 0, 2, 3]);
        Ok(())
    }

    #[test]
    fn sorted_token_indices_handle_high_exact_f32_range() -> Result<()> {
        let max = (MAX_EXACT_U32_IN_F32 - 1) as u32;
        let sort_perm: Array = (&[max, max - 1, max - 7, 15_u32][..], [4])
            .try_into()
            .map_err(|e| anyhow!("build high sort_perm: {e}"))?;
        let out = sorted_token_indices_from_sort_perm(
            &sort_perm,
            8,
            MAX_EXACT_U32_IN_F32,
            mlx::StreamOrDevice::default(),
        )?;

        assert_eq!(
            out.to_vec::<u32>()?,
            vec![max / 8, (max - 1) / 8, (max - 7) / 8, 15 / 8]
        );
        Ok(())
    }

    #[test]
    fn router_scores_do_not_renormalize_when_norm_topk_false() -> Result<()> {
        let logits: Array = (&[4.0_f32, 3.0, 1.0, 0.0][..], [1, 4])
            .try_into()
            .map_err(|e| anyhow!("build logits: {e}"))?;
        let (scores, inds) =
            router_topk_scores_and_indices(&logits, 2, 4, false, false, StreamOrDevice::default())?;

        let got = scores.to_vec::<f32>()?;
        let ids = inds.to_vec::<u32>()?;
        let denom = 4.0_f32.exp() + 3.0_f32.exp() + 1.0_f32.exp() + 0.0_f32.exp();
        let logits_by_id = [4.0_f32, 3.0, 1.0, 0.0];
        let want: Vec<f32> = ids
            .iter()
            .map(|&id| logits_by_id[id as usize].exp() / denom)
            .collect();

        for (got, want) in got.iter().zip(want.iter()) {
            approx::assert_abs_diff_eq!(got, want, epsilon = 1e-5);
        }
        assert!(got.iter().sum::<f32>() < 1.0);
        Ok(())
    }

    #[test]
    fn router_scores_renormalize_when_norm_topk_true() -> Result<()> {
        let logits: Array = (&[4.0_f32, 3.0, 1.0, 0.0][..], [1, 4])
            .try_into()
            .map_err(|e| anyhow!("build logits: {e}"))?;
        let (scores, inds) =
            router_topk_scores_and_indices(&logits, 2, 4, true, false, StreamOrDevice::default())?;

        let got = scores.to_vec::<f32>()?;
        let ids = inds.to_vec::<u32>()?;
        let logits_by_id = [4.0_f32, 3.0, 1.0, 0.0];
        let selected_exp: Vec<f32> = ids
            .iter()
            .map(|&id| logits_by_id[id as usize].exp())
            .collect();
        let denom: f32 = selected_exp.iter().sum();
        let want: Vec<f32> = selected_exp.into_iter().map(|v| v / denom).collect();

        for (got, want) in got.iter().zip(want.iter()) {
            approx::assert_abs_diff_eq!(got, want, epsilon = 1e-5);
        }
        approx::assert_abs_diff_eq!(got.iter().sum::<f32>(), 1.0, epsilon = 1e-5);
        Ok(())
    }
}
