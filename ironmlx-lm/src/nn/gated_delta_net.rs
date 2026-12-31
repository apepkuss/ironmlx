//! Qwen3.5 / Qwen3-Next GatedDeltaNet — recurrent SSM with delta rule.
//!
//! T5: the `gated_delta_step` metal_kernel (2 variants — no-mask + masked).
//! T6: the `GatedDeltaNet` main struct wiring all components.
//!
//! Templates: `Dk, Dv, Hk, Hv` (i32), `InT, StT` (Dtype).
//! Grid: `(32, Dv, B * Hv)`; threadgroup: `(32, 4, 1)`.

use std::sync::OnceLock;

use anyhow::anyhow;
use mlx::ops::shape::concatenate;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};

use crate::core::cache::gated_delta::GatedDeltaReplayCapture;
use crate::core::cache::GatedDeltaCache;
use crate::core::weights::WeightSource;
use crate::core::Loader;
use crate::nn::{Conv1d, Conv1dConfig, Linear, RmsNormGated};
use crate::Result;

/// Configuration for [`GatedDeltaNet`].
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetConfig {
    pub hidden_size: i32,
    pub num_v_heads: i32,
    pub num_k_heads: i32,
    pub head_k_dim: i32,
    pub head_v_dim: i32,
    pub conv_kernel_size: i32,
    pub rms_norm_eps: f32,
}

impl GatedDeltaNetConfig {
    /// Total K-side dim: `num_k_heads × head_k_dim`. Used to size q/k slices
    /// of the qkv projection output and as the K-side stride in the kernel.
    pub fn key_dim(&self) -> i32 {
        self.num_k_heads * self.head_k_dim
    }

    /// Total V-side dim: `num_v_heads × head_v_dim`. Equals the inner dim of
    /// the V projection and the input dim of `out_proj`.
    pub fn value_dim(&self) -> i32 {
        self.num_v_heads * self.head_v_dim
    }

    /// Total projection-output dim for `in_proj_qkv`:
    /// `key_dim × 2 + value_dim` — i.e. concatenated Q + K + V output.
    /// Also the channel count for the depthwise `conv1d`.
    pub fn conv_dim(&self) -> i32 {
        self.key_dim() * 2 + self.value_dim()
    }
}

/// Qwen3.5 / Qwen3-Next "linear attention" branch — recurrent SSM with
/// delta rule and scalar gating.
///
/// Components:
///
/// - `in_proj_qkv` — Q/K/V input projection feeding the depthwise conv.
/// - `in_proj_z` — value gate projection consumed by `RmsNormGated`.
/// - `in_proj_b` / `in_proj_a` — forget and decay signal projections for
///   the delta-rule recurrence.
/// - `conv1d` — depthwise temporal mixing across the Q/K/V channels (then
///   silu via module-level fused compile cell)
/// - `norm` — `RmsNormGated`: `silu(z) * rms_norm(y)` final mixing
/// - `out_proj` — back to `hidden_size`
/// - `a_log` / `dt_bias` — per-head learned parameters for compute_g
pub struct GatedDeltaNet {
    input_projections: GatedDeltaInputProjections,
    conv1d: Conv1d,
    norm: RmsNormGated,
    out_proj: Linear,
    a_log: Array,   // [num_v_heads]
    dt_bias: Array, // [num_v_heads]
    cfg: GatedDeltaNetConfig,
    flash_math: bool,
    /// Prefill chunks take the decode route's single-dispatch preparation
    /// and gated norm (the op chain's values, bit for bit).
    prefill_fused: bool,
    /// Flash q/k normalization scalars; set exactly when `flash_math` is.
    flash_qk: Option<crate::models::flash_core::math::DeltaQk>,
    kernel_no_mask: OnceLock<MetalKernel>,
    kernel_masked: OnceLock<MetalKernel>,
    kernel_no_state_no_mask: OnceLock<MetalKernel>,
    kernel_no_state_masked: OnceLock<MetalKernel>,
    kernel_zero_state_no_mask: OnceLock<MetalKernel>,
    kernel_zero_state_masked: OnceLock<MetalKernel>,
}

enum GatedDeltaInputProjections {
    Separate {
        qkv: Linear,
        z: Linear,
        b: Linear,
        a: Linear,
    },
    Fused {
        projection: Linear,
        qkv: Linear,
        z: Linear,
        b: Linear,
        a: Linear,
        qkv_width: i32,
        z_width: i32,
        b_width: i32,
    },
}

#[cfg(unix)]
mod qwen4_token;

impl GatedDeltaNet {
    /// The input projection that replaced the checkpoint's four, when they
    /// were fused into one buffer.
    /// Tile both projections of a verification window.
    pub(crate) fn prepare_window_tiles(&self, target: StreamOrDevice) -> Result<bool> {
        let Some(input) = self.fused_input_projection() else {
            return Ok(false);
        };
        Ok(input.prepare_window_tiles(target)? && self.out_proj.prepare_window_tiles(target)?)
    }

    /// The weights of [`super::m5_window_gdn::window_on`].
    pub(crate) fn window_constants_on(&self, target: StreamOrDevice) -> Result<Array> {
        super::m5_window_gdn::constants_on(
            [
                self.conv1d.weight(),
                &self.a_log,
                &self.dt_bias,
                self.norm.weight(),
            ],
            target,
        )
    }

    pub(crate) fn window_arrays(&self) -> Vec<Array> {
        [self.fused_input_projection(), Some(&self.out_proj)]
            .into_iter()
            .flatten()
            .filter_map(Linear::window_tiles)
            .flat_map(|tiles| tiles.arrays())
            .collect()
    }

    pub(crate) fn fused_input_projection(&self) -> Option<&Linear> {
        match &self.input_projections {
            GatedDeltaInputProjections::Fused { projection, .. } => Some(projection),
            GatedDeltaInputProjections::Separate { .. } => None,
        }
    }

    /// Flash reuses the recurrence and replay machinery, with distinct q/k
    /// normalization and a sigmoid output gate. Legacy fused preparation
    /// kernels encode Qwen3.5 math and must never be selected for this flavor.
    pub fn from_flash_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &crate::models::flash_core::config::FlashTextConfig,
    ) -> Result<Self> {
        Self::from_flash_weights_with_layout(source, prefix, cfg, false)
    }

    pub(crate) fn from_flash_weights_with_layout(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &crate::models::flash_core::config::FlashTextConfig,
        fuse: bool,
    ) -> Result<Self> {
        let layout = |suffix| source.quant_meta_for(&format!("{prefix}.{suffix}"));
        let input = layout("in_proj_qkv");
        let fuse =
            fuse && input.is_some_and(|m| {
                matches!(m.bits, 4 | 8) && m.mode == crate::core::weights::QuantMode::Affine
            }) && ["in_proj_z", "in_proj_a", "in_proj_b"]
                .into_iter()
                .all(|suffix| {
                    layout(suffix) == input
                        && source.tensor(&format!("{prefix}.{suffix}.scales")).is_ok()
                })
                && source
                    .tensor(&format!("{prefix}.in_proj_qkv.scales"))
                    .is_ok();
        let mut layer = Self::from_loader_impl(
            source,
            prefix,
            GatedDeltaNetConfig {
                hidden_size: cfg.hidden_size,
                num_v_heads: cfg.linear_num_value_heads,
                num_k_heads: cfg.linear_num_key_heads,
                head_k_dim: cfg.linear_key_head_dim,
                head_v_dim: cfg.linear_value_head_dim,
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                rms_norm_eps: cfg.rms_norm_eps,
            },
            fuse,
        )?;
        layer.flash_math = true;
        layer.flash_qk = Some(crate::models::flash_core::math::DeltaQk::new(
            cfg.linear_key_head_dim,
            layer.norm.weight().dtype(),
        )?);
        Ok(layer)
    }
    /// Run prefill chunks through the single-dispatch preparation and gated
    /// norm kernels where their layout applies.
    pub(crate) fn fuse_prefill_stages(&mut self) {
        self.prefill_fused = true;
    }
    /// Projections applied to activations (fused storage when fused).
    pub(crate) fn activation_projections(&self) -> Vec<&Linear> {
        let mut out = match &self.input_projections {
            GatedDeltaInputProjections::Separate { qkv, z, b, a } => vec![qkv, z, b, a],
            GatedDeltaInputProjections::Fused { projection, .. } => vec![projection],
        };
        out.push(&self.out_proj);
        out
    }

    /// Experimental shared weight layout for the fused input storage, its
    /// row views and `out_proj`. Returns the number of stores created.
    pub(crate) fn share_weight_layout(&mut self) -> Result<usize> {
        let mut stores = 0;
        if let GatedDeltaInputProjections::Fused {
            projection,
            qkv,
            z,
            b,
            a,
            ..
        } = &mut self.input_projections
        {
            if let Some(store) = projection.share_whole()? {
                let qkv_width = qkv.out_features();
                let z_width = z.out_features();
                let b_width = b.out_features();
                qkv.share_rows(&store, 0)?;
                z.share_rows(&store, qkv_width)?;
                b.share_rows(&store, qkv_width + z_width)?;
                a.share_rows(&store, qkv_width + z_width + b_width)?;
                stores += 1;
            }
        }
        if self.out_proj.share_whole()?.is_some() {
            stores += 1;
        }
        Ok(stores)
    }

    /// Production constructor: load all weight tensors + a_log + dt_bias.
    pub fn from_loader(loader: &Loader, prefix: &str, cfg: GatedDeltaNetConfig) -> Result<Self> {
        Self::from_loader_impl(loader, prefix, cfg, false)
    }

    pub(crate) fn from_loader_dflash2(
        loader: &Loader,
        prefix: &str,
        cfg: GatedDeltaNetConfig,
    ) -> Result<Self> {
        Self::from_loader_impl(loader, prefix, cfg, true)
    }

    fn from_loader_impl(
        loader: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: GatedDeltaNetConfig,
        fuse_dflash2: bool,
    ) -> Result<Self> {
        let in_proj_qkv = Linear::from_loader(loader, &format!("{prefix}.in_proj_qkv"))?;
        let in_proj_z = Linear::from_loader(loader, &format!("{prefix}.in_proj_z"))?;
        let in_proj_b = Linear::from_loader(loader, &format!("{prefix}.in_proj_b"))?;
        let in_proj_a = Linear::from_loader(loader, &format!("{prefix}.in_proj_a"))?;
        let input_projections = if fuse_dflash2 {
            let output_widths = [
                in_proj_qkv.out_features(),
                in_proj_z.out_features(),
                in_proj_b.out_features(),
                in_proj_a.out_features(),
            ];
            let projection = Linear::fuse_quantized_outputs(
                &[&in_proj_qkv, &in_proj_z, &in_proj_b, &in_proj_a],
                "DFlash2 fused GDN input projections",
            )?;
            let mut separate = projection
                .split_quantized_outputs(&output_widths, "DFlash2 split GDN input projections")?;
            GatedDeltaInputProjections::Fused {
                projection,
                qkv: separate.remove(0),
                z: separate.remove(0),
                b: separate.remove(0),
                a: separate.remove(0),
                qkv_width: i32::try_from(output_widths[0])?,
                z_width: i32::try_from(output_widths[1])?,
                b_width: i32::try_from(output_widths[2])?,
            }
        } else {
            GatedDeltaInputProjections::Separate {
                qkv: in_proj_qkv,
                z: in_proj_z,
                b: in_proj_b,
                a: in_proj_a,
            }
        };
        let conv1d_cfg = Conv1dConfig {
            in_channels: cfg.conv_dim(),
            out_channels: cfg.conv_dim(),
            kernel_size: cfg.conv_kernel_size,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: cfg.conv_dim(),
        };
        let conv1d = Conv1d::from_loader(loader, &format!("{prefix}.conv1d"), conv1d_cfg)?;
        let norm = RmsNormGated::from_loader(loader, &format!("{prefix}.norm"), cfg.rms_norm_eps)?;
        let out_proj = Linear::from_loader(loader, &format!("{prefix}.out_proj"))?;
        let a_log = loader.tensor(&format!("{prefix}.A_log"))?.clone();
        let dt_bias = loader.tensor(&format!("{prefix}.dt_bias"))?.clone();

        Ok(Self {
            input_projections,
            conv1d,
            norm,
            out_proj,
            a_log,
            dt_bias,
            cfg,
            flash_math: false,
            prefill_fused: false,
            flash_qk: None,
            kernel_no_mask: OnceLock::new(),
            kernel_masked: OnceLock::new(),
            kernel_no_state_no_mask: OnceLock::new(),
            kernel_no_state_masked: OnceLock::new(),
            kernel_zero_state_no_mask: OnceLock::new(),
            kernel_zero_state_masked: OnceLock::new(),
        })
    }

    /// Test/composition seam: build from pre-built nn building blocks.
    ///
    /// `pub` (not `pub(crate)`) so integration tests in `ironmlx-lm/tests/` can use it.
    /// Hidden from rustdoc via `#[doc(hidden)]`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_components(
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_b: Linear,
        in_proj_a: Linear,
        conv1d: Conv1d,
        norm: RmsNormGated,
        out_proj: Linear,
        a_log: Array,
        dt_bias: Array,
        cfg: GatedDeltaNetConfig,
    ) -> Self {
        Self {
            input_projections: GatedDeltaInputProjections::Separate {
                qkv: in_proj_qkv,
                z: in_proj_z,
                b: in_proj_b,
                a: in_proj_a,
            },
            conv1d,
            norm,
            out_proj,
            a_log,
            dt_bias,
            cfg,
            flash_math: false,
            prefill_fused: false,
            flash_qk: None,
            kernel_no_mask: OnceLock::new(),
            kernel_masked: OnceLock::new(),
            kernel_no_state_no_mask: OnceLock::new(),
            kernel_no_state_masked: OnceLock::new(),
            kernel_zero_state_no_mask: OnceLock::new(),
            kernel_zero_state_masked: OnceLock::new(),
        }
    }

    pub fn config(&self) -> &GatedDeltaNetConfig {
        &self.cfg
    }

    /// Forward pass with default stream.
    pub fn forward(
        &self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<&mut GatedDeltaCache>,
    ) -> Result<Array> {
        // Non-decoder callers (CLI / standalone tests) — pass -1 per spec § 2.5a.
        self.forward_on(x, mask, None, cache, (), -1)
    }

    /// Stream-targeted forward — Qwen3-Next gated delta net algorithm.
    ///
    /// 8 steps:
    ///   1. project qkv, z, a, b
    ///   2. conv1d + silu (with conv_state from cache prepended; cache update)
    ///   3. split + reshape per-head
    ///   4. q/k rms_norm (no weight) + scale
    ///   5. compute_g via mlx::compile
    ///   6. beta = sigmoid(b)
    ///   7. dispatch gated_delta_step kernel + update recurrent cache + advance offset
    ///   8. RmsNormGated(y, z) + reshape + out_proj
    #[allow(clippy::too_many_arguments)]
    pub fn forward_on(
        &self,
        x: &Array,
        mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        cache: Option<&mut GatedDeltaCache>,
        target: impl Into<StreamOrDevice>,
        layer_idx: i32,
    ) -> Result<Array> {
        self.forward_with_prefixes_on(
            x,
            mask,
            per_row_lens,
            cache,
            target.into(),
            layer_idx,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_prefixes_on(
        &self,
        x: &Array,
        mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        cache: Option<&mut GatedDeltaCache>,
        target: StreamOrDevice,
        layer_idx: i32,
        prefixes: Option<&mut Vec<Array>>,
        parents: Option<&Array>,
        pending: Option<[&Array; 5]>,
    ) -> Result<Array> {
        self.forward_inner_on(
            x,
            mask,
            per_row_lens,
            cache,
            target,
            layer_idx,
            prefixes,
            parents,
            pending,
        )
    }

    /// The input projections of verification rows, which may belong to
    /// several requests.
    pub(crate) fn project_rows_on(&self, x: &Array, target: StreamOrDevice) -> Result<Array> {
        self.fused_input_projection()
            .ok_or_else(|| anyhow!("shared GDN rows need the fused input projection"))?
            .forward_on(x, target)
    }

    /// The output projection of verification rows.
    pub(crate) fn output_rows_on(&self, x: &Array, target: StreamOrDevice) -> Result<Array> {
        self.out_proj.forward_on(x, target)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner_on(
        &self,
        x: &Array,
        mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        mut cache: Option<&mut GatedDeltaCache>,
        target: StreamOrDevice,
        layer_idx: i32,
        mut prefixes: Option<&mut Vec<Array>>,
        parents: Option<&Array>,
        pending: Option<[&Array; 5]>,
    ) -> Result<Array> {
        // Signature parity with other layer-aware forward paths.
        let _ = layer_idx;

        // Pre-flight validation. Match P3b1 Mrope's "explicit bounds > trust caller"
        // pattern — surface common misuses at the source rather than as a downstream
        // shape/MTL dispatch error.
        let dims_borrow = x.shape();
        let dims = dims_borrow.as_slice();
        if dims.len() != 3 {
            return Err(anyhow!(
                "GatedDeltaNet::forward: x must be rank-3 [B, S, hidden]; got rank {}",
                dims.len()
            ));
        }
        if dims[2] != self.cfg.hidden_size {
            return Err(anyhow!(
                "GatedDeltaNet::forward: x.last_dim={} != hidden_size={}",
                dims[2],
                self.cfg.hidden_size
            ));
        }
        if self.cfg.head_k_dim < 32 || self.cfg.head_k_dim % 32 != 0 {
            return Err(anyhow!(
                "GatedDeltaNet::forward: head_k_dim={} must be a positive multiple of 32 \
                 (Metal kernel requires `n_per_t = Dk/32 >= 1` and full simdgroup coverage)",
                self.cfg.head_k_dim
            ));
        }
        if self.cfg.num_k_heads == 0 || self.cfg.num_v_heads % self.cfg.num_k_heads != 0 {
            return Err(anyhow!(
                "GatedDeltaNet::forward: num_v_heads ({}) must be divisible by num_k_heads ({}) \
                 — kernel uses `hk_idx = hv_idx / (Hv/Hk)` for GQA indexing",
                self.cfg.num_v_heads,
                self.cfg.num_k_heads
            ));
        }

        let batch = dims[0];
        let seq = dims[1];
        if prefixes.is_some() {
            anyhow::ensure!(
                self.flash_math
                    && batch == 1
                    && (2..=super::product_stable_qmm::stable_rows()).contains(&seq)
                    && mask.is_none()
                    && per_row_lens.is_none()
                    && cache.as_deref().is_some_and(|c| c.offsets()[0] > 0),
                "unsupported Qwen4 GDN prefix window"
            );
        }
        if let Some(parents) = parents {
            anyhow::ensure!(
                prefixes.is_some()
                    && parents.shape().as_slice() == [seq]
                    && parents.dtype() == Dtype::Int32,
                "a GDN window tree needs a parent for each row"
            );
        }
        if super::batch_stable_qmm::context_is_armed() && batch > 1 {
            let cache = cache
                .as_deref_mut()
                .ok_or_else(|| anyhow!("batch-stable GatedDelta prefill requires a cache"))?;
            return self.forward_batch_rows_isolated_on(
                x,
                mask,
                per_row_lens,
                cache,
                target,
                layer_idx,
            );
        }
        if super::sequence_stable_gated_delta::is_armed() && seq > 1 {
            return self.forward_sequence_stable_on(
                x,
                mask,
                per_row_lens,
                cache,
                target,
                layer_idx,
            );
        }

        // Step 1: reference-equivalent input projections. DFlash2 reuses
        // these tensors to rebuild an accepted recurrent prefix after a
        // rejection. Quantized products can otherwise vary with sequence
        // width, so isolate only the GDN state-input projections while that
        // capture is active; larger MLP/attention projections stay batched.
        let capture_active = cache
            .as_deref()
            .is_some_and(GatedDeltaCache::speculative_prefix_capture_active);
        let tree = super::dflash_tree::current();
        if let Some(plan) = tree.as_ref() {
            anyhow::ensure!(
                batch == 1 && seq as usize == plan.paths.len() && capture_active && mask.is_none(),
                "invalid flat-tree GDN state"
            );
        }
        let defer_captured_state_commit = capture_active
            && ((super::position_stable_qmm::exact_affine8_b4_q2_is_armed() && seq == 2)
                || tree.is_some());
        // Long-context prefill chunks (from the profile's minimum position on)
        // take the decode route's fused input projection, preparation and
        // gated norm kernels instead of the op-by-op chain (another rounding
        // and summation order, so only from a fixed position on).
        let long_prefill = !self.flash_math
            && seq > 64
            && batch == 1
            && mask.is_none()
            && tree.is_none()
            && !capture_active
            && super::dense_fast_path::gdn_fused_prep_armed()
            && per_row_lens.is_none_or(|lens| lens.iter().all(|&l| l == seq))
            && cache
                .as_deref()
                .zip(long_scan_min_position())
                .is_some_and(|(c, from)| c.offsets()[0] >= from);
        let mut fused_output: Option<Array> = None;
        let ((qkv, z), (b, a)) = {
            // Relaxed ragged rows replay from the captured inputs themselves,
            // so their projections need not reproduce B1 decode bits.
            let isolate = capture_active && !super::position_stable_qmm::relaxed_ragged_is_armed();
            let _stable_linear = isolate.then(super::position_stable_linear::scope);
            let _stable_qmm = isolate.then(super::position_stable_qmm::scope);

            // The gate projections run one position at a time, except in a
            // window profile's prefill chunk, whose products all batch.
            let single_gates = self.flash_math && !super::product_stable_qmm::chunk_armed();

            // Step 1a: in_proj_qkv + in_proj_z, then mask-zero qkv at pad
            // positions. The mask multiply stays bundled with qkv projection
            // because it is the immediate downstream consumer before conv1d.
            //
            // Mask-zero rationale (preserved from the prior standalone block):
            // The conv1d is temporal — its output at real-token position t uses
            // input positions `t-(k-1)..t` as history. Under right-padded batched
            // prefill, real qkv occupies positions `[0, L_i)` and the trailing
            // `[L_i, max_len)` positions are pad; conv1d output AT real positions
            // (t < L_i) only consumes earlier real positions (causal kernel), so
            // it stays clean even without zeroing pad qkv. However, conv1d output
            // AT pad positions reads back into the real-tail (positions
            // `[L_i - (k-1), L_i)`), and the kernel post-write of conv_state then
            // captures those pad-slot outputs — so we zero pad qkv up front to
            // keep pad-slot conv1d output benign and avoid leaking pad embeddings
            // (which are non-zero garbage from in_proj_qkv) into the cache
            // update path's per-row slice.
            //
            // The gated_delta_step kernel's per-token mask only skips compute at
            // pad positions; it does not undo conv1d contamination of real
            // positions. Zeroing qkv at pad positions before conv1d gives real
            // tokens the same zero-history as per-stream forward_on.
            //
            // The same argument applies to `z` (used in RmsNormGated at output);
            // however, `z` is only consumed at REAL positions (gated_delta_step
            // emits zero at pad positions), so pad-position `z` values are
            // discarded anyway. We zero `qkv` only.
            let (qkv, z, b, a) = match &self.input_projections {
                GatedDeltaInputProjections::Separate { qkv, z, b, a } => {
                    let projected_qkv = qkv.forward_on(x, target)?;
                    let projected_z = z.forward_on(x, target)?;
                    let gate = |projection: &Linear| {
                        if single_gates {
                            projection.forward_singleton_gather_on(x, target)
                        } else {
                            projection.forward_on(x, target)
                        }
                    };
                    (projected_qkv, projected_z, gate(b)?, gate(a)?)
                }
                GatedDeltaInputProjections::Fused {
                    projection,
                    qkv,
                    z,
                    b,
                    a,
                    qkv_width,
                    z_width,
                    b_width,
                } => {
                    if super::product_stable_qmm::is_armed()
                        || super::m5_affine4::armed()
                        || (self.flash_math && seq <= super::product_stable_qmm::stable_rows())
                        || long_prefill
                    {
                        let output = projection.forward_on(x, target)?;
                        fused_output = Some(output.clone());
                        let mut parts = mlx::ops::shape::split_at_on(
                            &output,
                            &[
                                *qkv_width,
                                *qkv_width + *z_width,
                                *qkv_width + *z_width + *b_width,
                            ],
                            -1,
                            target,
                        )?;
                        if parts.len() != 4 {
                            return Err(anyhow!(
                                "DFlash2 fused GDN input projection returned {} parts",
                                parts.len()
                            ));
                        }
                        (
                            parts.remove(0),
                            parts.remove(0),
                            parts.remove(0),
                            parts.remove(0),
                        )
                    } else {
                        (
                            qkv.forward_on(x, target)?,
                            z.forward_on(x, target)?,
                            if single_gates {
                                b.forward_singleton_gather_on(x, target)?
                            } else {
                                b.forward_on(x, target)?
                            },
                            if single_gates {
                                a.forward_singleton_gather_on(x, target)?
                            } else {
                                a.forward_on(x, target)?
                            },
                        )
                    }
                }
            };
            let qkv = {
                if let Some(m) = mask {
                    let m_dtype = mlx::ops::cast::astype(m, qkv.dtype())?;
                    let m_broadcast = m_dtype.reshape_on((batch, seq, 1), target)?;
                    &qkv * &m_broadcast
                } else {
                    qkv
                }
            };
            ((qkv, z), (b, a))
        };

        super::decoder_layer::prefill_stage("gdn_in_proj", &[&qkv, &z, &b, &a])?;
        if crate::models::qwen3_5_moe::timing_ablation::skips(
            crate::models::qwen3_5_moe::timing_ablation::GDN_CORE,
        ) {
            // Timing attribution only: zeros that still depend on every input
            // projection, then the output projection.
            let keep = mlx::ops::reduction::sum_on(&qkv, -1, true, target)?;
            let keep = &keep + &mlx::ops::reduction::sum_on(&b, -1, true, target)?;
            let keep = &keep + &mlx::ops::reduction::sum_on(&a, -1, true, target)?;
            let zero_z = mlx::ops::zeros_like(&z)?;
            let normed = &(&z * &zero_z) + &(&keep * &mlx::ops::zeros_like(&keep)?);
            return self.out_proj.forward_on(&normed, target);
        }
        // A prefill chunk of one request on the tensor units: preparation,
        // recurrence and gated norm from the projections. The recurrence
        // takes its sums in another order than the stages below.
        if self.prefill_fused
            && self.flash_math
            && fused_output.is_none()
            && batch == 1
            && seq > super::product_stable_qmm::stable_rows()
            && prefixes.is_none()
            && mask.is_none()
            && tree.is_none()
            && !capture_active
            && per_row_lens.is_none()
            && self.conv1d.bias().is_none()
            && long_scan_min_position().is_none()
        {
            if let Some(c) = cache.as_deref_mut() {
                let zeros;
                let state = if c.offsets().iter().all(|&o| o == 0) {
                    zeros = Array::zeros(
                        [
                            batch,
                            self.cfg.num_v_heads,
                            self.cfg.head_v_dim,
                            self.cfg.head_k_dim,
                        ],
                        Dtype::Float32,
                    )?;
                    &zeros
                } else {
                    c.recurrent_state()
                };
                if let Some(chunk) = crate::models::flash_core::gdn_kernel::chunk_on(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    c.conv_state(),
                    self.conv1d.weight(),
                    &self.a_log,
                    &self.dt_bias,
                    self.norm.weight(),
                    self.norm.eps(),
                    state,
                    target,
                )? {
                    c.update_conv(chunk.tail);
                    c.update_recurrent(chunk.state);
                    c.advance(&[seq])?;
                    super::decoder_layer::prefill_stage("gdn_recurrence", &[&chunk.normed])?;
                    let normed_flat = chunk
                        .normed
                        .reshape_on((batch, seq, self.cfg.value_dim()), target)?;
                    return self.out_proj.forward_on(&normed_flat, target);
                }
            }
        }
        // Fused decode/verify preparation: conv-state prepend, conv1d + SiLU,
        // q/k norms and gates in one dispatch.
        let fused_prep = match (fused_output.as_ref(), cache.as_deref()) {
            (Some(output), Some(c))
                if self.flash_math
                    && super::product_stable_qmm::q1_batch_armed()
                    && (batch == 1 && seq <= super::product_stable_qmm::stable_rows()
                        || seq == 1 && batch <= 4)
                    && mask.is_none()
                    && tree.is_none()
                    && self.conv1d.bias().is_none()
                    && !defer_captured_state_commit
                    && per_row_lens.is_none() =>
            {
                crate::models::qwen4_moe::qwen4_m5::gdn_prep_on(
                    output,
                    c.conv_state(),
                    self.conv1d.weight(),
                    &self.a_log,
                    &self.dt_bias,
                    parents,
                    target,
                )?
            }
            // A prefill chunk: the same preparation from the separate
            // projections, rows in parallel.
            (None, Some(c))
                if self.prefill_fused
                    && self.flash_math
                    && batch == 1
                    && seq > 4
                    && prefixes.is_none()
                    && mask.is_none()
                    && tree.is_none()
                    && !capture_active
                    && per_row_lens.is_none()
                    && self.conv1d.bias().is_none() =>
            {
                crate::models::qwen4_moe::qwen4_m5::gdn_prefill_prep_on(
                    &qkv,
                    &a,
                    &b,
                    c.conv_state(),
                    self.conv1d.weight(),
                    &self.a_log,
                    &self.dt_bias,
                    target,
                )?
            }
            // Bit-identical to the fast-path chain (IronQkNorm, IronGdnGates).
            (Some(output), Some(c))
                if !self.flash_math
                    && super::dense_fast_path::gdn_fused_prep_armed()
                    && mask.is_none()
                    && tree.is_none()
                    && !defer_captured_state_commit
                    && per_row_lens.is_none_or(|lens| lens.iter().all(|&l| l == seq))
                    && self.conv1d.bias().is_none()
                    && self.cfg.head_k_dim == 128
                    && self.cfg.head_v_dim == 128
                    && (seq <= 64 || long_prefill) =>
            {
                let z_width = z.shape().as_slice()[2];
                // Long chunks: same arithmetic, rows carried per threadgroup and
                // only the conv state's tail written (`conv_input` = that tail).
                let prep = if seq > 64 {
                    super::gdn_prep::prep_long_on
                } else {
                    super::gdn_prep::prep_on
                };
                Some(prep(
                    output,
                    c.conv_state(),
                    self.conv1d.weight(),
                    &self.a_log,
                    &self.dt_bias,
                    self.cfg.conv_dim(),
                    z_width,
                    self.cfg.num_k_heads,
                    self.cfg.num_v_heads,
                    target,
                )?)
            }
            // A flat tree: every node is a one-token row whose conv state is
            // the three inputs before it on its path, so each node's values
            // are those of decoding it after its path.
            (Some(output), Some(c))
                if !self.flash_math && tree.is_some()
                    && batch == 1
                    && super::dense_fast_path::gdn_fused_prep_armed()
                    && mask.is_none()
                    // A flat tree always defers its state commit; under the
                    // Dense scope the recorded replay inputs are the same
                    // values (conv input, q/k/v, gates), so it may prepare.
                    && (!defer_captured_state_commit || super::dense_fast_path::is_armed())
                    && per_row_lens.is_none()
                    && self.conv1d.bias().is_none()
                    && self.cfg.head_k_dim == 128
                    && self.cfg.head_v_dim == 128 =>
            {
                let plan = tree.as_ref().expect("checked tree");
                let z_width = z.shape().as_slice()[2];
                let conv_dim = self.cfg.conv_dim();
                let keep = self.cfg.conv_kernel_size - 1;
                let qkv_rows = mlx::ops::indexing::slice_strided_on(
                    output,
                    &[0_i32, 0, 0][..],
                    &[1, seq, conv_dim][..],
                    &[1_i32, 1, 1][..],
                    target,
                )?;
                let conv_input = concatenate(&[c.conv_state(), &qkv_rows], 1)?;
                let states = plan.conv_states(&conv_input, keep, target)?;
                let width = output.shape().as_slice()[2];
                let per_node = output.reshape_on((seq, 1, width), target)?;
                let p = super::gdn_prep::prep_on(
                    &per_node,
                    &states,
                    self.conv1d.weight(),
                    &self.a_log,
                    &self.dt_bias,
                    conv_dim,
                    z_width,
                    self.cfg.num_k_heads,
                    self.cfg.num_v_heads,
                    target,
                )?;
                let (hk, hv) = (self.cfg.num_k_heads, self.cfg.num_v_heads);
                Some(super::gdn_prep::Prepared {
                    conv_input,
                    q: p.q.reshape_on((1, seq, hk, 128), target)?,
                    k: p.k.reshape_on((1, seq, hk, 128), target)?,
                    v: p.v.reshape_on((1, seq, hv, 128), target)?,
                    g: p.g.reshape_on((1, seq, hv), target)?,
                    beta: p.beta.reshape_on((1, seq, hv), target)?,
                })
            }
            _ => None,
        };
        anyhow::ensure!(
            parents.is_none() || fused_prep.is_some(),
            "a GDN window tree needs the fused preparation"
        );
        // Step 2a: prepend conv_state
        let conv_input = if let Some(p) = fused_prep.as_ref() {
            p.conv_input.clone()
        } else {
            match cache.as_mut() {
                Some(c) => concatenate(&[c.conv_state(), &qkv], 1)?,
                None => {
                    let zeros = Array::zeros(
                        (batch, self.cfg.conv_kernel_size - 1, self.cfg.conv_dim()),
                        qkv.dtype(),
                    )?;
                    concatenate(&[&zeros, &qkv], 1)?
                }
            }
        };

        // Step 2b: conv1d + silu
        let conv_out = if fused_prep.is_some() {
            // Unused: the fused preparation produced q/k/v directly.
            qkv.clone()
        } else {
            let conv_out = if let Some(plan) = tree.as_ref() {
                let windows =
                    plan.conv_windows(&conv_input, self.cfg.conv_kernel_size - 1, target)?;
                self.conv1d
                    .forward_on(&windows, target)?
                    .reshape_on((1, seq, self.cfg.conv_dim()), target)?
            } else {
                self.conv1d.forward_on(&conv_input, target)?
            };
            let conv_sig = conv_out.sigmoid()?;
            &conv_out * &conv_sig
        };

        // Step 2c: update conv_state cache.
        //
        // The new conv_state for the next call must capture the last
        // `n_keep = kernel_size - 1` tokens of each row's REAL input. Under
        // right-padded batched prefill the real qkv occupies positions
        // `[k-1, k-1 + L_i)` of conv_input (= old conv_state prepended +
        // qkv with pad zeroed). For row i the real-tail window therefore
        // sits at `[k-1 + L_i - n_keep, k-1 + L_i) == [L_i, L_i + n_keep)`
        // of conv_input — uniform-length and B=1 cases collapse to the
        // last n_keep positions of conv_input (matches pre-right-pad
        // behaviour).
        //
        // When `per_row_lens` is `None` (single-stream / non-batched), we
        // fall back to the simple "last n_keep positions" slice.
        if let Some(c) = cache.as_mut().filter(|_| !defer_captured_state_commit) {
            let n_keep = self.cfg.conv_kernel_size - 1;
            let conv_input_dims = conv_input.shape();
            let total_len = conv_input_dims.as_slice()[1];
            let conv_dim = self.cfg.conv_dim();
            let new_conv_state = match per_row_lens {
                Some(lens) if batch > 1 && !lens.iter().all(|&l| l + n_keep == total_len) => {
                    // Per-row real-tail window starts at position `lens[i]`
                    // in conv_input and spans `n_keep` rows. Express as a
                    // single `take_along_axis` over axis 1 with index tensor
                    // `[B, n_keep, 1]` (broadcasts to [B, n_keep, conv_dim]).
                    if lens.len() as i32 != batch {
                        return Err(anyhow!(
                            "GatedDeltaNet::forward_on: per_row_lens.len()={} != batch={}",
                            lens.len(),
                            batch
                        ));
                    }
                    let mut idx_flat: Vec<u32> = Vec::with_capacity((batch * n_keep) as usize);
                    for &l in lens {
                        for j in 0..n_keep {
                            idx_flat.push((l + j) as u32);
                        }
                    }
                    let idx: Array = (&idx_flat[..], &[batch, n_keep, 1_i32][..])
                        .try_into()
                        .map_err(|e| {
                            anyhow!("GatedDeltaNet::forward_on: idx try_into Array failed: {e:?}")
                        })?;
                    mlx::ops::indexing::take_along_axis_on(&conv_input, &idx, 1, target)?
                }
                // A prefill chunk gathers its tail into an array of its own:
                // a slice view would share (and keep alive) the chunk's whole
                // conv input buffer.
                _ if seq > 16 => {
                    let tail: Vec<u32> =
                        (total_len - n_keep..total_len).map(|i| i as u32).collect();
                    let tail: Array = (&tail[..], &[n_keep][..]).try_into()?;
                    mlx::ops::indexing::take_on(&conv_input, &tail, 1, target)?
                }
                _ => mlx::ops::indexing::slice(
                    &conv_input,
                    vec![0_i32, total_len - n_keep, 0].as_slice(),
                    vec![batch, total_len, conv_dim].as_slice(),
                )?,
            };
            c.update_conv(new_conv_state);
        }

        let (q_scaled, k_scaled, v_per_head, g, beta) = if let Some(p) = fused_prep {
            (p.q, p.k, p.v, p.g, p.beta)
        } else {
            // Step 3: split + reshape per-head
            // conv_out shape: [B, S, conv_dim] = [B, S, key_dim*2 + value_dim]
            // Split at [key_dim, 2*key_dim] → 3 segments [B, S, key_dim], [B, S, key_dim], [B, S, value_dim]
            let (q_per_head, k_per_head, v_per_head) = {
                let split_at = vec![self.cfg.key_dim(), 2 * self.cfg.key_dim()];
                let parts = mlx::ops::shape::split_at_on(&conv_out, &split_at, -1, target)?;
                let q_flat = &parts[0]; // [B, S, num_k_heads * head_k_dim]
                let k_flat = &parts[1]; // [B, S, num_k_heads * head_k_dim]
                let v_flat = &parts[2]; // [B, S, num_v_heads * head_v_dim]

                let q_per_head = q_flat.reshape_on(
                    (batch, seq, self.cfg.num_k_heads, self.cfg.head_k_dim),
                    target,
                )?;
                let k_per_head = k_flat.reshape_on(
                    (batch, seq, self.cfg.num_k_heads, self.cfg.head_k_dim),
                    target,
                )?;
                let v_per_head = v_flat.reshape_on(
                    (batch, seq, self.cfg.num_v_heads, self.cfg.head_v_dim),
                    target,
                )?;
                (q_per_head, k_per_head, v_per_head)
            };

            // Step 4: q/k rms_norm (no weight)
            let (q_scaled, k_scaled) = if self.flash_math {
                crate::models::flash_core::math::normalize_delta_qk_on(
                    &q_per_head,
                    &k_per_head,
                    self.flash_qk
                        .as_ref()
                        .expect("Flash GDN q/k constants are set with flash_math"),
                    target,
                )?
            } else if super::dense_fast_path::gdn_kernels_armed()
                && conv_out.dtype() == Dtype::Bfloat16
                && self.cfg.head_k_dim == 128
            {
                let inv_scale = 1.0_f32 / (self.cfg.head_k_dim as f32).sqrt();
                let (q, k) = mlx::quantization::qk_norm_fused_on(
                    &conv_out,
                    self.cfg.num_k_heads,
                    self.cfg.head_k_dim,
                    0,
                    self.cfg.key_dim(),
                    inv_scale * inv_scale,
                    inv_scale,
                    1e-6,
                    target,
                )?;
                let shape = (batch, seq, self.cfg.num_k_heads, self.cfg.head_k_dim);
                (q.reshape_on(shape, target)?, k.reshape_on(shape, target)?)
            } else {
                let inv_scale = 1.0_f32 / (self.cfg.head_k_dim as f32).sqrt();
                let q_normed = mlx::fast::rms_norm_on(&q_per_head, None, 1e-6, target)?;
                let q_scaled = &q_normed * (inv_scale * inv_scale); // panic-on-err, no `?`
                let k_normed = mlx::fast::rms_norm_on(&k_per_head, None, 1e-6, target)?;
                let k_scaled = &k_normed * inv_scale; // panic-on-err, no `?`
                (q_scaled, k_scaled)
            };

            // Steps 5-6: g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
            let (g, beta) = if !self.flash_math
                && super::dense_fast_path::gdn_kernels_armed()
                && a.dtype() == Dtype::Bfloat16
                && b.dtype() == Dtype::Bfloat16
                && self.a_log.dtype() == Dtype::Bfloat16
                && self.dt_bias.dtype() == Dtype::Bfloat16
            {
                mlx::quantization::gdn_gates_fused_on(&a, &b, &self.a_log, &self.dt_bias, target)?
            } else {
                // Step 5: compute_g = exp(-exp(A_log) * softplus(a + dt_bias))
                // softplus stabilised: where(x > 20, x, log(1 + exp(x)))
                let g = {
                    let x_sp = &a + &self.dt_bias;
                    let twenty: Array = (&[20.0_f32][..], ()).try_into()?;
                    let zeros = a.zeros_like()?;
                    let safe = zeros.logaddexp(&x_sp)?;
                    let cond = x_sp.greater(&twenty)?;
                    let sp = cond.where_(&x_sp, &safe)?;
                    let a_log_f32 = mlx::ops::cast::astype(&self.a_log, Dtype::Float32)?;
                    let exp_alog = a_log_f32.exp()?;
                    let neg_exp_alog = mlx::ops::binary::negative(&exp_alog)?;
                    let inner = &neg_exp_alog * &sp;
                    inner.exp()?
                };

                // Step 6: beta = sigmoid(b)
                let beta = b.sigmoid_on(target)?;
                (g, beta)
            };
            (q_scaled, k_scaled, v_per_head, g, beta)
        };
        super::decoder_layer::prefill_stage(
            "gdn_conv_norm_gates",
            &[&q_scaled, &k_scaled, &v_per_head, &g, &beta],
        )?;

        let y = if let Some(plan) = tree.as_ref() {
            super::dflash_tree::recurrent(
                plan,
                &q_scaled,
                &k_scaled,
                &v_per_head,
                &g,
                &beta,
                cache
                    .as_deref()
                    .expect("validated tree cache")
                    .recurrent_state(),
                target,
            )?
        } else {
            // Step 7a: build/get the appropriate kernel. The initial
            // prefill chunk has a logically all-zero recurrent state; use
            // a zero-state variant so the kernel does not read or
            // materialize a large fp32 zero buffer.
            let zero_state = match cache.as_deref() {
                Some(c) => c.offsets().iter().all(|&o| o == 0),
                None => true,
            };
            // A captured multi-token ragged window (no tree): its commit
            // always restores the capture's base state and replays the
            // accepted steps, so the window's final state is never read
            // (`DENSE_VERIFY_OMIT_GDN_STATE`; offsets still advance). A
            // single-request linear window keeps its state output: a fully
            // accepted window discards the capture without a replay.
            let omit_window_state = capture_active
                && tree.is_none()
                && seq > 1
                && super::gated_attention::ragged_rows_armed_pub()
                && super::dense_fast_path::verify_omit_gdn_state_requested();
            let omit_state_output =
                (defer_captured_state_commit || omit_window_state) && !zero_state;
            let kernel = if omit_state_output {
                if mask.is_some() {
                    self.kernel_no_state_masked.get_or_init(|| {
                        build_gated_delta_no_state_kernel(true)
                            .expect("build no-state masked kernel")
                    })
                } else {
                    self.kernel_no_state_no_mask.get_or_init(|| {
                        build_gated_delta_no_state_kernel(false).expect("build no-state kernel")
                    })
                }
            } else {
                match (mask.is_some(), zero_state) {
                    (true, true) => self.kernel_zero_state_masked.get_or_init(|| {
                        build_gated_delta_zero_state_kernel(true)
                            .expect("build zero-state masked kernel")
                    }),
                    (false, true) => self.kernel_zero_state_no_mask.get_or_init(|| {
                        build_gated_delta_zero_state_kernel(false)
                            .expect("build zero-state no-mask kernel")
                    }),
                    (true, false) => self.kernel_masked.get_or_init(|| {
                        build_gated_delta_kernel(true).expect("build masked kernel")
                    }),
                    (false, false) => self.kernel_no_mask.get_or_init(|| {
                        build_gated_delta_kernel(false).expect("build no-mask kernel")
                    }),
                }
            };

            // Step 7b: get state_in only after the stream has advanced.
            // Note: `Array::clone()` is cheap (Arc-share refcount inc on
            // `array_desc_`, not a deep memory copy); the regular kernel
            // dispatch needs an `&Array`, and the cache must keep its slot
            // for `update_recurrent` later.
            let state_in = if zero_state {
                None
            } else {
                Some(
                    cache
                        .as_deref()
                        .expect("nonzero GDN state requires cache to exist")
                        .recurrent_state()
                        .clone(),
                )
            };

            let in_dtype = x.dtype();
            let st_dtype = Dtype::Float32;
            // Step 7c/7d: the prefill recurrence over `len` tokens from `start`.
            let mut regular = |start: i32,
                               len: i32,
                               state_in: Option<&Array>|
             -> Result<(Array, Option<Array>)> {
                let part = |a: &Array| -> Result<Array> {
                    if start == 0 && len == seq {
                        return Ok(a.clone());
                    }
                    let dims = a.shape();
                    let dims = dims.as_slice();
                    let mut lo = vec![0; dims.len()];
                    let mut hi = dims.to_vec();
                    lo[1] = start;
                    hi[1] = start + len;
                    Ok(mlx::ops::indexing::slice_on(a, &lo[..], &hi[..], target)?)
                };
                let (q, k, v, g, beta) = (
                    part(&q_scaled)?,
                    part(&k_scaled)?,
                    part(&v_per_head)?,
                    part(&g)?,
                    part(&beta)?,
                );
                if self.flash_math
                    && prefixes.is_none()
                    && len > 1
                    && mask.is_none()
                    && self.cfg.head_k_dim == 128
                    && self.cfg.head_v_dim % 8 == 0
                    && g.dtype() == Dtype::Float32
                {
                    let zeros;
                    let state = if let Some(state) = state_in {
                        state
                    } else {
                        zeros = Array::zeros(
                            [
                                batch,
                                self.cfg.num_v_heads,
                                self.cfg.head_v_dim,
                                self.cfg.head_k_dim,
                            ],
                            Dtype::Float32,
                        )?;
                        &zeros
                    };
                    let (y, state) = crate::models::flash_core::gdn_kernel::prefill_on(
                        &q, &k, &v, &g, &beta, state, target,
                    )?;
                    return Ok((y, Some(state)));
                }
                let t_arr: Array = (&[len][..], ()).try_into()?;
                let y_shape =
                    Shape::from(vec![batch, len, self.cfg.num_v_heads, self.cfg.head_v_dim]);
                let state_shape = Shape::from(vec![
                    batch,
                    self.cfg.num_v_heads,
                    self.cfg.head_v_dim,
                    self.cfg.head_k_dim,
                ]);
                let mut kernel_inputs: Vec<&Array> = vec![&q, &k, &v, &g, &beta];
                if let Some(state_in) = state_in {
                    kernel_inputs.push(state_in);
                }
                kernel_inputs.push(&t_arr);
                if let Some(m) = mask {
                    kernel_inputs.push(m);
                }
                kernel_inputs.extend(parents);
                kernel_inputs.extend(pending.iter().flatten());
                let mut output_shapes = vec![y_shape];
                let mut output_dtypes = vec![in_dtype];
                // A tree's rows leave what replays them, not their states: a
                // state is 2 MB and the window keeps one, and writing all of
                // them would hold up the experts' reads behind this kernel.
                let emit_state = !omit_state_output && (parents.is_none() || pending.is_some());
                if emit_state {
                    output_shapes.push(if prefixes.is_some() && parents.is_none() {
                        Shape::from([
                            len,
                            self.cfg.num_v_heads,
                            self.cfg.head_v_dim,
                            self.cfg.head_k_dim,
                        ])
                    } else {
                        state_shape
                    });
                    output_dtypes.push(st_dtype);
                }
                static PREFIX_KERNEL: OnceLock<MetalKernel> = OnceLock::new();
                static TREE_KERNEL: OnceLock<MetalKernel> = OnceLock::new();
                static REPLAY_KERNEL: OnceLock<MetalKernel> = OnceLock::new();
                let kernel = if pending.is_some() {
                    REPLAY_KERNEL.get_or_init(|| {
                        build_gated_delta_kernel_impl(false, false, true, Prefixes::TreeAfter)
                            .expect("Qwen4 GDN replay kernel")
                    })
                } else if parents.is_some() {
                    TREE_KERNEL.get_or_init(|| {
                        build_gated_delta_kernel_impl(false, false, false, Prefixes::Tree)
                            .expect("Qwen4 GDN tree kernel")
                    })
                } else if prefixes.is_some() {
                    PREFIX_KERNEL.get_or_init(|| {
                        build_gated_delta_kernel_impl(false, false, true, Prefixes::Chain)
                            .expect("Qwen4 GDN prefix kernel")
                    })
                } else {
                    kernel
                };
                let mut outputs = kernel
                    .dispatch_builder()
                    .inputs(&kernel_inputs)
                    .output_shapes(&output_shapes)
                    .output_dtypes(&output_dtypes)
                    .grid(32, self.cfg.head_v_dim, batch * self.cfg.num_v_heads)
                    .threadgroup(32, 4, 1)
                    .template_int("Dk", self.cfg.head_k_dim)
                    .template_int("Dv", self.cfg.head_v_dim)
                    .template_int("Hk", self.cfg.num_k_heads)
                    .template_int("Hv", self.cfg.num_v_heads)
                    .template_dtype("InT", in_dtype)
                    .template_dtype("StT", st_dtype)
                    .stream(target)
                    .dispatch()?;
                let y = outputs.take_at(0)?; // [B, len, Hv, Dv]
                let new_state = emit_state.then(|| outputs.take_at(0)).transpose()?; // [B, Hv, Dv, Dk]
                if let (Some(prefixes), true) = (prefixes.as_mut(), parents.is_some()) {
                    // The convolution after each row, which the preparation
                    // wrote whole, the replay's inputs, and the state the
                    // rows start from if this kernel computed it.
                    let keep = self.cfg.conv_kernel_size - 1;
                    for t in 0..len {
                        prefixes.push(conv_input.slice_on(
                            [0, t * keep, 0],
                            [1, (t + 1) * keep, self.cfg.conv_dim()],
                            target,
                        )?);
                    }
                    prefixes.extend([k, v, g, beta]);
                    prefixes.extend(new_state.clone());
                    Ok((y, new_state.or_else(|| state_in.cloned())))
                } else if let Some(prefixes) = prefixes.as_mut() {
                    let states = new_state.as_ref().expect("prefix kernel emits state");
                    let keep = self.cfg.conv_kernel_size - 1;
                    for t in 0..len {
                        prefixes.push(conv_input.slice_on(
                            [0, t + 1, 0],
                            [1, t + 1 + keep, self.cfg.conv_dim()],
                            target,
                        )?);
                        prefixes.push(states.slice_on(
                            [t, 0, 0, 0],
                            [
                                t + 1,
                                self.cfg.num_v_heads,
                                self.cfg.head_v_dim,
                                self.cfg.head_k_dim,
                            ],
                            target,
                        )?);
                    }
                    Ok((y, prefixes.last().cloned()))
                } else {
                    Ok((y, new_state))
                }
            };

            // Long-context prefill: tokens from the profile's minimum position
            // on run the long-chunk recurrence (same recurrence, another
            // summation order), splitting a chunk that straddles it. Decode
            // and verify windows (at most 16 rows) keep the recurrent kernel's
            // arithmetic, which the speculative commit replays.
            let offset = cache.as_deref().map_or(0, |c| c.offsets()[0]);
            let long_from = long_scan_min_position()
                .filter(|&from| {
                    seq > 16
                        && !zero_state
                        && !omit_state_output
                        && mask.is_none()
                        && batch == 1
                        && in_dtype == Dtype::Bfloat16
                        && self.cfg.head_k_dim == 128
                        && self.cfg.head_v_dim % 16 == 0
                        && per_row_lens.is_none_or(|lens| lens.iter().all(|&l| l == seq))
                        && offset + seq > from
                })
                .map(|from| (from - offset).max(0));
            let (y, new_state) = match (long_from, state_in.as_ref()) {
                (Some(split), Some(state_in)) => {
                    let (head_y, mid_state) = if split > 0 {
                        let (y, state) = regular(0, split, Some(state_in))?;
                        (Some(y), state.expect("state output requested"))
                    } else {
                        (None, state_in.clone())
                    };
                    let slice = |a: &Array| -> Result<Array> {
                        if split == 0 {
                            return Ok(a.clone());
                        }
                        let dims = a.shape();
                        let dims = dims.as_slice();
                        let mut lo = vec![0; dims.len()];
                        lo[1] = split;
                        Ok(mlx::ops::indexing::slice_on(a, &lo[..], dims, target)?)
                    };
                    let (tail_y, state) = super::gdn_scan::scan_on(
                        &slice(&q_scaled)?,
                        &slice(&k_scaled)?,
                        &slice(&v_per_head)?,
                        &slice(&g)?,
                        &slice(&beta)?,
                        &mid_state,
                        self.cfg.num_k_heads,
                        self.cfg.num_v_heads,
                        self.cfg.head_k_dim,
                        self.cfg.head_v_dim,
                        target,
                    )?;
                    let y = match head_y {
                        Some(head) => {
                            mlx::ops::shape::concatenate_on(&[&head, &tail_y], 1, target)?
                        }
                        None => tail_y,
                    };
                    (y, Some(state))
                }
                _ => regular(0, seq, state_in.as_ref())?,
            };

            // Step 7e: update cache recurrent_state, advance offset
            let advance =
                new_state.is_some() || (omit_window_state && !defer_captured_state_commit);
            if let (Some(c), true) = (cache.as_mut(), advance) {
                if let Some(new_state) = new_state {
                    c.update_recurrent(new_state);
                }
                let lens_owned: Vec<i32>;
                let lens_ref: &[i32] = match per_row_lens {
                    Some(l) => l,
                    None => {
                        // Non-batched single-stream caller: lockstep-equivalent uniform.
                        lens_owned = vec![seq; batch as usize];
                        &lens_owned
                    }
                };
                c.advance(lens_ref)?;
            }
            y
        };

        if let Some(c) = cache {
            if c.speculative_prefix_capture_active() {
                c.record_speculative_replay(
                    &conv_input,
                    &q_scaled,
                    &k_scaled,
                    &v_per_head,
                    &g,
                    &beta,
                    mask,
                    target,
                )?;
            }
        }

        super::decoder_layer::prefill_stage("gdn_recurrence", &[&y])?;
        // Step 8: RmsNormGated(y, z) + reshape + out_proj
        let gated_in_place = match (fused_output.as_ref(), self.norm.weight()) {
            (Some(output), weight)
                if !self.flash_math
                    && (super::fused_norm::requested() || super::dense_fast_path::is_armed())
                    && mask.is_none()
                    && (tree.is_none() || super::dense_fast_path::is_armed())
                    && self.cfg.head_v_dim == 128
                    && (seq <= 64 || long_prefill) =>
            {
                Some(super::gdn_prep::gated_norm_on(
                    &y,
                    output,
                    self.cfg.conv_dim(),
                    weight,
                    self.norm.eps(),
                    target,
                )?)
            }
            _ => None,
        };
        if let Some(normed_flat) = gated_in_place {
            return self.out_proj.forward_on(&normed_flat, target);
        }
        let out = {
            let z_per_head = z.reshape_on(
                (batch, seq, self.cfg.num_v_heads, self.cfg.head_v_dim),
                target,
            )?;
            let normed = if self.flash_math
                && self.prefill_fused
                && batch == 1
                && seq > super::product_stable_qmm::stable_rows()
            {
                crate::models::flash_core::math::sigmoid_gated_rms_impl(
                    &y,
                    &z_per_head,
                    self.norm.weight(),
                    self.norm.eps(),
                    target,
                    true,
                )?
            } else if self.flash_math {
                crate::models::flash_core::math::sigmoid_gated_rms_on(
                    &y,
                    &z_per_head,
                    self.norm.weight(),
                    self.norm.eps(),
                    target,
                )?
            } else {
                self.norm.forward_on(&y, Some(&z_per_head), target)?
            };
            let normed_flat = normed.reshape_on((batch, seq, self.cfg.value_dim()), target)?;
            self.out_proj.forward_on(&normed_flat, target)?
        };

        Ok(out)
    }

    pub(crate) fn restore_speculative_prefix_on(
        &self,
        cache: &mut GatedDeltaCache,
        accepted_len: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        if accepted_len == 0 {
            return Err(anyhow!(
                "GatedDeltaNet speculative accepted prefix cannot be empty"
            ));
        }
        let target = target.into();
        let capture = cache.take_speculative_replay()?;
        let sequence = usize::try_from(capture.q.shape().as_slice()[1])?;
        if accepted_len > sequence {
            return Err(anyhow!(
                "GatedDeltaNet accepted prefix {accepted_len} exceeds captured sequence {sequence}"
            ));
        }
        if capture.prefix_states.len() == sequence {
            cache.restore(&capture.prefix_states[accepted_len - 1])?;
            return Ok(());
        }
        cache.restore(&capture.base)?;

        let accepted_len_i32 = i32::try_from(accepted_len)?;
        if let Some(rows) = capture.rows.as_ref() {
            // A tree's accepted path: replay its rows in place (state only).
            let batch = capture.k.shape().as_slice()[0];
            let new_state = replay_rows_on(
                [&capture.k, &capture.v, &capture.g, &capture.beta],
                cache.recurrent_state(),
                rows,
                accepted_len_i32,
                target,
            )?;
            let keep = self.cfg.conv_kernel_size - 1;
            let conv_dims = capture.conv_input.shape();
            let conv_dims = conv_dims.as_slice();
            let new_conv_state = mlx::ops::indexing::slice_strided_on(
                &capture.conv_input,
                &[0_i32, accepted_len_i32, 0][..],
                &[batch, accepted_len_i32 + keep, conv_dims[2]][..],
                &[1_i32, 1, 1][..],
                target,
            )?;
            cache.update_conv(new_conv_state);
            cache.update_recurrent(new_state);
            cache.advance(&vec![accepted_len_i32; batch as usize])?;
            return Ok(());
        }
        let q = slice_sequence_prefix_on(&capture.q, accepted_len_i32, target)?;
        let k = slice_sequence_prefix_on(&capture.k, accepted_len_i32, target)?;
        let v = slice_sequence_prefix_on(&capture.v, accepted_len_i32, target)?;
        let g = slice_sequence_prefix_on(&capture.g, accepted_len_i32, target)?;
        let beta = slice_sequence_prefix_on(&capture.beta, accepted_len_i32, target)?;
        let mask = capture
            .mask
            .as_ref()
            .map(|mask| slice_sequence_prefix_on(mask, accepted_len_i32, target))
            .transpose()?;

        let batch = q.shape().as_slice()[0];
        let kernel = if mask.is_some() {
            self.kernel_masked
                .get_or_init(|| build_gated_delta_kernel(true).expect("build masked kernel"))
        } else {
            self.kernel_no_mask
                .get_or_init(|| build_gated_delta_kernel(false).expect("build no-mask kernel"))
        };
        let t_arr: Array = (&[accepted_len_i32][..], ()).try_into()?;
        let mut kernel_inputs = vec![&q, &k, &v, &g, &beta, cache.recurrent_state(), &t_arr];
        if let Some(mask) = mask.as_ref() {
            kernel_inputs.push(mask);
        }
        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&kernel_inputs)
            .output_shapes(&[
                Shape::from((
                    batch,
                    accepted_len_i32,
                    self.cfg.num_v_heads,
                    self.cfg.head_v_dim,
                )),
                Shape::from((
                    batch,
                    self.cfg.num_v_heads,
                    self.cfg.head_v_dim,
                    self.cfg.head_k_dim,
                )),
            ])
            .output_dtypes(&[q.dtype(), Dtype::Float32])
            .grid(32, self.cfg.head_v_dim, batch * self.cfg.num_v_heads)
            .threadgroup(32, 4, 1)
            .template_int("Dk", self.cfg.head_k_dim)
            .template_int("Dv", self.cfg.head_v_dim)
            .template_int("Hk", self.cfg.num_k_heads)
            .template_int("Hv", self.cfg.num_v_heads)
            .template_dtype("InT", q.dtype())
            .template_dtype("StT", Dtype::Float32)
            .stream(target)
            .dispatch()?;
        let _unused_output = outputs.take_at(0)?;
        let new_state = outputs.take_at(0)?;

        let keep = self.cfg.conv_kernel_size - 1;
        let conv_shape = capture.conv_input.shape();
        let conv_dims = conv_shape.as_slice();
        let new_conv_state = mlx::ops::indexing::slice_strided_on(
            &capture.conv_input,
            &[0_i32, accepted_len_i32, 0][..],
            &[batch, accepted_len_i32 + keep, conv_dims[2]][..],
            &[1_i32, 1, 1][..],
            target,
        )?;
        cache.update_conv(new_conv_state);
        cache.update_recurrent(new_state);
        cache.advance(&vec![accepted_len_i32; batch as usize])?;
        Ok(())
    }

    pub(crate) fn restore_speculative_prefix_rows_on(
        &self,
        cache: &mut GatedDeltaCache,
        accepted_lens: &[usize],
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        let target = target.into();
        if accepted_lens.is_empty() {
            return Err(anyhow!(
                "GatedDeltaNet accepted prefix rows cannot be empty"
            ));
        }
        let capture = cache.take_speculative_replay()?;
        let sequence = usize::try_from(capture.q.shape().as_slice()[1])?;
        if accepted_lens.len() != cache.offsets().len() {
            return Err(anyhow!(
                "GatedDeltaNet accepted prefix rows {} != cache batch {}",
                accepted_lens.len(),
                cache.offsets().len()
            ));
        }
        if accepted_lens.iter().any(|&accepted| accepted > sequence) {
            return Err(anyhow!(
                "GatedDeltaNet accepted prefix exceeds captured sequence {sequence}"
            ));
        }
        if accepted_lens.contains(&0) {
            for (row, &accepted_len) in accepted_lens.iter().enumerate() {
                let (conv_state, recurrent_state, cached_len) = if accepted_len == 0 {
                    capture.base.prefix_state_for_row_on(row, target)?
                } else if capture.prefix_states.len() == sequence {
                    capture.prefix_states[accepted_len - 1].prefix_state_for_row_on(row, target)?
                } else {
                    self.replay_captured_prefix_row_on(&capture, row, accepted_len, target)?
                };
                cache.restore_prefix_state_for_row_on(
                    &conv_state,
                    &recurrent_state,
                    row,
                    cached_len,
                    target,
                )?;
            }
            return Ok(());
        }
        if capture.prefix_states.len() != sequence {
            let batch = i32::try_from(accepted_lens.len())?;
            let sequence_i32 = i32::try_from(sequence)?;
            let accepted_mask_values = accepted_lens
                .iter()
                .flat_map(|&accepted| (0..sequence).map(move |position| position < accepted))
                .collect::<Vec<_>>();
            let accepted_mask: Array =
                (accepted_mask_values.as_slice(), &[batch, sequence_i32][..]).try_into()?;
            let replay_mask = if let Some(mask) = capture.mask.as_ref() {
                let disabled = Array::zeros((batch, sequence_i32), Dtype::Bool)?;
                mlx::ops::indexing::where_on(mask, &accepted_mask, &disabled, target)?
            } else {
                accepted_mask
            };
            cache.restore(&capture.base)?;
            let new_state = if capture.mask.is_none() && commit_kernel_requested() {
                let counts = accepted_lens
                    .iter()
                    .map(|&accepted| i32::try_from(accepted))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let counts: Array = (&counts[..], &[batch][..]).try_into()?;
                let mut inputs = vec![
                    &capture.k,
                    &capture.v,
                    &capture.g,
                    &capture.beta,
                    cache.recurrent_state(),
                    &counts,
                ];
                inputs.extend(capture.rows.as_ref());
                let kernel = if capture.rows.is_some() {
                    commit_rows_kernel()
                } else {
                    commit_kernel()
                };
                kernel
                    .dispatch_builder()
                    .inputs(&inputs)
                    .output_shapes(&[Shape::from((
                        batch,
                        self.cfg.num_v_heads,
                        self.cfg.head_v_dim,
                        self.cfg.head_k_dim,
                    ))])
                    .output_dtypes(&[Dtype::Float32])
                    .grid(32, self.cfg.head_v_dim, batch * self.cfg.num_v_heads)
                    .threadgroup(32, 4, 1)
                    .template_int("Dk", self.cfg.head_k_dim)
                    .template_int("Dv", self.cfg.head_v_dim)
                    .template_int("Hk", self.cfg.num_k_heads)
                    .template_int("Hv", self.cfg.num_v_heads)
                    .stream(target)
                    .dispatch()?
                    .take_at(0)?
            } else {
                let kernel = self
                    .kernel_masked
                    .get_or_init(|| build_gated_delta_kernel(true).expect("build masked kernel"));
                let t_arr: Array = (&[sequence_i32][..], ()).try_into()?;
                let mut outputs = kernel
                    .dispatch_builder()
                    .inputs(&[
                        &capture.q,
                        &capture.k,
                        &capture.v,
                        &capture.g,
                        &capture.beta,
                        cache.recurrent_state(),
                        &t_arr,
                        &replay_mask,
                    ])
                    .output_shapes(&[
                        Shape::from((
                            batch,
                            sequence_i32,
                            self.cfg.num_v_heads,
                            self.cfg.head_v_dim,
                        )),
                        Shape::from((
                            batch,
                            self.cfg.num_v_heads,
                            self.cfg.head_v_dim,
                            self.cfg.head_k_dim,
                        )),
                    ])
                    .output_dtypes(&[capture.q.dtype(), Dtype::Float32])
                    .grid(32, self.cfg.head_v_dim, batch * self.cfg.num_v_heads)
                    .threadgroup(32, 4, 1)
                    .template_int("Dk", self.cfg.head_k_dim)
                    .template_int("Dv", self.cfg.head_v_dim)
                    .template_int("Hk", self.cfg.num_k_heads)
                    .template_int("Hv", self.cfg.num_v_heads)
                    .template_dtype("InT", capture.q.dtype())
                    .template_dtype("StT", Dtype::Float32)
                    .stream(target)
                    .dispatch()?;
                let _unused_output = outputs.take_at(0)?;
                outputs.take_at(0)?
            };

            let keep = self.cfg.conv_kernel_size - 1;
            let conv_dims = capture.conv_input.shape();
            let conv_dims = conv_dims.as_slice();
            let mut conv_rows = Vec::with_capacity(accepted_lens.len());
            for (row, &accepted_len) in accepted_lens.iter().enumerate() {
                let accepted_len = i32::try_from(accepted_len)?;
                let row = i32::try_from(row)?;
                conv_rows.push(mlx::ops::indexing::slice_strided_on(
                    &capture.conv_input,
                    &[row, accepted_len, 0][..],
                    &[row + 1, accepted_len + keep, conv_dims[2]][..],
                    &[1_i32, 1, 1][..],
                    target,
                )?);
            }
            let conv_row_refs = conv_rows.iter().collect::<Vec<_>>();
            let new_conv_state = mlx::ops::shape::concatenate_on(&conv_row_refs, 0, target)?;
            let advances = accepted_lens
                .iter()
                .map(|&accepted| i32::try_from(accepted))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            cache.update_conv(new_conv_state);
            cache.update_recurrent(new_state);
            cache.advance(&advances)?;
            return Ok(());
        }
        for (row, &accepted_len) in accepted_lens.iter().enumerate() {
            let snapshot = &capture.prefix_states[accepted_len - 1];
            let (conv_state, recurrent_state, cached_len) =
                snapshot.prefix_state_for_row_on(row, target)?;
            cache.restore_prefix_state_for_row_on(
                &conv_state,
                &recurrent_state,
                row,
                cached_len,
                target,
            )?;
        }
        Ok(())
    }

    /// Device half of a per-row speculative commit: the recurrent state
    /// replayed for each row's accepted steps (`counts` `[B]` int32 on the
    /// GPU) and the conv state taken at each row's accepted offset. The
    /// offsets advance in [`Self::finish_speculative_rows_host`]. Returns
    /// false, leaving the capture in place, when it needs the host path.
    pub(crate) fn commit_speculative_rows_device_on(
        &self,
        cache: &mut GatedDeltaCache,
        counts: &Array,
        target: StreamOrDevice,
    ) -> Result<bool> {
        let capture = cache.take_speculative_replay()?;
        let sequence = usize::try_from(capture.q.shape().as_slice()[1])?;
        let batch = i32::try_from(cache.offsets().len())?;
        if capture.mask.is_some()
            || capture.prefix_states.len() == sequence
            || counts.size() != usize::try_from(batch)?
        {
            cache.put_speculative_replay(capture);
            return Ok(false);
        }
        cache.restore(&capture.base)?;
        let new_state = commit_kernel()
            .dispatch_builder()
            .inputs(&[
                &capture.k,
                &capture.v,
                &capture.g,
                &capture.beta,
                cache.recurrent_state(),
                counts,
            ])
            .output_shapes(&[Shape::from((
                batch,
                self.cfg.num_v_heads,
                self.cfg.head_v_dim,
                self.cfg.head_k_dim,
            ))])
            .output_dtypes(&[Dtype::Float32])
            .grid(32, self.cfg.head_v_dim, batch * self.cfg.num_v_heads)
            .threadgroup(32, 4, 1)
            .template_int("Dk", self.cfg.head_k_dim)
            .template_int("Dv", self.cfg.head_v_dim)
            .template_int("Hk", self.cfg.num_k_heads)
            .template_int("Hv", self.cfg.num_v_heads)
            .stream(target)
            .dispatch()?
            .take_at(0)?;
        let keep = self.cfg.conv_kernel_size - 1;
        let conv_dims = capture.conv_input.shape();
        let conv_dims = conv_dims.as_slice();
        let new_conv_state = conv_gather_kernel()
            .dispatch_builder()
            .inputs(&[&capture.conv_input, counts])
            .output_shapes(&[Shape::from((batch, keep, conv_dims[2]))])
            .output_dtypes(&[capture.conv_input.dtype()])
            .grid(conv_dims[2], keep, batch)
            .threadgroup(256.min(conv_dims[2]), 1, 1)
            .template_int("L", conv_dims[1])
            .template_int("C", conv_dims[2])
            .template_int("KEEP", keep)
            .stream(target)
            .dispatch()?
            .take_at(0)?;
        cache.update_conv(new_conv_state);
        cache.update_recurrent(new_state);
        Ok(true)
    }

    /// Host half of [`Self::commit_speculative_rows_device_on`].
    pub(crate) fn finish_speculative_rows_host(
        &self,
        cache: &mut GatedDeltaCache,
        accepted_lens: &[usize],
    ) -> Result<()> {
        let advances = accepted_lens
            .iter()
            .map(|&accepted| i32::try_from(accepted))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        cache.advance(&advances)
    }

    fn replay_captured_prefix_row_on(
        &self,
        capture: &GatedDeltaReplayCapture,
        row: usize,
        accepted_len: usize,
        target: StreamOrDevice,
    ) -> Result<(Array, Array, i32)> {
        let row_i32 = i32::try_from(row)?;
        let accepted_len_i32 = i32::try_from(accepted_len)?;
        let q = slice_sequence_prefix_on(
            &slice_batch_row_or_broadcast(&capture.q, row_i32, target)?,
            accepted_len_i32,
            target,
        )?;
        let k = slice_sequence_prefix_on(
            &slice_batch_row_or_broadcast(&capture.k, row_i32, target)?,
            accepted_len_i32,
            target,
        )?;
        let v = slice_sequence_prefix_on(
            &slice_batch_row_or_broadcast(&capture.v, row_i32, target)?,
            accepted_len_i32,
            target,
        )?;
        let g = slice_sequence_prefix_on(
            &slice_batch_row_or_broadcast(&capture.g, row_i32, target)?,
            accepted_len_i32,
            target,
        )?;
        let beta = slice_sequence_prefix_on(
            &slice_batch_row_or_broadcast(&capture.beta, row_i32, target)?,
            accepted_len_i32,
            target,
        )?;
        let mask = capture
            .mask
            .as_ref()
            .map(|mask| {
                let row_mask = slice_batch_row_or_broadcast(mask, row_i32, target)?;
                slice_sequence_prefix_on(&row_mask, accepted_len_i32, target)
            })
            .transpose()?;
        let (_, base_recurrent_state, base_cached_len) =
            capture.base.prefix_state_for_row_on(row, target)?;

        let kernel = if mask.is_some() {
            self.kernel_masked
                .get_or_init(|| build_gated_delta_kernel(true).expect("build masked kernel"))
        } else {
            self.kernel_no_mask
                .get_or_init(|| build_gated_delta_kernel(false).expect("build no-mask kernel"))
        };
        let t_arr: Array = (&[accepted_len_i32][..], ()).try_into()?;
        let mut kernel_inputs = vec![&q, &k, &v, &g, &beta, &base_recurrent_state, &t_arr];
        if let Some(mask) = mask.as_ref() {
            kernel_inputs.push(mask);
        }
        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&kernel_inputs)
            .output_shapes(&[
                Shape::from((
                    1_i32,
                    accepted_len_i32,
                    self.cfg.num_v_heads,
                    self.cfg.head_v_dim,
                )),
                Shape::from((
                    1_i32,
                    self.cfg.num_v_heads,
                    self.cfg.head_v_dim,
                    self.cfg.head_k_dim,
                )),
            ])
            .output_dtypes(&[q.dtype(), Dtype::Float32])
            .grid(32, self.cfg.head_v_dim, self.cfg.num_v_heads)
            .threadgroup(32, 4, 1)
            .template_int("Dk", self.cfg.head_k_dim)
            .template_int("Dv", self.cfg.head_v_dim)
            .template_int("Hk", self.cfg.num_k_heads)
            .template_int("Hv", self.cfg.num_v_heads)
            .template_dtype("InT", q.dtype())
            .template_dtype("StT", Dtype::Float32)
            .stream(target)
            .dispatch()?;
        let _unused_output = outputs.take_at(0)?;
        let recurrent_state = outputs.take_at(0)?;

        let conv_input = slice_batch_row_or_broadcast(&capture.conv_input, row_i32, target)?;
        let conv_dims = conv_input.shape();
        let conv_dims = conv_dims.as_slice();
        let keep = self.cfg.conv_kernel_size - 1;
        let conv_state = mlx::ops::indexing::slice_strided_on(
            &conv_input,
            &[0_i32, accepted_len_i32, 0][..],
            &[1_i32, accepted_len_i32 + keep, conv_dims[2]][..],
            &[1_i32, 1, 1][..],
            target,
        )?;
        let cached_len = base_cached_len
            .checked_add(accepted_len_i32)
            .ok_or_else(|| anyhow!("GatedDeltaNet accepted prefix offset overflow"))?;
        Ok((conv_state, recurrent_state, cached_len))
    }

    /// Preserve the cache-bearing B1 numerical morphology while the surrounding
    /// decoder layer remains batched. DFlash2 batched prefill arms this route:
    /// the ordinary batched GatedDelta state is close but not bit-exact for
    /// affine4 or affine8, and later tensor verification can amplify that
    /// difference into a token mismatch.
    #[allow(clippy::too_many_arguments)]
    fn forward_batch_rows_isolated_on(
        &self,
        x: &Array,
        mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        cache: &mut GatedDeltaCache,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        let shape = x.shape();
        let [batch, sequence, hidden] = *<&[i32; 3]>::try_from(shape.as_slice())
            .map_err(|_| anyhow!("batch-stable GatedDelta requires [B,S,H]"))?;
        let mut outputs = Vec::with_capacity(batch as usize);
        for row in 0..batch {
            let row_x = mlx::ops::indexing::slice_strided_on(
                x,
                &[row, 0_i32, 0][..],
                &[row + 1, sequence, hidden][..],
                &[1_i32, 1, 1][..],
                target,
            )?;
            let row_mask = mask
                .map(|mask| slice_batch_row_or_broadcast(mask, row, target))
                .transpose()?;
            let row_lens = per_row_lens.map(|lens| [lens[row as usize]]);
            let mut row_cache = GatedDeltaCache::new_with_cap(
                1,
                self.cfg.conv_kernel_size,
                self.cfg.conv_dim(),
                self.cfg.num_v_heads,
                self.cfg.head_v_dim,
                self.cfg.head_k_dim,
                x.dtype(),
                cache.cap(),
            )?;
            row_cache.adopt_row_from(cache, 0, row as usize)?;
            let row_output = self.forward_on(
                &row_x,
                row_mask.as_ref(),
                row_lens.as_ref().map(<[i32; 1]>::as_slice),
                Some(&mut row_cache),
                target,
                layer_idx,
            )?;
            cache.adopt_row_from(&row_cache, row as usize, 0)?;
            outputs.push(row_output);
        }
        let refs = outputs.iter().collect::<Vec<_>>();
        mlx::ops::shape::concatenate_on(&refs, 0, target).map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_sequence_stable_on(
        &self,
        x: &Array,
        mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        mut cache: Option<&mut GatedDeltaCache>,
        target: StreamOrDevice,
        layer_idx: i32,
    ) -> Result<Array> {
        let shape = x.shape();
        let [batch, sequence, hidden_size] = *<&[i32; 3]>::try_from(shape.as_slice())
            .map_err(|_| anyhow!("sequence-stable GatedDelta requires [B,Q,H]"))?;
        let mut outputs = Vec::with_capacity(sequence as usize);
        for position in 0..sequence {
            let step = mlx::ops::indexing::slice_strided_on(
                x,
                &[0_i32, position, 0][..],
                &[batch, position + 1, hidden_size][..],
                &[1_i32, 1, 1][..],
                target,
            )?;
            let step_lens = per_row_lens.map(|lens| {
                lens.iter()
                    .map(|&len| i32::from(position < len))
                    .collect::<Vec<_>>()
            });
            let derived_mask;
            let step_mask = if let Some(mask) = mask {
                Some(mlx::ops::indexing::slice_strided_on(
                    mask,
                    &[0_i32, position][..],
                    &[batch, position + 1][..],
                    &[1_i32, 1][..],
                    target,
                )?)
            } else if let Some(lens) = step_lens.as_ref() {
                let values = lens.iter().map(|&len| len != 0).collect::<Vec<_>>();
                derived_mask = (&values[..], &[batch, 1_i32][..]).try_into()?;
                Some(derived_mask)
            } else {
                None
            };
            outputs.push(self.forward_on(
                &step,
                step_mask.as_ref(),
                step_lens.as_deref(),
                cache.as_deref_mut(),
                target,
                layer_idx,
            )?);
        }
        let refs = outputs.iter().collect::<Vec<_>>();
        mlx::ops::shape::concatenate_on(&refs, 1, target).map_err(Into::into)
    }
}

fn slice_batch_row_or_broadcast(array: &Array, row: i32, target: StreamOrDevice) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(!dims.is_empty(), "batch-stable slice requires rank > 0");
    if dims[0] == 1 {
        return Ok(array.clone());
    }
    anyhow::ensure!(
        row >= 0 && row < dims[0],
        "batch row {row} outside B={}",
        dims[0]
    );
    let mut starts = vec![0_i32; dims.len()];
    let mut stops = dims.to_vec();
    starts[0] = row;
    stops[0] = row + 1;
    let strides = vec![1_i32; dims.len()];
    mlx::ops::indexing::slice_strided_on(
        array,
        starts.as_slice(),
        stops.as_slice(),
        strides.as_slice(),
        target,
    )
    .map_err(Into::into)
}

fn slice_sequence_prefix_on(array: &Array, length: i32, target: StreamOrDevice) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    if dims.len() < 2 || length < 0 || length > dims[1] {
        return Err(anyhow!(
            "sequence prefix length {length} is invalid for shape {dims:?}"
        ));
    }
    let starts = vec![0_i32; dims.len()];
    let mut stops = dims.to_vec();
    stops[1] = length;
    let strides = vec![1_i32; dims.len()];
    mlx::ops::indexing::slice_strided_on(
        array,
        starts.as_slice(),
        stops.as_slice(),
        strides.as_slice(),
        target,
    )
    .map_err(Into::into)
}

/// Build the `gated_delta_step` MetalKernel (no-mask or masked variant).
///
/// The shader source is identical between variants except for the per-token
/// guard expression (`mask_clause`). MLX's `metal_kernel` machinery auto-injects
/// `<name>_shape` / `<name>_strides` / `<name>_ndim` for input arrays referenced
/// in the source.
///
/// `T` is passed as a 0-dim int32 array, which MLX treats as `device const
/// int32_t& T` — usable directly as an integer in the shader (e.g.
/// `for (int t = 0; t < T; ++t)`).
/// Conv state at each row's accepted offset: `out[b, i, c] =
/// conv_input[b, counts[b] + i, c]` for `i < KEEP`.
fn conv_gather_kernel() -> &'static MetalKernel {
    static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::builder("ironmlx_gated_delta_conv_gather_v1")
            .inputs(&["conv_input", "counts"])
            .outputs(&["conv_out"])
            .source(
                r#"
        const uint c = thread_position_in_grid.x;
        const uint i = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        if (c >= C) return;
        const uint src = uint(counts[b]) + i;
        conv_out[(ulong(b) * KEEP + i) * C + c] = conv_input[(ulong(b) * L + src) * C + c];
        "#,
            )
            .ensure_row_contiguous(true)
            .build()
            .expect("build GDN conv gather kernel")
    })
}

/// M5 profile setting `GDN_LONG_SCAN_MIN_POSITION`: the first token position
/// whose prefill recurrence runs the long-chunk kernel (`None`: never).
fn long_scan_min_position() -> Option<i32> {
    static VALUE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        ironmlx_core::m5_profile::setting(
            ironmlx_core::m5_profile::settings::GDN_LONG_SCAN_MIN_POSITION,
        )
        .and_then(|v| v.parse().ok())
        .filter(|&v: &i32| v > 0)
    })
}

/// M5 profile setting `GDN_COMMIT_KERNEL`.
pub(crate) fn commit_kernel_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::GDN_COMMIT_KERNEL)
    })
}

/// Speculative commit: each row replays only its `counts[b]` accepted steps
/// from the pre-verify state and emits the new state (no outputs). The state
/// arithmetic per step is the recurrent kernel's.
fn commit_kernel() -> &'static MetalKernel {
    static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::builder("ironmlx_gated_delta_commit_v2")
            .inputs(&["k", "v", "g", "beta", "state_in", "counts"])
            .outputs(&["state_out"])
            .source(
                r#"
        auto n = thread_position_in_grid.z;
        const int T = k_shape[1];
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        const int count = counts[b_idx];
        for (int t = 0; t < count; ++t) {
          float kv_mem = 0.0f;
          float kk[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            kk[i] = static_cast<float>(k_[n_per_t * dk_idx + i]);
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * kk[i];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          for (int i = 0; i < n_per_t; ++i) state[i] = state[i] + kk[i] * delta;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = state[i];
        "#,
            )
            .ensure_row_contiguous(true)
            .build()
            .expect("build GDN commit kernel")
    })
}

/// `state` (`[B, Hv, Dv, Dk]`) after the first `count` of `rows`, which name
/// tokens of `[k, v, g, beta]` (`[B, T, ..]`), in the verify's arithmetic.
pub(crate) fn replay_rows_on(
    [k, v, g, beta]: [&Array; 4],
    state: &Array,
    rows: &Array,
    count: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let &[batch, value_heads, value_dim, key_dim] = state.shape().as_slice() else {
        return Err(anyhow!("GatedDelta replay state layout"));
    };
    let counts: Array = (vec![count; batch as usize].as_slice(), [batch]).try_into()?;
    Ok(commit_rows_kernel()
        .dispatch_builder()
        .inputs(&[k, v, g, beta, state, &counts, rows])
        .output_shapes(&[Shape::from((batch, value_heads, value_dim, key_dim))])
        .output_dtypes(&[Dtype::Float32])
        .grid(32, value_dim, batch * value_heads)
        .threadgroup(32, 4, 1)
        .template_int("Dk", key_dim)
        .template_int("Dv", value_dim)
        .template_int("Hk", k.shape().as_slice()[2])
        .template_int("Hv", value_heads)
        .stream(target)
        .dispatch()?
        .take_at(0)?)
}

/// [`commit_kernel`] over the steps `rows[0..count)` of a single-row verify
/// (a tree's accepted path), each step's arithmetic unchanged.
fn commit_rows_kernel() -> &'static MetalKernel {
    static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::builder("ironmlx_gated_delta_commit_rows_v1")
            .inputs(&["k", "v", "g", "beta", "state_in", "counts", "rows"])
            .outputs(&["state_out"])
            .source(
                r#"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        const int T = k_shape[1];
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        const int count = counts[b_idx];
        for (int t = 0; t < count; ++t) {
          const int r = rows[t];
          auto k_ = k + (b_idx * T + r) * Hk * Dk + hk_idx * Dk;
          auto v_ = v + (b_idx * T + r) * Hv * Dv + hv_idx * Dv;
          auto g_ = g + (b_idx * T + r) * Hv;
          auto beta_ = beta + (b_idx * T + r) * Hv;
          float kv_mem = 0.0f;
          float kk[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            kk[i] = static_cast<float>(k_[n_per_t * dk_idx + i]);
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * kk[i];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          for (int i = 0; i < n_per_t; ++i) state[i] = state[i] + kk[i] * delta;
        }
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = state[i];
        "#,
            )
            .ensure_row_contiguous(true)
            .build()
            .expect("build GDN commit rows kernel")
    })
}

pub(crate) fn build_gated_delta_kernel(masked: bool) -> Result<MetalKernel> {
    build_gated_delta_kernel_impl(masked, false, true, Prefixes::None)
}

fn build_gated_delta_no_state_kernel(masked: bool) -> Result<MetalKernel> {
    build_gated_delta_kernel_impl(masked, false, false, Prefixes::None)
}

/// Build a `gated_delta_step` kernel for the first chunk of a stream, where
/// recurrent state is known to be all zeros. This variant intentionally has no
/// `state_in` input: it initializes the per-thread register tile to 0 and still
/// emits the same `state_out` shape as the regular kernel.
pub(crate) fn build_gated_delta_zero_state_kernel(masked: bool) -> Result<MetalKernel> {
    build_gated_delta_kernel_impl(masked, true, true, Prefixes::None)
}

/// Whether the kernel emits the state after every token, and whether a token
/// continues the one before it or the row `parents` names (-1: the input
/// state). A tree emits no token's state; after a pending replay it takes
/// that in first and emits the state its tokens start from.
#[derive(Clone, Copy, PartialEq)]
enum Prefixes {
    None,
    Chain,
    Tree,
    TreeAfter,
}

/// Takes the kept rows of the window before into `state`, as
/// [`commit_rows_kernel`] does, and stores it. `kept` is their count, then
/// the rows.
const REPLAY_PENDING: &str = r#"
        for (int t = 0; t < kept[0]; ++t) {
          const int r = kept[t + 1];
          auto rk = kept_k + (r * Hk + hk_idx) * Dk;
          const float rg = kept_g[r * Hv + hv_idx];
          float kv_mem = 0.0f;
          float kk[n_per_t];
          for (int i = 0; i < n_per_t; ++i) {
            kk[i] = static_cast<float>(rk[n_per_t * dk_idx + i]);
            state[i] = state[i] * rg;
            kv_mem += state[i] * kk[i];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (kept_v[(r * Hv + hv_idx) * Dv + dv_idx] - kv_mem) * kept_beta[r * Hv + hv_idx];
          for (int i = 0; i < n_per_t; ++i) state[i] = state[i] + kk[i] * delta;
        }
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = state[i];
"#;

fn build_gated_delta_kernel_impl(
    masked: bool,
    zero_state: bool,
    emit_state: bool,
    prefixes: Prefixes,
) -> Result<MetalKernel> {
    let all_prefixes = prefixes != Prefixes::None;
    let replay = prefixes == Prefixes::TreeAfter;
    let tree = replay || prefixes == Prefixes::Tree;
    let mask_clause = if masked {
        "mask[b_idx * T + t]"
    } else {
        "true"
    };
    let state_in_ptr = if zero_state {
        ""
    } else {
        "auto i_state = state_in + (n * Dv + dv_idx) * Dk;"
    };
    let state_init = if zero_state {
        "state[i] = 0.0f;"
    } else {
        "state[i] = static_cast<float>(i_state[s_idx]);"
    };
    let state_out_ptr = if emit_state {
        "auto o_state = state_out + (n * Dv + dv_idx) * Dk;"
    } else {
        ""
    };
    let state_store = if emit_state {
        r#"
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }"#
    } else {
        ""
    };
    let src = format!(
        r#"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        {state_in_ptr}
        {state_out_ptr}

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          {state_init}
        }}
        {tree_init}

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {{
          {tree_load}
          if ({mask_clause}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * g_[hv_idx];
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);

            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            // Note: all 32 simdgroup threads write the same zero value here
            // (no `thread_index_in_simdgroup == 0` guard). Matches mlx-lm
            // reference exactly; wasted write bandwidth is acceptable since
            // masked tokens are rare and all writes are identical.
            y[dv_idx] = static_cast<InT>(0);
          }}
          {prefix_store}
          {tree_store}
          // Advance pointers to the next time step.
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }}
        {state_store}
        "#,
        mask_clause = mask_clause,
        tree_init = if tree {
            format!(
                "{}
                float rows[8][n_per_t], base[n_per_t];
                for (int i = 0; i < n_per_t; ++i) base[i] = state[i];",
                if replay { REPLAY_PENDING } else { "" }
            )
        } else {
            String::new()
        },
        tree_load = if tree {
            "const int parent = parents[t];
            for (int i = 0; i < n_per_t; ++i)
              state[i] = parent < 0 ? base[i] : rows[parent][i];"
        } else {
            ""
        },
        tree_store = if tree {
            "for (int i = 0; i < n_per_t; ++i) rows[t][i] = state[i];"
        } else {
            ""
        },
        state_in_ptr = state_in_ptr,
        state_init = state_init,
        state_out_ptr = state_out_ptr,
        state_store = if all_prefixes { "" } else { state_store },
        prefix_store = if all_prefixes && emit_state && !replay {
            format!("{state_store} o_state += Hv * Dv * Dk;")
        } else {
            String::new()
        }
    );

    let name = match (masked, zero_state, emit_state) {
        (false, false, true) => "ironmlx_gated_delta",
        (true, false, true) => "ironmlx_gated_delta_masked",
        (false, false, false) => "ironmlx_gated_delta_no_state",
        (true, false, false) => "ironmlx_gated_delta_no_state_masked",
        (false, true, true) => "ironmlx_gated_delta_zero_state",
        (true, true, true) => "ironmlx_gated_delta_zero_state_masked",
        (_, true, false) => unreachable!("zero-state kernel must emit state"),
    };

    let inputs: &[&str] = match (masked, zero_state) {
        (false, false) if replay => &[
            "q",
            "k",
            "v",
            "g",
            "beta",
            "state_in",
            "T",
            "parents",
            "kept_k",
            "kept_v",
            "kept_g",
            "kept_beta",
            "kept",
        ],
        (false, false) if tree => &["q", "k", "v", "g", "beta", "state_in", "T", "parents"],
        (false, false) => &["q", "k", "v", "g", "beta", "state_in", "T"],
        (true, false) => &["q", "k", "v", "g", "beta", "state_in", "T", "mask"],
        (false, true) => &["q", "k", "v", "g", "beta", "T"],
        (true, true) => &["q", "k", "v", "g", "beta", "T", "mask"],
    };

    let outputs: &[&str] = if emit_state {
        &["y", "state_out"]
    } else {
        &["y"]
    };
    let name = if replay {
        "ironmlx_qwen4_m5_gdn_replay_tree"
    } else if tree {
        "ironmlx_qwen4_m5_gdn_tree"
    } else if all_prefixes {
        "ironmlx_qwen4_m5_gdn_prefixes"
    } else {
        name
    };
    Ok(MetalKernel::builder(name)
        .inputs(inputs)
        .outputs(outputs)
        .source(&src)
        .ensure_row_contiguous(true)
        .atomic_outputs(false)
        .build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::{Array, Dtype, Shape};
    use serial_test::serial;

    /// The long-chunk recurrence agrees with the prefill kernel (another
    /// summation order only) on outputs and final state, with bf16 and f32
    /// q / k staging and a block-tail chunk length.
    #[test]
    #[serial(mlx_metal)]
    fn long_scan_matches_prefill_kernel() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = 77_i32;
        let fill = |shape: &[i32], scale: f32, seed: i32, dtype: Dtype| -> Result<Array> {
            let n: i32 = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    (((i64::from(i) + i64::from(seed)) * 7919 % 211) as f32 / 211.0 - 0.5) * scale
                })
                .collect();
            Ok(mlx::ops::cast::astype(
                &Array::try_from((v.as_slice(), shape))?,
                dtype,
            )?)
        };
        let v = fill(&[1, t, 32, 128], 1.0, 3, Dtype::Bfloat16)?;
        let g = &fill(&[1, t, 32], 0.02, 4, Dtype::Float32)? + 0.98_f32;
        let beta = fill(&[1, t, 32], 0.5, 5, Dtype::Float32)?;
        let state = fill(&[1, 32, 128, 128], 0.02, 6, Dtype::Float32)?;
        let t_arr: Array = (&[t][..], ()).try_into()?;
        let kernel = build_gated_delta_kernel(false)?;
        for dtype in [Dtype::Bfloat16, Dtype::Float32] {
            let q = fill(&[1, t, 16, 128], 0.1, 1, dtype)?;
            let k = fill(&[1, t, 16, 128], 0.1, 2, dtype)?;
            let mut reference = kernel
                .dispatch_builder()
                .inputs(&[&q, &k, &v, &g, &beta, &state, &t_arr])
                .output_shapes(&[
                    Shape::from(vec![1, t, 32, 128]),
                    Shape::from(vec![1, 32, 128, 128]),
                ])
                .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
                .grid(32, 128, 32)
                .threadgroup(32, 4, 1)
                .template_int("Dk", 128)
                .template_int("Dv", 128)
                .template_int("Hk", 16)
                .template_int("Hv", 32)
                .template_dtype("InT", Dtype::Bfloat16)
                .template_dtype("StT", Dtype::Float32)
                .dispatch()?;
            let (ry, rs) = (reference.take_at(0)?, reference.take_at(0)?);
            let (sy, ss) = super::super::gdn_scan::scan_on(
                &q,
                &k,
                &v,
                &g,
                &beta,
                &state,
                16,
                32,
                128,
                128,
                StreamOrDevice::default(),
            )?;
            let max_diff = |a: &Array, b: &Array| -> Result<(f32, f32)> {
                let a = mlx::ops::cast::astype(a, Dtype::Float32)?.to_vec::<f32>()?;
                let b = mlx::ops::cast::astype(b, Dtype::Float32)?.to_vec::<f32>()?;
                let diff = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max);
                Ok((diff, a.iter().map(|x| x.abs()).fold(0.0, f32::max)))
            };
            let (y_diff, y_max) = max_diff(&ry, &sy)?;
            let (s_diff, s_max) = max_diff(&rs, &ss)?;
            // y rounds to bf16 (half an ulp at its largest values); the
            // state differs by f32 summation order only.
            assert!(
                y_diff <= y_max / 128.0,
                "{dtype:?}: y differs by {y_diff} (max {y_max})"
            );
            assert!(
                s_diff <= s_max * 1e-5,
                "{dtype:?}: state differs by {s_diff} (max {s_max})"
            );
        }
        Ok(())
    }

    fn small_gdn_components() -> GatedDeltaNet {
        // Synthetic small model:
        // hidden=32, num_v_heads=4, num_k_heads=2, head_k_dim=32, head_v_dim=8,
        // conv_kernel=4, eps=1e-6
        // NOTE: head_k_dim must be >= 32 so n_per_t = Dk/32 >= 1 (Metal C++ forbids
        // zero-length arrays). Using head_k_dim=32, head_v_dim=8.
        let cfg = GatedDeltaNetConfig {
            hidden_size: 32,
            num_v_heads: 4,
            num_k_heads: 2,
            head_k_dim: 32,
            head_v_dim: 8,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
        };
        // key_dim = 2*32 = 64; value_dim = 4*8 = 32
        // qkv proj output = key_dim*2 + value_dim = 64+64+32 = 160
        // conv_dim = key_dim*2 + value_dim = 160
        // out_proj input = value_dim = 32
        let conv_dim = cfg.conv_dim(); // 160
        let value_dim = cfg.value_dim(); // 32

        let qkv_w = Array::zeros((conv_dim, 32), Dtype::Float32).unwrap();
        let z_w = Array::zeros((value_dim, 32), Dtype::Float32).unwrap();
        let b_w = Array::zeros((cfg.num_v_heads, 32), Dtype::Float32).unwrap();
        let a_w = Array::zeros((cfg.num_v_heads, 32), Dtype::Float32).unwrap();
        let conv_w = Array::zeros((conv_dim, cfg.conv_kernel_size, 1), Dtype::Float32).unwrap();
        let norm_w = mlx::ops::constructors::ones((cfg.head_v_dim,), Dtype::Float32).unwrap();
        let out_w = Array::zeros((32_i32, value_dim), Dtype::Float32).unwrap();
        let a_log = Array::zeros((cfg.num_v_heads,), Dtype::Float32).unwrap();
        let dt_bias = mlx::ops::constructors::ones((cfg.num_v_heads,), Dtype::Float32).unwrap();

        GatedDeltaNet::from_components(
            crate::nn::Linear::new_fp(qkv_w, None),
            crate::nn::Linear::new_fp(z_w, None),
            crate::nn::Linear::new_fp(b_w, None),
            crate::nn::Linear::new_fp(a_w, None),
            crate::nn::Conv1d::new(
                conv_w,
                None,
                crate::nn::Conv1dConfig {
                    in_channels: conv_dim,
                    out_channels: conv_dim,
                    kernel_size: cfg.conv_kernel_size,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: conv_dim, // depthwise
                },
            ),
            crate::nn::RmsNormGated::new(norm_w, cfg.rms_norm_eps),
            crate::nn::Linear::new_fp(out_w, None),
            a_log,
            dt_bias,
            cfg,
        )
    }

    fn small_nonzero_gdn_components() -> GatedDeltaNet {
        let cfg = GatedDeltaNetConfig {
            hidden_size: 32,
            num_v_heads: 4,
            num_k_heads: 2,
            head_k_dim: 32,
            head_v_dim: 8,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
        };
        let matrix = |rows: i32, columns: i32, value: f32| {
            let values = vec![value; usize::try_from(rows * columns).unwrap()];
            (values.as_slice(), &[rows, columns][..])
                .try_into()
                .unwrap()
        };
        let conv = |channels: i32, kernel: i32, value: f32| {
            let values = vec![value; usize::try_from(channels * kernel).unwrap()];
            (values.as_slice(), &[channels, kernel, 1_i32][..])
                .try_into()
                .unwrap()
        };
        let conv_dim = cfg.conv_dim();
        let value_dim = cfg.value_dim();
        GatedDeltaNet::from_components(
            crate::nn::Linear::new_fp(matrix(conv_dim, 32, 0.01), None),
            crate::nn::Linear::new_fp(matrix(value_dim, 32, 0.02), None),
            crate::nn::Linear::new_fp(matrix(cfg.num_v_heads, 32, 0.01), None),
            crate::nn::Linear::new_fp(matrix(cfg.num_v_heads, 32, 0.015), None),
            crate::nn::Conv1d::new(
                conv(conv_dim, cfg.conv_kernel_size, 0.025),
                None,
                crate::nn::Conv1dConfig {
                    in_channels: conv_dim,
                    out_channels: conv_dim,
                    kernel_size: cfg.conv_kernel_size,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: conv_dim,
                },
            ),
            crate::nn::RmsNormGated::new(
                mlx::ops::constructors::ones((cfg.head_v_dim,), Dtype::Float32).unwrap(),
                cfg.rms_norm_eps,
            ),
            crate::nn::Linear::new_fp(matrix(32, value_dim, 0.01), None),
            Array::zeros((cfg.num_v_heads,), Dtype::Float32).unwrap(),
            mlx::ops::constructors::ones((cfg.num_v_heads,), Dtype::Float32).unwrap(),
            cfg,
        )
    }

    #[test]
    #[serial(mlx_metal)]
    fn gdn_construction_carries_config() {
        let gdn = small_gdn_components();
        let cfg = gdn.config();
        assert_eq!(cfg.num_v_heads, 4);
        assert_eq!(cfg.num_k_heads, 2);
        assert_eq!(cfg.conv_kernel_size, 4);
    }

    #[test]
    #[serial(mlx_metal)]
    fn dflash2_fused_ba_matches_separate_product_stable_projections() {
        let input_width = 64_i32;
        let output_width = 32_i32;
        let group_size = 32_i32;
        let make_linear = |offset: i32| {
            let values = (0..output_width * input_width)
                .map(|index| (((index + offset) % 37) as f32 - 18.0) * 0.01)
                .collect::<Vec<_>>();
            let weight: Array = (values.as_slice(), &[output_width, input_width][..])
                .try_into()
                .expect("weight");
            let quantized =
                mlx::quantization::quantize(&weight, Some(group_size), Some(4), "affine", None)
                    .expect("quantize");
            Linear::new_quant(
                quantized[0].clone(),
                quantized[1].clone(),
                Some(quantized[2].clone()),
                None,
                group_size,
                4,
            )
        };
        let b = make_linear(0);
        let a = make_linear(11);
        let fused =
            Linear::fuse_quantized_outputs(&[&b, &a], "DFlash2 test fused GDN b/a").expect("fuse");
        let input_values = (0..4 * input_width)
            .map(|index| ((index % 29) as f32 - 14.0) * 0.02)
            .collect::<Vec<_>>();
        let input: Array = (input_values.as_slice(), &[1_i32, 4, input_width][..])
            .try_into()
            .expect("input");

        let separate = {
            let _stable = crate::nn::position_stable_qmm::scope();
            let b = b.forward(&input).expect("b");
            let a = a.forward(&input).expect("a");
            mlx::ops::shape::concatenate(&[&b, &a], -1).expect("concatenate")
        };
        let fused = {
            let _stable = crate::nn::position_stable_qmm::scope();
            fused.forward(&input).expect("fused forward")
        };
        let separate = mlx::ops::cast::astype(&separate, Dtype::Float32)
            .expect("cast separate")
            .to_vec::<f32>()
            .expect("materialize separate");
        let fused = mlx::ops::cast::astype(&fused, Dtype::Float32)
            .expect("cast fused")
            .to_vec::<f32>()
            .expect("materialize fused");
        assert_eq!(fused, separate);
    }

    #[test]
    #[serial(mlx_metal)]
    fn gdn_forward_shape_dtype_no_cache() {
        let gdn = small_gdn_components();
        // x: [B=1, S=4, hidden=32] — note: small zeros so the SSM dispatch
        // succeeds even with our trivial weights.
        let x = Array::zeros((1_i32, 4, 32), Dtype::Float32).unwrap();
        let out = gdn.forward(&x, None, None).expect("forward no cache");
        // out_proj maps value_dim=32 -> 32
        assert_eq!(out.shape().as_slice(), &[1, 4, 32]);
        // dtype may be promoted to fp32 by rms_norm path; just verify finite
        let v: Vec<f32> = mlx::ops::cast::astype(&out, Dtype::Float32)
            .unwrap()
            .to_vec()
            .unwrap();
        assert!(v.iter().all(|x| x.is_finite()), "non-finite output");
    }

    #[test]
    #[serial(mlx_metal)]
    fn gdn_forward_with_cache_advances_offset() {
        let gdn = small_gdn_components();
        let cfg = gdn.config();
        let mut cache = GatedDeltaCache::new_with_cap(
            1, // B
            cfg.conv_kernel_size,
            cfg.conv_dim(),
            cfg.num_v_heads,
            cfg.head_v_dim,
            cfg.head_k_dim,
            Dtype::Float32,
            16, // cap
        )
        .expect("cache");
        let x = Array::zeros((1_i32, 4, 32), Dtype::Float32).unwrap();
        let _out = gdn
            .forward(&x, None, Some(&mut cache))
            .expect("forward with cache");
        assert_eq!(cache.offsets(), &[4]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn captured_b2_q2_and_exact_b4_q2_restore_hidden_and_cache_bitwise() {
        let gdn = small_nonzero_gdn_components();
        let cfg = gdn.config();
        for batch in [2_i32, 4] {
            let sequence = 2_i32;
            let new_cache = || {
                GatedDeltaCache::new_with_cap(
                    batch,
                    cfg.conv_kernel_size,
                    cfg.conv_dim(),
                    cfg.num_v_heads,
                    cfg.head_v_dim,
                    cfg.head_k_dim,
                    Dtype::Float32,
                    16,
                )
                .expect("cache")
            };
            let values = (0..batch * sequence * 32)
                .map(|index| ((index % 23) as f32 - 11.0) * 0.01)
                .collect::<Vec<_>>();
            let input: Array = (values.as_slice(), &[batch, sequence, 32][..])
                .try_into()
                .expect("input");
            let accepted_lens = (0..batch)
                .map(|row| 1 + row as usize % sequence as usize)
                .collect::<Vec<_>>();
            let verify_lens = vec![sequence; batch as usize];

            let mut restored = new_cache();
            restored
                .begin_speculative_prefix_capture()
                .expect("begin capture");
            let exact_b4_scope =
                (batch == 4).then(crate::nn::position_stable_qmm::exact_affine8_b4_q2_scope);
            let restored_output = gdn
                .forward_on(
                    &input,
                    None,
                    Some(&verify_lens),
                    Some(&mut restored),
                    StreamOrDevice::default(),
                    0,
                )
                .expect("captured verify");
            drop(exact_b4_scope);

            let mut full_expected = new_cache();
            let full_expected_output = gdn
                .forward_on(
                    &input,
                    None,
                    Some(&verify_lens),
                    Some(&mut full_expected),
                    StreamOrDevice::default(),
                    0,
                )
                .expect("ordinary B4/Q1-equivalent hidden");
            assert_eq!(
                restored_output.to_vec::<f32>().unwrap(),
                full_expected_output.to_vec::<f32>().unwrap(),
                "verify hidden batch={batch}"
            );
            gdn.restore_speculative_prefix_rows_on(
                &mut restored,
                &accepted_lens,
                StreamOrDevice::default(),
            )
            .expect("restore accepted prefixes");

            let mut expected = new_cache();
            let mask_values = accepted_lens
                .iter()
                .flat_map(|&accepted| {
                    (0..sequence as usize).map(move |position| position < accepted)
                })
                .collect::<Vec<_>>();
            let mask: Array = (mask_values.as_slice(), &[batch, sequence][..])
                .try_into()
                .expect("mask");
            let expected_lens = accepted_lens
                .iter()
                .map(|&accepted| i32::try_from(accepted).unwrap())
                .collect::<Vec<_>>();
            gdn.forward_on(
                &input,
                Some(&mask),
                Some(&expected_lens),
                Some(&mut expected),
                StreamOrDevice::default(),
                0,
            )
            .expect("masked accepted prefixes");

            assert_eq!(restored.offsets(), expected.offsets(), "batch={batch}");
            assert_eq!(
                restored.conv_state().to_vec::<f32>().unwrap(),
                expected.conv_state().to_vec::<f32>().unwrap(),
                "batch={batch}"
            );
            assert_eq!(
                restored.recurrent_state().to_vec::<f32>().unwrap(),
                expected.recurrent_state().to_vec::<f32>().unwrap(),
                "batch={batch}"
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn captured_b2_q2_restores_only_participating_row_bitwise() {
        let gdn = small_nonzero_gdn_components();
        let cfg = gdn.config();
        let new_cache = || {
            GatedDeltaCache::new_with_cap(
                2,
                cfg.conv_kernel_size,
                cfg.conv_dim(),
                cfg.num_v_heads,
                cfg.head_v_dim,
                cfg.head_k_dim,
                Dtype::Float32,
                16,
            )
            .expect("cache")
        };
        let values = (0..2 * 2 * 32)
            .map(|index| ((index % 23) as f32 - 11.0) * 0.01)
            .collect::<Vec<_>>();
        let input: Array = (values.as_slice(), &[2_i32, 2, 32][..])
            .try_into()
            .expect("input");
        let verify_mask: Array = (&[true, true, false, false][..], &[2_i32, 2][..])
            .try_into()
            .expect("verify mask");

        let mut restored = new_cache();
        restored
            .begin_speculative_prefix_capture()
            .expect("begin capture");
        gdn.forward_on(
            &input,
            Some(&verify_mask),
            Some(&[2_i32, 0]),
            Some(&mut restored),
            StreamOrDevice::default(),
            0,
        )
        .expect("captured partial-row verify");
        gdn.restore_speculative_prefix_rows_on(
            &mut restored,
            &[1_usize, 0],
            StreamOrDevice::default(),
        )
        .expect("restore participating row");

        let expected_mask: Array = (&[true, false, false, false][..], &[2_i32, 2][..])
            .try_into()
            .expect("expected mask");
        let mut expected = new_cache();
        gdn.forward_on(
            &input,
            Some(&expected_mask),
            Some(&[1_i32, 0]),
            Some(&mut expected),
            StreamOrDevice::default(),
            0,
        )
        .expect("expected partial-row prefix");

        assert_eq!(restored.offsets(), expected.offsets());
        assert_eq!(restored.offsets(), &[1, 0]);
        assert_eq!(
            restored.conv_state().to_vec::<f32>().unwrap(),
            expected.conv_state().to_vec::<f32>().unwrap()
        );
        assert_eq!(
            restored.recurrent_state().to_vec::<f32>().unwrap(),
            expected.recurrent_state().to_vec::<f32>().unwrap()
        );
    }

    #[test]
    #[serial(mlx_metal)]
    fn gated_delta_step_kernel_links() {
        // Dk must be >= 32 so that n_per_t = Dk/32 >= 1 (Metal C++ forbids
        // zero-length arrays). Use Dk=32, Dv=8, Hk=Hv=1, B=1, T=1.
        let kernel = build_gated_delta_kernel(false).expect("build kernel");

        let q = Array::zeros((1_i32, 1, 1, 32), Dtype::Bfloat16).unwrap();
        let k = Array::zeros((1_i32, 1, 1, 32), Dtype::Bfloat16).unwrap();
        let v = Array::zeros((1_i32, 1, 1, 8), Dtype::Bfloat16).unwrap();
        let g = Array::zeros((1_i32, 1, 1), Dtype::Float32).unwrap();
        let beta = Array::zeros((1_i32, 1, 1), Dtype::Float32).unwrap();
        let state_in = Array::zeros((1_i32, 1, 8, 32), Dtype::Float32).unwrap();
        let t_arr: Array = (&[1_i32][..], ()).try_into().unwrap();

        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&[&q, &k, &v, &g, &beta, &state_in, &t_arr])
            .output_shapes(&[
                Shape::from(vec![1, 1, 1, 8]),
                Shape::from(vec![1, 1, 8, 32]),
            ])
            .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
            .grid(32, 8, 1)
            .threadgroup(32, 4, 1)
            .template_int("Dk", 32)
            .template_int("Dv", 8)
            .template_int("Hk", 1)
            .template_int("Hv", 1)
            .template_dtype("InT", Dtype::Bfloat16)
            .template_dtype("StT", Dtype::Float32)
            .dispatch()
            .expect("dispatch");

        let _y = outputs.take_at(0).expect("y");
        let _state = outputs.take_at(0).expect("state");
    }

    fn assert_zero_state_kernel_matches_regular(masked: bool) {
        let regular = build_gated_delta_kernel(masked).expect("regular kernel");
        let zero_state = build_gated_delta_zero_state_kernel(masked).expect("zero-state kernel");

        let q_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.001 + 0.01).collect();
        let k_data: Vec<f32> = (0..64).map(|i| (i as f32) * -0.0007 + 0.02).collect();
        let v_data: Vec<f32> = (0..16).map(|i| (i as f32) * 0.003 + 0.1).collect();
        let g_data = [0.7_f32, 0.5];
        let beta_data = [0.25_f32, 0.4];

        let q: Array = (q_data.as_slice(), (1_i32, 2, 1, 32)).try_into().unwrap();
        let k: Array = (k_data.as_slice(), (1_i32, 2, 1, 32)).try_into().unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 2, 1, 8)).try_into().unwrap();
        let g: Array = (g_data.as_slice(), (1_i32, 2, 1)).try_into().unwrap();
        let beta: Array = (beta_data.as_slice(), (1_i32, 2, 1)).try_into().unwrap();
        let state_in = Array::zeros((1_i32, 1, 8, 32), Dtype::Float32).unwrap();
        let t_arr: Array = (&[2_i32][..], ()).try_into().unwrap();
        let mask: Option<Array> = masked.then(|| {
            let mask_data = [true, false];
            (mask_data.as_slice(), (2_i32,)).try_into().unwrap()
        });

        let y_shape = Shape::from(vec![1, 2, 1, 8]);
        let state_shape = Shape::from(vec![1, 1, 8, 32]);
        let output_shapes = [y_shape.clone(), state_shape.clone()];
        let output_dtypes = [Dtype::Float32, Dtype::Float32];

        let mut regular_inputs: Vec<&Array> = vec![&q, &k, &v, &g, &beta, &state_in, &t_arr];
        if let Some(mask) = mask.as_ref() {
            regular_inputs.push(mask);
        }
        let mut regular_out = regular
            .dispatch_builder()
            .inputs(&regular_inputs)
            .output_shapes(&output_shapes)
            .output_dtypes(&output_dtypes)
            .grid(32, 8, 1)
            .threadgroup(32, 4, 1)
            .template_int("Dk", 32)
            .template_int("Dv", 8)
            .template_int("Hk", 1)
            .template_int("Hv", 1)
            .template_dtype("InT", Dtype::Float32)
            .template_dtype("StT", Dtype::Float32)
            .dispatch()
            .expect("dispatch regular");

        let mut zero_inputs: Vec<&Array> = vec![&q, &k, &v, &g, &beta, &t_arr];
        if let Some(mask) = mask.as_ref() {
            zero_inputs.push(mask);
        }
        let mut zero_out = zero_state
            .dispatch_builder()
            .inputs(&zero_inputs)
            .output_shapes(&[y_shape, state_shape])
            .output_dtypes(&output_dtypes)
            .grid(32, 8, 1)
            .threadgroup(32, 4, 1)
            .template_int("Dk", 32)
            .template_int("Dv", 8)
            .template_int("Hk", 1)
            .template_int("Hv", 1)
            .template_dtype("InT", Dtype::Float32)
            .template_dtype("StT", Dtype::Float32)
            .dispatch()
            .expect("dispatch zero-state");

        let regular_y = regular_out.take_at(0).expect("regular y");
        let regular_state = regular_out.take_at(0).expect("regular state");
        let zero_y = zero_out.take_at(0).expect("zero y");
        let zero_state_out = zero_out.take_at(0).expect("zero state");

        let regular_y_vec: Vec<f32> = regular_y.to_vec().unwrap();
        let zero_y_vec: Vec<f32> = zero_y.to_vec().unwrap();
        let regular_state_vec: Vec<f32> = regular_state.to_vec().unwrap();
        let zero_state_vec: Vec<f32> = zero_state_out.to_vec().unwrap();

        for (actual, expected) in zero_y_vec.iter().zip(regular_y_vec.iter()) {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "zero-state y diverged: actual={actual} expected={expected}"
            );
        }
        for (actual, expected) in zero_state_vec.iter().zip(regular_state_vec.iter()) {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "zero-state recurrent state diverged: actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn gated_delta_zero_state_kernel_matches_explicit_zero_state() {
        assert_zero_state_kernel_matches_regular(false);
    }

    #[test]
    #[serial(mlx_metal)]
    fn gated_delta_zero_state_masked_kernel_matches_explicit_zero_state() {
        assert_zero_state_kernel_matches_regular(true);
    }

    #[test]
    #[serial(mlx_metal)]
    fn gated_delta_step_masked_zero_path() {
        // mask=0 everywhere: output should be 0, state unchanged.
        // Use non-zero state_in to verify state isn't accidentally modified.
        // Dk=32 (minimum) so n_per_t = 32/32 = 1 (Metal C++ forbids zero-length arrays).
        let kernel = build_gated_delta_kernel(true).expect("build masked kernel");

        // Initial state has values [1.0; 8*32] (Hv=1, Dv=8, Dk=32).
        let init_state_data: Vec<f32> = (0..256).map(|_| 1.0_f32).collect();
        let state_in: Array = (init_state_data.as_slice(), (1_i32, 1, 8, 32))
            .try_into()
            .unwrap();

        let q = Array::zeros((1_i32, 1, 1, 32), Dtype::Bfloat16).unwrap();
        let k = Array::zeros((1_i32, 1, 1, 32), Dtype::Bfloat16).unwrap();
        let v = Array::zeros((1_i32, 1, 1, 8), Dtype::Bfloat16).unwrap();
        let g = Array::zeros((1_i32, 1, 1), Dtype::Float32).unwrap();
        let beta = Array::zeros((1_i32, 1, 1), Dtype::Float32).unwrap();
        let t_arr: Array = (&[1_i32][..], ()).try_into().unwrap();
        // mask: [B*T] = [1*1 = 1] all-zero (masked out)
        let mask = Array::zeros((1_i32,), Dtype::Bool).unwrap();

        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&[&q, &k, &v, &g, &beta, &state_in, &t_arr, &mask])
            .output_shapes(&[
                Shape::from(vec![1, 1, 1, 8]),
                Shape::from(vec![1, 1, 8, 32]),
            ])
            .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
            .grid(32, 8, 1)
            .threadgroup(32, 4, 1)
            .template_int("Dk", 32)
            .template_int("Dv", 8)
            .template_int("Hk", 1)
            .template_int("Hv", 1)
            .template_dtype("InT", Dtype::Bfloat16)
            .template_dtype("StT", Dtype::Float32)
            .dispatch()
            .expect("dispatch masked");

        let y = outputs.take_at(0).expect("y");
        let state_out = outputs.take_at(0).expect("state_out");

        // y must be all-zero (else branch sets `y[dv_idx] = 0`).
        let y_f32 = mlx::ops::cast::astype(&y, Dtype::Float32).unwrap();
        let yv: Vec<f32> = y_f32.to_vec().unwrap();
        assert!(
            yv.iter().all(|x| x.abs() < 1e-6),
            "masked output not zero: {:?}",
            yv
        );

        // state_out must equal state_in (no update under mask=0 — kernel writes
        // back the unchanged register-cached state at the end).
        let sv: Vec<f32> = state_out.to_vec().unwrap();
        assert!(
            sv.iter().all(|x| (x - 1.0).abs() < 1e-6),
            "state changed under mask=0: {:?}",
            sv
        );
    }
}
