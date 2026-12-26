//! Top-level Qwen3.5 model: text model + (tied or explicit) lm_head + heterogeneous cache.

use anyhow::{anyhow, Context};
use mlx::{Array, Dtype, StreamOrDevice};

use crate::core::cache::layer::LayerCache;
use crate::core::cache::{GatedDeltaCache, KVCache, MtpCache};
use crate::core::vision::{
    estimate_transformer_vision_prefill_tensor_bytes, DenseVlMethods, VisionPrefillMemoryProfile,
};
use crate::core::Loader;
use crate::models::vision::{VisionNumerics, VisionSlot};
use crate::nn::{AttnKind, Linear, Mtp, MtpStepOutput};
use crate::Result;

use super::config::Qwen35Config;
use super::text_model::Qwen35TextModel;

/// Minimum K/V cache cap that `make_cache` allocates regardless of the
/// caller-requested cap. Empirically (B1-p2.3f T4), `KVCache::with_step(cap)`
/// with `cap < ~256` makes the bf16 attention forward run ~100-300× slower
/// on Apple Silicon (a 4B decode step grows from ~50 ms to ~10 s). The
/// most likely cause is MLX's Metal kernel tile picker missing its
/// preferred power-of-two tile for tight K/V buffer widths.
///
/// 256 is the natural floor: matches `KVCache`'s default `step`, aligns
/// with common GPU block sizes, and costs only a few MB across 32
/// 4B-bf16 layers. Larger caps (long prompts) pass through unchanged.
///
/// Applied silently inside `make_cache` so every caller (Scheduler main
/// cache, Scheduler admit_mid temp cache, GenerationStream cache, test
/// fixtures) is protected. The raise does NOT shrink user-set
/// `--max-cache-cap`: cap_max is enforced at admit time on the
/// **request size** (`prompt_len + max_new_tokens`); a request cleared
/// by the admit gate may still be backed by a slightly oversized K/V
/// buffer.
pub const MIN_KV_CACHE_CAP_FOR_GPU_PERF: i32 = 256;

/// Top-level Qwen3.5 dense model: hybrid 32-layer text core + tied/untied lm_head.
///
/// `vision` is loaded when the model was loaded via [`Loader::open_multimodal`]
/// AND the config contains a `vision_config` block, and deferred to first use when the
/// serving path dropped its tensors. Text-only inference is unaffected without it.
pub struct Qwen35Model {
    ane_context: std::sync::Arc<crate::nn::ane_ffn::DenseContext>,
    text: Qwen35TextModel,
    exact_batched_verify_profile: super::speculative::ExactBatchedVerifyProfile,
    /// Exact storage bytes retained by the sanitized production loader.
    /// Composition-only constructors fall back to the architecture estimate.
    loaded_weight_bytes: Option<usize>,
    /// `Some` when `!tie_word_embeddings`. `None` reuses `text.embed_tokens` for output projection.
    lm_head: Option<Linear>,
    /// Vision encoder: loaded for VL models opened with `open_multimodal`,
    /// deferred when the serving path dropped its tensors, absent for text-only.
    vision: VisionSlot,
}

/// Slice per-row last hidden states from `hidden [B, S, H]`.
///
/// For row `i`, extracts `hidden[i, last_positions[i], :]` then stacks
/// to `[B, 1, H]`. Used by [`Qwen35Model::batched_prefill`] to project
/// per-row last-token logits when prompts have different lengths under
/// right-padding.
///
/// # Errors
/// - `last_positions.len() != B`
/// - `last_positions[i] < 0 || last_positions[i] >= S` for any `i`
// Note: MiniCpmV46Model (minicpmv4_6/model.rs) copies this — keep the two in sync when fixing bugs here.
fn per_row_slice_last(
    hidden: &Array,
    last_positions: &[i32],
    target: impl Into<StreamOrDevice>,
) -> Result<Array> {
    let target = target.into();
    let dims_borrow = hidden.shape();
    let dims = dims_borrow.as_slice();
    let (b, s, h) = (dims[0], dims[1], dims[2]);
    if last_positions.len() as i32 != b {
        return Err(anyhow!(
            "per_row_slice_last: last_positions.len()={} != batch={}",
            last_positions.len(),
            b
        ));
    }
    for (i, &pos) in last_positions.iter().enumerate() {
        if pos < 0 || pos >= s {
            return Err(anyhow!(
                "per_row_slice_last: last_positions[{i}]={pos} out of [0, {s})"
            ));
        }
    }
    // Per-row slice: row i takes hidden[i, positions[i], :] → [1, 1, H].
    // Concatenate along axis 0 to build [B, 1, H].
    let mut rows: Vec<Array> = Vec::with_capacity(b as usize);
    for (i, &pos) in last_positions.iter().enumerate() {
        let row = mlx::ops::indexing::slice_strided_on(
            hidden,
            &[i as i32, pos, 0][..],
            &[i as i32 + 1, pos + 1, h][..],
            &[1_i32, 1, 1][..],
            target,
        )?;
        rows.push(row);
    }
    let row_refs: Vec<&Array> = rows.iter().collect();
    Ok(mlx::ops::shape::concatenate_on(&row_refs[..], 0, target)?)
}

impl Qwen35Model {
    /// Production constructor. Calls [`Qwen35Config::from_loader`] then
    /// [`Qwen35TextModel::from_loader`]; loads `lm_head` only when not tied.
    pub fn from_loader(loader: &Loader) -> Result<Self> {
        let cfg = Qwen35Config::from_loader(loader)
            .context("parsing Qwen35Config from loader.config_raw_value")?;
        Self::from_loader_with_config_impl(loader, cfg)
    }

    pub fn from_loader_dflash2(loader: &mut Loader) -> Result<Self> {
        let loaded_weight_bytes = loader.loaded_tensor_bytes();
        let cfg = Qwen35Config::from_loader(loader)
            .context("parsing Qwen35Config from loader.config_raw_value")?;
        let exact_batched_verify_profile = super::speculative::dense_exact_batched_verify_profile(
            loader.quant_meta(),
            loader
                .config_raw_value()
                .pointer("/text_config/dtype")
                .and_then(serde_json::Value::as_str),
        );
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(Linear::from_loader(loader, "lm_head")?)
        };
        let vision =
            VisionSlot::from_loader(loader, cfg.vision_config.as_ref(), VisionNumerics::Default)?;
        let text = Qwen35TextModel::from_loader_dflash2(loader, cfg)?;
        let mut model = Self {
            ane_context: crate::nn::ane_ffn::context(),
            text,
            exact_batched_verify_profile,
            loaded_weight_bytes: Some(loaded_weight_bytes),
            lm_head,
            vision,
        };
        if crate::nn::shared_weight_layout::requested() {
            model.enable_shared_weight_layout()?;
            // The serving loader outlives construction. Drop its references
            // to the unfused projections now owned by single-layout stores
            // (fused sources were already released during construction).
            let mut released = vec!["lm_head".to_owned()];
            for i in 0..model.config().num_hidden_layers {
                let prefix = format!("model.layers.{i}");
                released.push(format!("{prefix}.mlp.down_proj"));
                released.push(match model.config().layer_kind(i) {
                    crate::nn::decoder_layer::AttnKind::Full => {
                        format!("{prefix}.self_attn.o_proj")
                    }
                    crate::nn::decoder_layer::AttnKind::Linear => {
                        format!("{prefix}.linear_attn.out_proj")
                    }
                });
            }
            loader.release_projection_prefixes(&released);
            mlx::clear_cache();
        }
        if crate::nn::m5_affine4::precompile_requested() {
            model.precompile_m5_affine4()?;
        }
        Ok(model)
    }

    /// Experimental, default off (`IRONMLX_EXPERIMENTAL_M5_PRECOMPILE=1`):
    /// before the server is ready, evaluate every M5 affine4 kernel variant
    /// this model's DFlash2 lane can reach, so the Metal library compile and
    /// pipeline creation do not land in the first request that needs them.
    /// Reachable keys are (N, K, tmr, edge) of each projection that takes the
    /// route: decoder projections see 1..=128 rows (prefill chunks up to 128
    /// rows and verify windows), the lm_head sees at most 16 rows (the last
    /// position, or one DFlash2 verify window). Throwaway constant activations,
    /// no request cache, no extra weight copy (a shared store switches to the
    /// tiled layout exactly as the first M5 request would).
    /// Diagnostic-only (tree batching feasibility): time every activation
    /// projection of the text model plus `lm_head` at `rows` input rows inside
    /// the M5 affine4 route scope (one evaluation per pass, median of `iters`
    /// passes after two warmups), and check that each 16-row block of a wider
    /// input gives the same bits as that block alone. Not used by serving.
    #[doc(hidden)]
    pub fn diagnostic_projection_bench(
        &self,
        rows: &[i32],
        iters: usize,
    ) -> Result<serde_json::Value> {
        use crate::nn::m5_affine4;
        let target = mlx::StreamOrDevice::default();
        let _route = m5_affine4::scope();
        let key = mlx::random::key(20261005)?;
        let sites: Vec<(&str, &Linear)> = self
            .text
            .activation_projections()
            .into_iter()
            .map(|l| ("decoder", l))
            .chain(self.lm_head.iter().map(|l| ("lm_head", l)))
            .collect();
        let input = |m: i32, k: i32| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(&[1, m, k][..])
                .dtype(mlx::Dtype::Bfloat16)
                .key(&key)
                .sample()?)
        };
        let mut timing = Vec::new();
        for &m in rows {
            let mut inputs = std::collections::HashMap::new();
            for (_, l) in &sites {
                let k = l.in_features() as i32;
                if let std::collections::hash_map::Entry::Vacant(e) = inputs.entry(k) {
                    let x = input(m, k)?;
                    mlx::transforms::eval(&[&x])?;
                    e.insert(x);
                }
            }
            let pass = |which: &str| -> Result<u64> {
                let outs = sites
                    .iter()
                    .filter(|(kind, _)| which == "all" || *kind == which)
                    .map(|(_, l)| l.forward_on(&inputs[&(l.in_features() as i32)], target))
                    .collect::<Result<Vec<_>>>()?;
                mlx::transforms::synchronize()?;
                let started = std::time::Instant::now();
                mlx::transforms::eval(&outs.iter().collect::<Vec<_>>())?;
                Ok(started.elapsed().as_micros() as u64)
            };
            let mut result = serde_json::Map::new();
            for which in ["decoder", "lm_head"] {
                for _ in 0..2 {
                    pass(which)?;
                }
                let mut samples = (0..iters)
                    .map(|_| pass(which))
                    .collect::<Result<Vec<_>>>()?;
                samples.sort_unstable();
                result.insert(
                    which.to_string(),
                    serde_json::json!({"median_us": samples[samples.len() / 2], "min_us": samples[0],
                                       "max_us": samples[samples.len() - 1], "samples": samples}),
                );
            }
            timing.push(serde_json::json!({"rows": m, "timing": result,
                "sites": sites.len(), "m5_route_sites": sites.iter().filter(|(_, l)| l.m5_route_capable()).count()}));
            drop(inputs);
            mlx::clear_cache();
        }
        // Numeric consistency per distinct projection shape.
        let wide = *rows.iter().max().unwrap_or(&16);
        let mut seen = std::collections::HashSet::new();
        let mut numerics = Vec::new();
        for (kind, l) in &sites {
            let (k, n) = (l.in_features() as i32, l.out_features() as i32);
            if !seen.insert((n, k, l.m5_route_capable())) {
                continue;
            }
            let x = input(wide, k)?;
            let y = l.forward_on(&x, target)?;
            let mut blocks = Vec::new();
            for &m in rows.iter().filter(|&&m| m < wide) {
                let mut equal = true;
                let mut max_abs = 0.0_f32;
                for start in (0..wide).step_by(m as usize) {
                    let xs = mlx::ops::indexing::slice_on(
                        &x,
                        &[0, start, 0][..],
                        &[1, start + m, k][..],
                        target,
                    )?;
                    let ys = l.forward_on(&xs, target)?;
                    let yw = mlx::ops::indexing::slice_on(
                        &y,
                        &[0, start, 0][..],
                        &[1, start + m, n][..],
                        target,
                    )?;
                    let a = mlx::ops::cast::astype(&ys, mlx::Dtype::Float32)?.to_vec::<f32>()?;
                    let b = mlx::ops::cast::astype(&yw, mlx::Dtype::Float32)?.to_vec::<f32>()?;
                    for (p, q) in a.iter().zip(&b) {
                        if p.to_bits() != q.to_bits() {
                            equal = false;
                            max_abs = max_abs.max((p - q).abs());
                        }
                    }
                }
                blocks.push(serde_json::json!({"block_rows": m, "bitwise_equal": equal, "max_abs_diff": max_abs}));
            }
            numerics.push(
                serde_json::json!({"kind": kind, "n": n, "k": k, "m5_route": l.m5_route_capable(),
                "wide_rows": wide, "blocks": blocks}),
            );
        }
        Ok(serde_json::json!({"timing": timing, "numerics": numerics}))
    }

    fn precompile_m5_affine4(&self) -> Result<()> {
        use crate::nn::m5_affine4;
        if !(super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && m5_affine4::enabled())
        {
            tracing::warn!("experimental M5 affine4 pre-compilation skipped: lane not active");
            return Ok(());
        }
        let started = std::time::Instant::now();
        let target = mlx::StreamOrDevice::default();
        let _route = m5_affine4::scope();
        let decoder_rows = m5_affine4::variant_rows(128);
        let head_rows = m5_affine4::variant_rows(16);
        let mut sites: Vec<(&Linear, &[i32])> = self
            .text
            .activation_projections()
            .into_iter()
            .map(|linear| (linear, decoder_rows.as_slice()))
            .collect();
        if let Some(lm_head) = self.lm_head.as_ref() {
            sites.push((lm_head, head_rows.as_slice()));
        }
        let mut seen = std::collections::HashSet::new();
        let mut keys = Vec::new();
        let mut outputs = Vec::new();
        for (linear, rows) in sites {
            if !linear.m5_route_capable() {
                continue;
            }
            let (k, n) = (linear.in_features() as i32, linear.out_features() as i32);
            for &m in rows {
                let (tmr, edge) = m5_affine4::kernel_variant(m);
                if !seen.insert((n, k, tmr, edge)) {
                    continue;
                }
                let x = mlx::ops::ones(&[1, m, k][..], mlx::Dtype::Bfloat16)?;
                outputs.push(linear.forward_on(&x, target)?);
                keys.push(format!("{n}x{k}/tmr{tmr}/edge{}", u8::from(edge)));
            }
        }
        mlx::transforms::eval(&outputs.iter().collect::<Vec<_>>())?;
        drop(outputs);
        mlx::clear_cache();
        tracing::info!(
            kernels = keys.len(),
            keys = %keys.join(","),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "M5 affine4 pre-compilation finished"
        );
        Ok(())
    }

    /// Keep one resident affine4 layout per projection (see
    /// `nn::shared_weight_layout`; on by the M5 profile). Only the Qwen3.8-27B
    /// affine4 M5 DFlash2 lane is admitted; anything else fails closed.
    fn enable_shared_weight_layout(&mut self) -> Result<()> {
        anyhow::ensure!(
            super::dflash2_lane::is_qwen38_27b(self.config())
                && self.exact_batched_verify_profile
                    == super::speculative::ExactBatchedVerifyProfile::Affine4
                && crate::nn::m5_affine4::enabled(),
            "experimental shared weight layout requires the Qwen3.8-27B affine4 M5 lane"
        );
        let mut stores = self.text.share_weight_layout()?;
        if let Some(lm_head) = self.lm_head.as_mut() {
            if lm_head.share_whole()?.is_some() {
                stores += 1;
            }
        }
        tracing::info!(stores, "M5 shared weight layout enabled");
        Ok(())
    }

    pub fn from_loader_with_config(loader: &Loader, cfg: Qwen35Config) -> Result<Self> {
        Self::from_loader_with_config_impl(loader, cfg)
    }

    fn from_loader_with_config_impl(loader: &Loader, cfg: Qwen35Config) -> Result<Self> {
        let loaded_weight_bytes = loader.loaded_tensor_bytes();
        let exact_batched_verify_profile = super::speculative::dense_exact_batched_verify_profile(
            loader.quant_meta(),
            loader
                .config_raw_value()
                .pointer("/text_config/dtype")
                .and_then(serde_json::Value::as_str),
        );
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(Linear::from_loader(loader, "lm_head")?)
        };

        // Load VisionTower when vision_config is present in the model config AND the loader
        // actually has vision_tower.* tensor keys retained (i.e. opened via open_multimodal).
        // Detection strategy: use `loader.contains("vision_tower.patch_embed.proj.weight")` as a
        // lightweight sentinel rather than attempting VisionTower::from_loader and catching errors.
        // This avoids spurious error messages for text-only callers who use Loader::open (which
        // drops all vision_tower.* keys during sanitize).
        let vision =
            VisionSlot::from_loader(loader, cfg.vision_config.as_ref(), VisionNumerics::Default)?;

        let text = Qwen35TextModel::from_loader(loader, cfg)?;
        Ok(Self {
            ane_context: crate::nn::ane_ffn::context(),
            text,
            exact_batched_verify_profile,
            loaded_weight_bytes: Some(loaded_weight_bytes),
            lm_head,
            vision,
        })
    }

    /// Test seam.
    #[doc(hidden)]
    pub fn from_components(text: Qwen35TextModel, lm_head: Option<Linear>) -> Self {
        Self {
            ane_context: crate::nn::ane_ffn::context(),
            text,
            exact_batched_verify_profile: super::speculative::ExactBatchedVerifyProfile::Disabled,
            loaded_weight_bytes: None,
            lm_head,
            vision: VisionSlot::none(),
        }
    }

    /// Configure once before engine creation. M5/global settings are never touched.
    pub fn configure_m1_profile(&mut self, mode: ironmlx_core::m1_profile::M1ProfileMode) {
        use ironmlx_core::m1_profile::{M1Device, M1ExecutionPlan, M1ProfileMode};
        if mode == M1ProfileMode::Off {
            self.text.m1_plan = None;
            return;
        }
        let architecture = mlx::metal::architecture().unwrap_or_default();
        let memory = mlx::memory::snapshot();
        let device = memory
            .device_name
            .as_deref()
            .and_then(|name| M1Device::detect(name, &architecture));
        let qualified = super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4;
        let plan = std::sync::Arc::new(M1ExecutionPlan::resolve(qualified, device));
        tracing::info!(status=plan.status, fingerprint=%plan.fingerprint(), "M1 GPU execution plan");
        self.text.m1_plan = Some(plan);
    }

    pub fn config(&self) -> &Qwen35Config {
        self.text.config()
    }

    /// Whether the checkpoint has a vision encoder, resident or deferred.
    pub fn vision_available(&self) -> bool {
        self.vision.available()
    }

    /// Loads a vision encoder whose tensors were dropped at load (see
    /// [`VisionSlot::load_deferred`]); `true` when this call loaded it.
    pub fn load_deferred_vision(&self, on_loaded: &dyn Fn(&crate::core::Loader)) -> Result<bool> {
        self.vision.load_deferred(on_loaded)
    }

    /// Extract memory-budget-relevant model attributes for Scheduler::new
    /// (B1-p2.5 G1).
    pub fn model_meta(&self) -> crate::core::model::ModelMeta {
        let cfg = self.config();
        let spatial_merge_size = cfg
            .vision_config
            .as_ref()
            .map(|vc| vc.spatial_merge_size)
            .unwrap_or(2);
        crate::core::model::ModelMeta {
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            hidden_size: cfg.hidden_size,
            head_dim: cfg.head_dim,
            weight_bytes: self
                .loaded_weight_bytes
                .unwrap_or_else(|| self.approx_weight_bytes()),
            max_position_embeddings: cfg.max_position_embeddings,
            spatial_merge_size,
            // Only the full-attention layers keep K and V per token; the
            // linear-attention layers hold a fixed state.
            cache_cost: Some(qwen35_dflash2_target_cache_cost(cfg).into()),
            prefill_peak: None,
        }
        .with_cache_dtype(self.hidden_dtype())
    }

    /// Composition-only fallback estimate for memory budgeting (B1-p2.5).
    /// Production models use the sanitized loader's exact tensor storage bytes.
    fn approx_weight_bytes(&self) -> usize {
        let cfg = self.config();
        let h = cfg.hidden_size as usize;
        let l = cfg.num_hidden_layers as usize;
        // 16 hidden² total (FF + attn) per layer, divide by 2 for 4-bit storage.
        let ff_attn = l * h * h * 16 / 2;
        let embed = (cfg.vocab_size as usize) * h / 2;
        ff_attn + embed
    }

    pub fn text(&self) -> &Qwen35TextModel {
        &self.text
    }

    pub fn hidden_dtype(&self) -> Dtype {
        self.text.hidden_dtype()
    }

    pub(crate) fn supports_affine8_b4_mtp_exact_hot_path(
        &self,
        batch_width: usize,
        verify_width: usize,
    ) -> bool {
        self.exact_batched_verify_profile
            == super::speculative::ExactBatchedVerifyProfile::Affine8Dense
            && batch_width == 4
            && verify_width == 2
    }

    pub fn load_mtp_head(&self, loader: &Loader) -> Result<Mtp> {
        let mtp_text_cfg = Qwen35Config::from_mtp_loader(loader)
            .context("parsing Qwen35 MTP text_config from loader")?;
        self.config()
            .ensure_mtp_compatible(&mtp_text_cfg)
            .context("validating Qwen35 MTP compatibility")?;
        Mtp::from_loader(loader, "", mtp_text_cfg.mtp_config()?)
    }

    pub fn project_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let _m1 = crate::nn::m1_gpu::Scope::enter_on(self.text.m1_plan.as_ref(), target);
        let hidden_shape = hidden.shape();
        let hidden_shape = hidden_shape.as_slice();
        let exact_batched_verify = crate::nn::verify_qmm::is_armed()
            && hidden_shape.len() == 3
            && crate::models::qwen3_5::speculative::exact_batched_verify_shape_qualified(
                self.exact_batched_verify_profile,
                hidden_shape[0] as usize,
                hidden_shape[1] as usize,
            );
        if exact_batched_verify {
            if hidden_shape[0] == 1 {
                return match &self.lm_head {
                    Some(head) => head.forward_positions_isolated_on(hidden, target),
                    None => {
                        let _product_stable = crate::nn::product_stable_qmm::scope();
                        self.text.as_output_on(hidden, target)
                    }
                };
            }
            return crate::models::qwen3_5::speculative::project_positions_isolated_on(
                hidden,
                target,
                |position_hidden, target| {
                    self.project_hidden_unisolated_on(position_hidden, target)
                },
            );
        }
        self.project_hidden_unisolated_on(hidden, target)
    }

    fn project_hidden_unisolated_on(
        &self,
        hidden: &Array,
        target: StreamOrDevice,
    ) -> Result<Array> {
        match &self.lm_head {
            Some(head) => head.forward_on(hidden, target),
            None => self.text.as_output_on(hidden, target),
        }
    }

    pub(crate) fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let _m1 = crate::nn::m1_gpu::Scope::enter_on(self.text.m1_plan.as_ref(), target);
        let shape = hidden.shape();
        if shape.as_slice().first() == Some(&4)
            && shape.as_slice().get(1) == Some(&2)
            && shape.as_slice().get(2) == Some(&self.config().hidden_size)
            && crate::nn::position_stable_qmm::exact_affine8_b4_q2_is_armed()
        {
            return self.project_hidden_unisolated_on(hidden, target);
        }
        if shape
            .as_slice()
            .get(1)
            .is_some_and(|&sequence| sequence > 1)
        {
            if shape.as_slice().first() == Some(&1) {
                return match &self.lm_head {
                    Some(head) => head.forward_positions_isolated_on(hidden, target),
                    None => {
                        let _product_stable = crate::nn::product_stable_qmm::scope();
                        self.text.as_output_on(hidden, target)
                    }
                };
            }
            return crate::models::qwen3_5::speculative::project_positions_isolated_on(
                hidden,
                target,
                |position_hidden, target| {
                    self.project_hidden_unisolated_on(position_hidden, target)
                },
            );
        }
        self.project_hidden_unisolated_on(hidden, target)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_forward_hidden_on(
        &self,
        mtp: &Mtp,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        if mtp.config().hidden_size != self.config().hidden_size {
            return Err(anyhow!(
                "Qwen35Model::mtp_forward_hidden_on: mtp hidden_size {} != model hidden_size {}",
                mtp.config().hidden_size,
                self.config().hidden_size
            ));
        }
        let next_embeds = self.text.embed_on(next_token_ids, target)?;
        let (cos, sin) = self.text.mrope().cos_sin(position_ids)?;
        mtp.forward_on(
            hidden_states,
            &next_embeds,
            self.text.mrope(),
            &cos,
            &sin,
            mask,
            mtp_cache,
            target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_forward_on(
        &self,
        mtp: &Mtp,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput> {
        let target = target.into();
        let mtp_hidden = self.mtp_forward_hidden_on(
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )?;
        let _product_stable_projection =
            (mtp_hidden.shape().as_slice()[0] > 1).then(crate::nn::product_stable_qmm::scope);
        let logits = self.project_hidden_on(&mtp_hidden, target)?;
        Ok(MtpStepOutput {
            hidden_states: mtp_hidden,
            logits,
        })
    }

    /// Forward to last-position logits `[B, 1, vocab_size]`.
    ///
    /// Sampling only consumes the final position; computing the lm_head
    /// projection over the entire prefill sequence wastes ~`(S-1)/S` of the
    /// projection work (vocab=151936 in Qwen3.5 — the largest matmul in the
    /// graph). Slice the last hidden state before the projection so the
    /// per-forward lm_head cost is constant in `S`.
    /// Shared ordinary/speculative prefill eligibility. Decode and partial,
    /// padded or non-affine4 chunks retain their original GPU graph.
    fn ane_prefill_eligible(&self, input_ids: &Array, padded: bool, start: i32) -> bool {
        super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && ironmlx_core::ane::eligible(ironmlx_core::ane::Model::Dense27B)
            && crate::nn::dense_fast_path::prefill_ane_ffn_units() > 0
            && input_ids.shape().as_slice() == [1, 2048]
            && !padded
            && start
                < crate::nn::dense_fast_path::prefill_ane_ffn_max_position().unwrap_or(i32::MAX)
    }
    fn ane_chunk_start(cache: Option<&[LayerCache]>) -> i32 {
        cache
            .and_then(|layers| {
                layers.iter().find_map(|layer| match layer {
                    LayerCache::Linear(c) => c.offsets().first().copied(),
                    _ => None,
                })
            })
            .unwrap_or(0)
    }

    pub fn forward_on(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let input_shape = input_ids.shape();
        let input_shape = input_shape.as_slice();
        let batch_stable_affine8_q1 = self.exact_batched_verify_profile
            == super::speculative::ExactBatchedVerifyProfile::Affine8Dense
            && input_shape.len() == 2
            && input_shape[0] > 1
            && input_shape[1] == 1;
        // MLX affine8 QMM can select a different accumulation morphology when
        // the leading product changes from B1 to B>1, even though every row is
        // independent. Preserve the B1 accumulation tree for ordinary
        // concurrent Q=1 decode while retaining one multi-row dispatch.
        let _product_stable_qmm =
            batch_stable_affine8_q1.then(crate::nn::product_stable_qmm::scope);
        if cache.is_some()
            && self.ane_prefill_eligible(
                input_ids,
                per_row_lens.is_some() || decode_mask.is_some(),
                Self::ane_chunk_start(cache.as_deref()),
            )
        {
            let _runtime = crate::nn::ane_ffn::scope(&self.ane_context);
            let _ane = crate::nn::dense_fast_path::ane_scope();
            let (hidden, _) = self.text.forward_with_dflash2_taps_on(
                input_ids,
                None,
                position_ids,
                cache,
                &[0],
                Some(4),
                target,
            )?;
            return self.slice_last_and_project(&hidden, None, target);
        }
        let hidden = self.text.forward_on(
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            target,
        )?;
        self.slice_last_and_project(&hidden, None, target)
    }

    /// Multimodal forward: routes `pixel_values` through the vision tower, replaces
    /// image-token positions in the text embeddings, then runs the full text backbone.
    ///
    /// When `pixel_values` is `None` the output is **numerically identical** to
    /// [`forward_on`] — the same embed → layers → norm → slice → project path.
    ///
    /// Run transformer + lm_head on pre-built `inputs_embeds [B, S, hidden]`.
    ///
    /// Bypasses embed_tokens and vision tower. Used in integration tests to
    /// isolate LM accuracy from vision tower accuracy.
    #[doc(hidden)]
    pub fn forward_from_embeds(
        &self,
        inputs_embeds: &Array,
        position_ids: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let hidden = self.text.forward_post_embedding_on(
            inputs_embeds,
            position_ids,
            None,
            None,
            None,
            None,
            target,
        )?;
        self.slice_last_and_project(&hidden, None, target)
    }

    /// Run only the vision tower; returns the post-merger embeddings
    /// `[N_total_patches / spatial_merge_size^2, hidden]` ready to be
    /// scattered into the LM embedding stream by
    /// [`crate::models::qwen3_5::cross_modal::replace_image_tokens`] (or its chunked equivalent).
    ///
    /// Split out from `forward_vl` so callers that drive multi-chunk
    /// prefill (see `core::generate::GenerationStream`) can run the
    /// vision tower once and reuse the embeddings across chunks.
    ///
    /// # Arguments
    /// - `pixel_values` — per-image `[N, T, C, H, W]` pre-processed patches.
    /// - `grid_thw`     — per-image `(temporal, height, width)`; must be
    ///   non-empty and sum to `N` along T·H·W.
    /// - `target`       — compute device / stream.
    pub fn compute_vision_embeds(
        &self,
        pixel_values: &[Array],
        grid_thw: &[(i32, i32, i32)],
        _target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        if pixel_values.is_empty() {
            return Err(anyhow!(
                "compute_vision_embeds: pixel_values cannot be empty"
            ));
        }
        if pixel_values.len() != grid_thw.len() {
            return Err(anyhow!(
                "compute_vision_embeds: pixel_values.len()={} must equal grid_thw.len()={}",
                pixel_values.len(),
                grid_thw.len()
            ));
        }
        let vision = self
            .vision
            .get()
            .ok_or_else(|| anyhow!("model has no vision_tower; use Loader::open_multimodal"))?;
        if pixel_values.len() == 1 {
            vision.forward(&pixel_values[0], grid_thw)
        } else {
            let refs: Vec<&Array> = pixel_values.iter().collect();
            let merged = mlx::ops::concatenate(&refs, 0)
                .map_err(|e| anyhow!("compute_vision_embeds pixel_values concatenate: {e:?}"))?;
            vision.forward(&merged, grid_thw)
        }
    }

    /// Forward a single chunk of a VL prefill. Expects the caller has
    /// pre-computed `vision_embeds_slice` for the `k_i` `<|image_pad|>`
    /// occurrences in this chunk's `input_ids`. Pass `None` if the chunk
    /// contains no image tokens (pure-text segment of a VL prompt).
    ///
    /// Compared to `forward_vl`, this method:
    /// - Does **not** run the vision tower.
    /// - Skips the scatter step entirely when
    ///   `vision_embeds_slice.is_none()`, falling back to the text-only
    ///   embedding path.
    ///
    /// # Invariants
    /// - When `vision_embeds_slice.is_some()`, its row count must equal
    ///   the number of `image_token_id` occurrences in `input_ids`.
    ///   `cross_modal::replace_image_tokens` enforces this.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_vl_chunk(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        vision_embeds_slice: Option<&Array>,
        image_token_id: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();

        let hidden = self.forward_vl_hidden(
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            vision_embeds_slice,
            image_token_id,
            target,
        )?;

        self.slice_last_and_project(&hidden, None, target)
    }

    /// Forward one VL prefill chunk through embeddings + transformer + final
    /// norm, returning hidden states without projecting to logits.
    ///
    /// This is used by scheduler prefix prefill paths where the chunk only
    /// needs to populate KV / recurrent cache; the final token chunk performs
    /// the vocabulary projection.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_vl_hidden(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        vision_embeds_slice: Option<&Array>,
        image_token_id: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();

        if cache.is_some()
            && self.ane_prefill_eligible(
                input_ids,
                per_row_lens.is_some() || decode_mask.is_some(),
                Self::ane_chunk_start(cache.as_deref()),
            )
        {
            let _runtime = crate::nn::ane_ffn::scope(&self.ane_context);
            let _ane = crate::nn::dense_fast_path::ane_scope();
            return self
                .text
                .forward_with_dflash2_taps_on(
                    input_ids,
                    vision_embeds_slice.map(|e| (e, image_token_id)),
                    position_ids,
                    cache,
                    &[0],
                    Some(4),
                    target,
                )
                .map(|(hidden, _)| hidden);
        }
        let mut hidden = self.text.embed_on(input_ids, target)?;
        if let Some(ve) = vision_embeds_slice {
            hidden =
                super::cross_modal::replace_image_tokens(&hidden, input_ids, ve, image_token_id)?;
        }

        self.text.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            decode_mask,
            None,
            per_row_lens,
            target,
        )
    }

    /// # Arguments
    /// - `input_ids`      — `[B, S]` int32 token ids (B must be 1 for P6).
    /// - `position_ids`   — `[3, B, S]` int32 per Mrope contract.
    /// - `cache`          — optional per-layer cache slice.
    /// - `pixel_values`   — per-image pre-processed image patches `[N, T, C, H, W]`.
    /// - `grid_thw`       — per-image `(temporal, height, width)` grid sizes;
    ///   **required** when `pixel_values.is_some()`.
    /// - `image_token_id` — tokenizer id of the per-patch image placeholder
    ///   (e.g. `<|image_pad|>` = 248056 for Qwen3.5-VL).
    /// - `target`         — compute device / stream.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_vl(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        pixel_values: Option<&[Array]>,
        grid_thw: Option<&[(i32, i32, i32)]>,
        image_token_id: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();

        let vision_embeds = match (pixel_values, grid_thw) {
            (Some(pv), Some(g)) => Some(self.compute_vision_embeds(pv, g, target)?),
            (Some(_), None) => {
                return Err(anyhow!("grid_thw required when pixel_values is provided"));
            }
            (None, _) => None,
        };

        self.forward_vl_chunk(
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            vision_embeds.as_ref(),
            image_token_id,
            target,
        )
    }

    /// Static batched prefill — runs one transformer forward across B prompts
    /// packed right-padded into `input_ids[B, S_max]`. Returns last-position
    /// logits `[B, 1, vocab]`.
    ///
    /// Phase 1 of B1-p2 (multi-request batched serving). Pure text — for VL
    /// B>1 see B1-p2.4. The caller is responsible for:
    ///   1. Right-padding each prompt to `S_max` with any pad-token id (real
    ///      tokens at columns `[0..L_i)`, pad at columns `[L_i..S_max)`). The
    ///      attention mask zeroes out pad positions regardless of which id is
    ///      used; choosing a real token id is fine.
    ///   2. Building `position_ids` via [`build_position_ids_batched`] so the
    ///      real region runs `0..L_i-1` at columns `[0..L_i)` and the pad
    ///      region is 0 at columns `[L_i..S_max)`.
    ///   3. Building `attention_mask` via [`build_batch_attention_mask`] —
    ///      the SDPA-style `[B, 1, T_q, T_kv]` additive mask consumed by the
    ///      full-attention layers.
    ///   4. Building `linear_attention_mask` via [`build_batch_linear_mask`]
    ///      — the `[B, T]` boolean per-token validity mask consumed by the
    ///      hybrid model's linear-attention layers (`GatedDeltaNet`).
    ///   5. Allocating `cache` with [`Self::make_cache`] using `batch = B`.
    ///
    /// The two masks have incompatible shapes and dtypes because the
    /// underlying attention paths are fundamentally different (SDPA with
    /// additive scores vs gated-delta-step kernel with per-token compute
    /// guards). They cannot be unified.
    ///
    /// Numerical contract: for batch row `i`, the last-position logits
    /// `out[i, :]` should match `forward_on(prompt_i)` to within
    /// `max_abs_diff < 1e-3`, and the greedy argmax must be bit-identical.
    /// The KV cache row `i` must match the state a per-stream `forward_on`
    /// would have written (verified by `tests/batched_prefill.rs`).
    ///
    /// [`build_position_ids_batched`]: crate::core::model_input::build_position_ids_batched
    /// [`build_batch_attention_mask`]: crate::core::model_input::build_batch_attention_mask
    /// [`build_batch_linear_mask`]: crate::core::model_input::build_batch_linear_mask
    #[allow(clippy::too_many_arguments)]
    pub fn batched_prefill(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        linear_attention_mask: &Array,
        per_row_lens: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();

        // Embed: [B, S_max] → [B, S_max, hidden_size]
        let hidden = self.text.embed_on(input_ids, target)?;

        // Transformer + final norm with both attention masks routed to
        // their respective attention paths inside DecoderLayer.
        let hidden = self.text.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            Some(attention_mask),
            Some(linear_attention_mask),
            Some(per_row_lens),
            target,
        )?;

        // Project last position per batch row to vocab logits.
        // Under right-padding, row i's last real token sits at column
        // prompt_lens[i] - 1 — build that vector and let
        // slice_last_and_project per-row slice + concatenate.
        let last_positions: Vec<i32> = per_row_lens.iter().map(|&l| l - 1).collect();
        self.slice_last_and_project(&hidden, Some(&last_positions), target)
    }

    /// VL-capable batched prefill. Single transformer forward over `[B, S_max]`
    /// right-padded mixed text/VL prompts. Each row independently carries
    /// `pixel_values + grid_thw` (vision row) or both `None` (text row).
    ///
    /// Vision encoder is run **per-row** (sequential) inside this function;
    /// the resulting `vision_embeds_i` are concatenated along axis 0 and
    /// scattered into `image_pad` positions across the whole batch via
    /// [`crate::models::qwen3_5::cross_modal::replace_image_tokens`]. Per-row concat ordering must
    /// match row-major scan of `input_ids` — guaranteed by iterating slots
    /// in row order both in the vision-embed collection loop and in the
    /// downstream scatter.
    ///
    /// Returns `[B, 1, vocab]` last-position logits (per-row, sliced via
    /// `slice_last_and_project` with `last_positions = per_row_lens - 1`).
    ///
    /// Numerical contract: for batch row `i`, `out[i, :]` matches
    /// `forward_vl(prompt_i_alone)` to within `max_abs_diff < 1e-3` and the
    /// greedy argmax is bit-identical. Verified by integration scenarios in
    /// the unit tests below (text-only equivalence vs `batched_prefill`,
    /// and B=1 equivalence vs `forward_vl`).
    ///
    /// Note: `MiniCpmV46Model::batched_prefill_vl` mirrors this (SigLIP vision
    /// instead of NaViT) — keep the two in sync when fixing bugs here.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn batched_prefill_vl(
        &self,
        input_ids: &Array,                         // [B, S_max] right-padded
        position_ids: &Array,                      // [3, B, S_max] MRoPE
        attention_mask: &Array,                    // [B, 1, S_max, S_max] additive bf16
        linear_attention_mask: &Array,             // [B, S_max] bool
        per_row_lens: &[i32],                      // real prompt lens
        per_row_pixel_values: &[Option<&[Array]>], // None for text rows
        per_row_grid_thw: &[Option<&[(i32, i32, i32)]>],
        image_token_id: i32,
        cache: Option<&mut [LayerCache]>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();

        let b = per_row_lens.len();
        if per_row_pixel_values.len() != b {
            return Err(anyhow!(
                "batched_prefill_vl: per_row_pixel_values.len()={} != B={}",
                per_row_pixel_values.len(),
                b
            ));
        }
        if per_row_grid_thw.len() != b {
            return Err(anyhow!(
                "batched_prefill_vl: per_row_grid_thw.len()={} != B={}",
                per_row_grid_thw.len(),
                b
            ));
        }

        // Embed: [B, S_max] → [B, S_max, hidden]
        let mut hidden = self.text.embed_on(input_ids, target)?;

        // Per-row vision encoder calls (sequential — see NG1).
        let mut all_vision_embeds: Vec<Array> = Vec::new();
        for i in 0..b {
            match (per_row_pixel_values[i], per_row_grid_thw[i]) {
                (Some(pv), Some(grids)) if !grids.is_empty() => {
                    let ve = self.compute_vision_embeds(pv, grids, target)?;
                    all_vision_embeds.push(ve);
                }
                (Some(_), None) => {
                    return Err(anyhow!(
                        "batched_prefill_vl: row {i} has pixel_values but grid_thw is None"
                    ));
                }
                _ => { /* text row or VL row with empty grids — skipped */ }
            }
        }

        // Scatter vision embeds into image_pad positions (only if any).
        if !all_vision_embeds.is_empty() {
            let vision_concat = if all_vision_embeds.len() == 1 {
                all_vision_embeds.pop().expect("len == 1")
            } else {
                let refs: Vec<&Array> = all_vision_embeds.iter().collect();
                mlx::ops::concatenate(&refs, 0)
                    .map_err(|e| anyhow!("vision_embeds concatenate: {e:?}"))?
            };
            hidden = super::cross_modal::replace_image_tokens(
                &hidden,
                input_ids,
                &vision_concat,
                image_token_id,
            )?;
        }

        // Transformer + final norm (same path as batched_prefill).
        let hidden = self.text.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            Some(attention_mask),
            Some(linear_attention_mask),
            Some(per_row_lens),
            target,
        )?;

        // Per-row last-position slice + lm_head project.
        let last_positions: Vec<i32> = per_row_lens.iter().map(|&l| l - 1).collect();
        self.slice_last_and_project(&hidden, Some(&last_positions), target)
    }

    /// Slice the last sequence position from `hidden [B, S, H]` and project to
    /// vocab logits `[B, 1, vocab_size]`. Shared by [`forward_on`] and [`forward_vl`].
    ///
    /// When `last_positions` is `Some(positions)` (length == B), each row's
    /// last real token is at column `positions[i]` — used by the right-padded
    /// `batched_prefill` path where rows have ragged real lengths. The
    /// function per-row slices `hidden[i, positions[i], :]` and concatenates
    /// along axis 0 to produce `[B, 1, H]`.
    ///
    /// When `last_positions` is `None` (single-stream `forward_on` and VL
    /// chunk callers), the fallback slices column `S - 1` for every row —
    /// behaviourally equivalent for B=1 or uniform-length inputs.
    // Note: MiniCpmV46Model (minicpmv4_6/model.rs) copies this — keep the two in sync when fixing bugs here.
    fn slice_last_and_project(
        &self,
        hidden: &Array,
        last_positions: Option<&[i32]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let dims_borrow = hidden.shape();
        let dims = dims_borrow.as_slice();
        let (b, s, h) = (dims[0], dims[1], dims[2]);
        let last_hidden = match last_positions {
            Some(positions) if s > 1 => per_row_slice_last(hidden, positions, target)?,
            _ if s > 1 => {
                // Single-stream / uniform-length fallback: slice column s-1.
                mlx::ops::indexing::slice_strided(
                    hidden,
                    &[0_i32, s - 1, 0][..],
                    &[b, s, h][..],
                    &[1_i32, 1, 1][..],
                )?
            }
            _ => hidden.clone(),
        };
        self.project_hidden_on(&last_hidden, target)
    }

    /// Construct a per-layer cache list matching this model's hybrid topology.
    ///
    /// **GPU-perf note (B1-p2.3f T4):** full-attention K/V buffers grow by
    /// [`crate::core::cache::kv_growth_step`] tokens as they are written,
    /// up to `cap`; a buffer narrower than one step is as wide as `cap`.
    /// Production
    /// callers (Scheduler main cache + admit_mid temp cache,
    /// GenerationStream cache) MUST pre-clamp their requested cap to
    /// at least `MIN_KV_CACHE_CAP_FOR_GPU_PERF` to avoid the MLX
    /// Metal kernel slow path (cap < ~256 → 100-300× decode-step
    /// slowdown on Apple Silicon — verified in T4 sweep regression
    /// against p4_http_smoke + b1_p2_3b_3 concurrent-gs test).
    ///
    /// `make_cache` does NOT apply the floor itself so unit tests that
    /// validate tight-cap overflow rejection (e.g.
    /// `b1_p2_3c_1_per_row_offset_invalid_args_return_err`) keep
    /// working unchanged.
    // Note: MiniCpmV46Model (minicpmv4_6/model.rs) copies this — keep the two in sync when fixing bugs here.
    pub fn make_cache(&self, batch: i32, cap: i32, dtype: Dtype) -> Result<Vec<LayerCache>> {
        let cfg = self.config();
        let head_dim = cfg.effective_head_dim();
        let mut out = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(i) {
                AttnKind::Full => {
                    // Grow by one step at a time instead of allocating the
                    // whole `prompt + max_new_tokens` up front; a grow
                    // copies the buffer once per step of written tokens.
                    out.push(LayerCache::Full(
                        KVCache::new(
                            batch,
                            cfg.num_key_value_heads,
                            head_dim,
                            head_dim,
                            dtype,
                            cap,
                        )
                        .with_step(crate::core::cache::kv_growth_step(cap)),
                    ));
                }
                AttnKind::Linear => {
                    let conv_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
                        + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
                    out.push(LayerCache::Linear(GatedDeltaCache::new_with_cap(
                        batch,
                        cfg.linear_conv_kernel_dim,
                        conv_dim,
                        cfg.linear_num_value_heads,
                        cfg.linear_value_head_dim,
                        cfg.linear_key_head_dim,
                        dtype,
                        cap,
                    )?));
                }
            }
        }
        Ok(out)
    }

    /// Test-only stub: constructs a Qwen35Model whose `text` field is unsuitable
    /// for forward (the layers vec is empty, embeddings are stubs) but whose
    /// `make_cache` is fully driven by `cfg`. Used only by tests in this
    /// module to verify cache-partition behavior without synthesizing weights.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn from_cfg_for_test(cfg: Qwen35Config) -> Self {
        let mrope = crate::nn::Mrope::new(
            cfg.effective_head_dim(),
            cfg.rope_parameters.rope_theta,
            cfg.rope_parameters.partial_rotary_factor,
            &cfg.rope_parameters.mrope_section,
            true,
        )
        .expect("Mrope::new with valid cfg");
        let h = cfg.hidden_size;
        let stub_embed = crate::nn::Embedding::from_components_fp_for_test(
            mlx::Array::zeros((cfg.vocab_size, h), mlx::Dtype::Bfloat16).unwrap(),
        );
        let stub_norm = crate::nn::RmsNorm::new(
            mlx::ops::constructors::ones((h,), mlx::Dtype::Float32).unwrap(),
            cfg.rms_norm_eps,
        );
        let text = Qwen35TextModel::from_components(stub_embed, Vec::new(), stub_norm, mrope, cfg);
        Self {
            ane_context: crate::nn::ane_ffn::context(),
            text,
            exact_batched_verify_profile: super::speculative::ExactBatchedVerifyProfile::Disabled,
            loaded_weight_bytes: None,
            lm_head: None,
            vision: VisionSlot::none(),
        }
    }
}

impl crate::core::model::Model for Qwen35Model {
    /// The checkpoint's own dtype, whatever `torch_dtype` says: an fp16 export
    /// may still declare bfloat16.
    fn cache_dtype(&self) -> Dtype {
        self.hidden_dtype()
    }

    fn m1_execution_plan(
        &self,
    ) -> Option<std::sync::Arc<ironmlx_core::m1_profile::M1ExecutionPlan>> {
        self.text.m1_plan.clone()
    }
    fn execution_cache_fingerprint(&self) -> Option<String> {
        if super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
        {
            ironmlx_core::ane::dense_execution_fingerprint()
        } else {
            None
        }
    }
    fn auxiliary_memory_bytes(&self) -> usize {
        // Forecast for surfaces, rotations and private program storage. The
        // process governor still observes the actual process footprint.
        if self.execution_cache_fingerprint().is_some()
            && ironmlx_core::ane::eligible(ironmlx_core::ane::Model::Dense27B)
        {
            384 << 20
        } else {
            0
        }
    }

    fn make_cache(
        &self,
        batch: i32,
        cap: i32,
        dtype: mlx::Dtype,
    ) -> crate::Result<Vec<crate::core::cache::layer::LayerCache>> {
        Qwen35Model::make_cache(self, batch, cap, dtype)
    }

    fn forward_on(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&mlx::Array>,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::forward_on(
            self,
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            target,
        )
    }

    fn batched_prefill(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        attention_mask: &mlx::Array,
        linear_attention_mask: &mlx::Array,
        per_row_lens: &[i32],
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::batched_prefill(
            self,
            input_ids,
            position_ids,
            attention_mask,
            linear_attention_mask,
            per_row_lens,
            cache,
            target,
        )
    }

    fn requires_split_batched_prefill_for_token_parity(&self) -> bool {
        true
    }
    fn prefers_row_isolated_prefill(&self, prompt_tokens: usize) -> bool {
        prompt_tokens >= 2048
            && super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
    }

    fn forward_text_hidden(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&mlx::Array>,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        if cache.is_some()
            && self.ane_prefill_eligible(
                input_ids,
                per_row_lens.is_some() || decode_mask.is_some(),
                Self::ane_chunk_start(cache.as_deref()),
            )
        {
            let _runtime = crate::nn::ane_ffn::scope(&self.ane_context);
            let _ane = crate::nn::dense_fast_path::ane_scope();
            return self
                .text
                .forward_with_dflash2_taps_on(
                    input_ids,
                    None,
                    position_ids,
                    cache,
                    &[0],
                    Some(4),
                    target,
                )
                .map(|(hidden, _)| hidden);
        }
        let input_shape = input_ids.shape();
        let input_shape = input_shape.as_slice();
        let exact_batched_verify = crate::nn::verify_qmm::is_armed()
            && input_shape.len() == 2
            && crate::models::qwen3_5::speculative::exact_batched_verify_shape_qualified(
                self.exact_batched_verify_profile,
                input_shape[0] as usize,
                input_shape[1] as usize,
            );
        let _position_stable_qmm = exact_batched_verify.then(crate::nn::position_stable_qmm::scope);
        self.text().forward_on(
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            target,
        )
    }

    fn project_hidden_on(
        &self,
        hidden: &mlx::Array,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::project_hidden_on(self, hidden, target)
    }

    fn supports_exact_batched_speculative_verify(
        &self,
        batch_width: usize,
        context_tokens: usize,
        verify_width: usize,
    ) -> bool {
        super::speculative::exact_batched_verify_qualified(
            self.exact_batched_verify_profile,
            batch_width,
            context_tokens,
            verify_width,
        )
    }

    fn supports_sequential_prompt_lookup_verify(
        &self,
        _batch_width: usize,
        context_tokens: usize,
        _verify_width: usize,
    ) -> bool {
        super::speculative::sequential_prompt_lookup_verify_qualified(
            self.exact_batched_verify_profile,
            context_tokens,
        )
    }

    fn max_prompt_lookup_draft_tokens(&self, configured_max_draft_tokens: usize) -> usize {
        super::speculative::prompt_lookup_max_draft_tokens(
            self.exact_batched_verify_profile,
            configured_max_draft_tokens,
        )
    }

    fn model_meta(&self) -> crate::core::model::ModelMeta {
        Qwen35Model::model_meta(self)
    }

    fn num_hidden_layers(&self) -> usize {
        self.config().num_hidden_layers as usize
    }
}

impl crate::models::dflash2::DFlash2Target for Qwen35Model {
    fn dflash2_target_spec(&self) -> crate::models::dflash2::DFlash2TargetSpec {
        self.config().into()
    }

    fn dflash2_target_cache_cost(&self) -> crate::models::dflash2::DFlash2TargetCacheCost {
        qwen35_dflash2_target_cache_cost(self.config())
    }

    fn dflash2_verify_capabilities(&self) -> crate::models::dflash2::DFlash2VerifyCapabilities {
        use crate::models::dflash2::{DFlash2VerifyCapabilities, DFlash2VerifyShape};

        let profile = match self.exact_batched_verify_profile {
            super::speculative::ExactBatchedVerifyProfile::Disabled => "disabled",
            super::speculative::ExactBatchedVerifyProfile::Affine4 => "qwen35-affine4",
            super::speculative::ExactBatchedVerifyProfile::Affine5Dense => "qwen35-affine5-dense",
            super::speculative::ExactBatchedVerifyProfile::Affine5Moe => "qwen35-affine5-moe",
            super::speculative::ExactBatchedVerifyProfile::Affine6Dense => "qwen35-affine6-dense",
            super::speculative::ExactBatchedVerifyProfile::Affine6Moe => "qwen35-affine6-moe",
            super::speculative::ExactBatchedVerifyProfile::Affine8Dense => "qwen35-affine8-dense",
            super::speculative::ExactBatchedVerifyProfile::Affine8Moe => "qwen35-affine8-moe",
        };
        let mut supported_shapes = Vec::new();
        for batch_width in 1..=8 {
            for verify_width in 2..=16 {
                if super::speculative::dflash2_exact_batched_verify_shape_qualified(
                    self.exact_batched_verify_profile,
                    batch_width,
                    verify_width,
                ) {
                    supported_shapes.push(DFlash2VerifyShape {
                        batch_width,
                        verify_width,
                    });
                }
            }
        }
        let m5 = super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && crate::nn::m5_affine4::enabled();
        let mut lane_pack =
            super::dflash2_lane::kernel_pack(self.config(), self.exact_batched_verify_profile);
        if m5 {
            if let Some(pack) = lane_pack.as_mut() {
                pack.revision = 2;
                pack.prepared_layout = crate::nn::m5_affine4::fingerprint();
                pack.attention_layout = "experimental-tree-or-bulk-position-stable-v1".into();
            }
        }
        DFlash2VerifyCapabilities {
            profile: if m5 {
                "qwen38-m5-affine4-experimental".into()
            } else {
                profile.into()
            },
            row_bit_exact_qmm: !supported_shapes.is_empty(),
            row_bit_exact_attention: !supported_shapes.is_empty(),
            transactional_state_restore: !supported_shapes.is_empty(),
            supported_shapes,
            lane_kernel_pack: lane_pack,
            // Dense flat trees run only through the qualified M5 lane pack.
            flat_tree_max_nodes: 0,
            ragged_rows_only: false,
        }
    }

    fn dflash2_execution_fingerprint(&self) -> String {
        if let Some(plan) = self.text.m1_plan.as_ref().filter(|plan| plan.is_active()) {
            return format!(
                "qwen38-dflash2;{};{}",
                plan.fingerprint(),
                self.dflash2_verify_capabilities().stable_fingerprint()
            );
        }

        if super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && crate::nn::m5_affine4::enabled()
        {
            return format!(
                "qwen38-dflash2;{};{};reference=lane-serial-not-ordinary-mlx;{}",
                crate::nn::m5_affine4::fingerprint(),
                crate::core::model::Model::execution_cache_fingerprint(self)
                    .unwrap_or_else(|| "ane=off".into()),
                self.dflash2_verify_capabilities().stable_fingerprint()
            );
        }
        format!(
            "qwen35-dflash2-v3-mlx0325;prepared-qmm=lane-product-stable-rows-v1;attention=bulk-position-stable-v1;recurrent=logical-prefix-v2;{};{}",
            self.dflash2_verify_capabilities().stable_fingerprint(),
            crate::core::model::Model::execution_cache_fingerprint(self)
                .unwrap_or_else(|| "ane=off".into())
        )
    }

    fn dflash2_embed_on(
        &self,
        input_ids: &mlx::Array,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        self.text.embed_on(input_ids, target)
    }

    fn dflash2_forward_tree_on(
        &self,
        input_ids: &Array,
        parents: &[i32],
        start: i32,
        cache: &mut [LayerCache],
        target_layer_ids: &[usize],
        target: StreamOrDevice,
    ) -> crate::Result<crate::models::dflash2::DFlash2TargetOutput> {
        anyhow::ensure!(
            self.dflash2_execution_fingerprint()
                .contains("experimental-m5-affine4"),
            "flat tree requires M5 affine4 route"
        );
        let plan = crate::nn::dflash_tree::Plan::new(parents)?;
        let positions = plan.positions(start)?;
        let _tree = crate::nn::dflash_tree::enter(plan)?;
        self.dflash2_forward_target_on(
            input_ids,
            &positions,
            Some(cache),
            target_layer_ids,
            crate::models::dflash2::DFlash2TargetForwardMode::GreedyVerify,
            target,
        )
    }

    fn dflash2_commit_tree_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        rows: &[i32],
        target: StreamOrDevice,
    ) -> crate::Result<()> {
        use crate::core::cache::layer::LayerCacheSnapshot;
        anyhow::ensure!(
            cache.len() == snapshots.len(),
            "tree snapshot count mismatch"
        );
        for (live, saved) in cache.iter_mut().zip(snapshots) {
            match (live, saved) {
                (LayerCache::Full(kv), LayerCacheSnapshot::Full(saved)) => {
                    kv.commit_tree_rows(saved.offsets()[0], rows, target)?
                }
                (LayerCache::Linear(gdn), LayerCacheSnapshot::Linear(_)) => {
                    gdn.select_tree_replay_rows(rows, target)?
                }
                _ => anyhow::bail!("unsupported tree cache"),
            }
        }
        self.text
            .restore_dflash2_speculative_prefix_on(cache, snapshots, rows.len(), target)
    }

    fn dflash2_forward_target_on(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target_layer_ids: &[usize],
        mode: crate::models::dflash2::DFlash2TargetForwardMode,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<crate::models::dflash2::DFlash2TargetOutput> {
        self.forward_dflash2_target_on(
            input_ids,
            None,
            position_ids,
            cache,
            target_layer_ids,
            mode,
            target,
        )
    }

    fn dflash2_supports_images(&self) -> bool {
        self.vision_available()
    }

    fn dflash2_load_vision(&self, on_loaded: &dyn Fn(&crate::core::Loader)) -> crate::Result<bool> {
        self.load_deferred_vision(on_loaded)
    }

    fn dflash2_vision_embeds_on(
        &self,
        pixel_values: &[mlx::Array],
        grid_thw: &[(i32, i32, i32)],
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        DenseVlMethods::compute_vision_embeds(self, pixel_values, grid_thw, target)
    }

    fn dflash2_forward_target_vl_on(
        &self,
        input_ids: &mlx::Array,
        image_embeds: &mlx::Array,
        image_token_id: i32,
        position_ids: &mlx::Array,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target_layer_ids: &[usize],
        target: mlx::StreamOrDevice,
    ) -> crate::Result<crate::models::dflash2::DFlash2TargetOutput> {
        self.forward_dflash2_target_on(
            input_ids,
            Some((image_embeds, image_token_id)),
            position_ids,
            cache,
            target_layer_ids,
            crate::models::dflash2::DFlash2TargetForwardMode::Prefill,
            target,
        )
    }

    fn dflash2_project_hidden_on(
        &self,
        hidden: &mlx::Array,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        let _m5_lane = (super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && crate::nn::m5_affine4::enabled())
        .then(crate::nn::m5_affine4::scope);
        let shape = hidden.shape();
        let dims = shape.as_slice();
        if dims.len() != 3 || dims[0] <= 0 {
            return Err(anyhow!(
                "Qwen35 DFlash2 target projection requires [B,S,H] with B>0, got {dims:?}"
            ));
        }
        if dims[1] == 1 {
            return self.project_hidden_unisolated_on(hidden, target);
        }
        // The product-stable affine kernel evaluates all verify positions in
        // one dispatch while retaining the exact Q=1 accumulation tree. Q3
        // affine8 uses its explicit four-vector tiling hint; every other
        // product-stable projection remains on the default tile.
        let affine8_wide_tiling = dims[1] == 3
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine8Dense;
        let _affine8_wide_qmm =
            affine8_wide_tiling.then(crate::nn::product_stable_qmm::affine8_wide_scope);
        let _product_stable = (!affine8_wide_tiling).then(crate::nn::product_stable_qmm::scope);
        self.project_hidden_unisolated_on(hidden, target)
    }

    fn dflash2_restore_target_prefix_on(
        &self,
        cache: &mut [crate::core::cache::layer::LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_len: usize,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<()> {
        self.text
            .restore_dflash2_speculative_prefix_on(cache, snapshots, accepted_len, target)
    }

    fn dflash2_restore_target_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        target: StreamOrDevice,
    ) -> crate::Result<()> {
        self.text.restore_dflash2_speculative_prefix_rows_on(
            cache,
            snapshots,
            accepted_lens,
            target,
        )
    }

    // Dense GPU commit (`DFLASH2_GPU_COMMIT`): the GatedDelta replay and conv
    // gather are submitted from GPU accepted counts before the host reads the
    // window; the same kernels as the host path's commit.
    fn dflash2_commit_target_rows_device_on(
        &self,
        cache: &mut [LayerCache],
        counts: &mlx::Array,
        target: StreamOrDevice,
    ) -> crate::Result<Option<Vec<bool>>> {
        Ok(Some(
            self.text
                .commit_dflash2_rows_device_on(cache, counts, target)?,
        ))
    }

    fn dflash2_finish_target_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        device_done: &[bool],
        target: StreamOrDevice,
    ) -> crate::Result<()> {
        self.text
            .finish_dflash2_rows_host_on(cache, snapshots, accepted_lens, device_done, target)
    }
}

impl Qwen35Model {
    /// DFlash2 target forward; with `image_embeds` (a VL prefill) its
    /// image-pad tokens take the vision encoder's rows.
    #[allow(clippy::too_many_arguments)]
    fn forward_dflash2_target_on(
        &self,
        input_ids: &mlx::Array,
        image_embeds: Option<(&mlx::Array, i32)>,
        position_ids: &mlx::Array,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target_layer_ids: &[usize],
        mode: crate::models::dflash2::DFlash2TargetForwardMode,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<crate::models::dflash2::DFlash2TargetOutput> {
        let _m5_lane = (super::dflash2_lane::is_qwen38_27b(self.config())
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine4
            && crate::nn::m5_affine4::enabled())
        .then(crate::nn::m5_affine4::scope);
        let _dense_gdn = (_m5_lane.is_some() && crate::nn::dense_fast_path::requested())
            .then(crate::nn::dense_fast_path::scope);
        let independent_ane = mode == crate::models::dflash2::DFlash2TargetForwardMode::Prefill
            && self.ane_prefill_eligible(input_ids, false, Self::ane_chunk_start(cache.as_deref()));
        let _dense_prefill = (_m5_lane.is_some()
            && mode == crate::models::dflash2::DFlash2TargetForwardMode::Prefill
            && crate::nn::dense_fast_path::prefill_dequant_requested())
        .then(crate::nn::dense_fast_path::prefill_scope);
        let chunk_start = cache.as_deref().and_then(|layers| {
            layers.iter().find_map(|layer| match layer {
                crate::core::cache::layer::LayerCache::Linear(c) => c.offsets().first().copied(),
                _ => None,
            })
        });
        let _runtime = crate::nn::ane_ffn::scope(&self.ane_context);
        let _dense_ane = ((independent_ane || _dense_prefill.is_some())
            && ironmlx_core::ane::eligible(ironmlx_core::ane::Model::Dense27B)
            && crate::nn::dense_fast_path::prefill_ane_ffn_units() > 0
            && match (
                crate::nn::dense_fast_path::prefill_ane_ffn_max_position(),
                chunk_start,
            ) {
                (Some(limit), Some(start)) => start < limit,
                _ => true,
            })
        .then(crate::nn::dense_fast_path::ane_scope);
        let input_shape = input_ids.shape();
        let input_dims = input_shape.as_slice();
        let batch_width = input_dims.first().copied().unwrap_or(0) as usize;
        let verify_width = input_dims.get(1).copied().unwrap_or(0) as usize;
        let is_verify = mode.is_verify();
        let _batch_stable_prefill =
            (mode == crate::models::dflash2::DFlash2TargetForwardMode::Prefill && batch_width > 1)
                .then(crate::nn::batch_stable_qmm::linear_scope);
        // Cache-bearing attention and GatedDelta prefill must retain the
        // scheduler B1 row morphology for affine4 and affine8. Their B=N state
        // is numerically close but not exact, and the difference is amplified
        // by subsequent tensor verification.
        let _batch_stable_prefill_state =
            (mode == crate::models::dflash2::DFlash2TargetForwardMode::Prefill && batch_width > 1)
                .then(crate::nn::batch_stable_qmm::context_scope);
        if is_verify
            && verify_width > 1
            && !crate::models::qwen3_5::speculative::dflash2_exact_batched_verify_shape_executable(
                self.exact_batched_verify_profile,
                batch_width,
                verify_width,
            )
        {
            return Err(anyhow!(
                "Qwen35 DFlash2 exact verify is not qualified for shape {:?}",
                input_dims
            ));
        }
        // Exact DFlash2 verification must preserve the ordinary decode Q=1
        // accumulation tree. The speculative verify QMM candidate is
        // intentionally not armed here; the position- and product-stable
        // routes below provide that contract for the batched verify block.
        let _position_stable_linear = mode
            .requires_position_stability()
            .then(crate::nn::position_stable_linear::scope);
        let _position_stable_qmm = mode
            .requires_position_stability()
            .then(crate::nn::position_stable_qmm::scope);
        let _dflash2_bulk_attention = mode
            .requires_position_stability()
            .then(crate::nn::position_stable_qmm::dflash2_bulk_attention_scope);
        let affine8_wide_tiling = mode.is_verify()
            && verify_width == 3
            && self.exact_batched_verify_profile
                == super::speculative::ExactBatchedVerifyProfile::Affine8Dense;
        let _affine8_wide_qmm =
            affine8_wide_tiling.then(crate::nn::product_stable_qmm::affine8_wide_scope);
        let _product_stable_qmm = (mode.is_verify() && verify_width > 1 && !affine8_wide_tiling)
            .then(crate::nn::product_stable_qmm::scope);
        // Both verify modes keep the whole block batched. Product-stable QMM
        // retains the ordinary Q=1 affine accumulation tree; bulk attention
        // preserves its position-sensitive cache updates, and GatedDelta
        // captures enough replay state to restore an exact accepted prefix.
        // This avoids replaying all decoder layers or quantized projections
        // once per verify token without changing target logits.
        let layer_submit_interval = super::dflash2_lane::layer_submit_interval(
            self.config(),
            self.exact_batched_verify_profile,
            mode,
            usize::try_from(input_ids.shape().as_slice()[0])?,
            verify_width,
        );
        let (hidden, context_hidden) = self.text.forward_with_dflash2_taps_on(
            input_ids,
            image_embeds,
            position_ids,
            cache,
            target_layer_ids,
            layer_submit_interval,
            target,
        )?;
        Ok(crate::models::dflash2::DFlash2TargetOutput {
            hidden,
            context_hidden,
        })
    }
}

fn qwen35_dflash2_target_cache_cost(
    cfg: &Qwen35Config,
) -> crate::models::dflash2::DFlash2TargetCacheCost {
    let positive = |value: i32, field: &str| {
        usize::try_from(value)
            .unwrap_or_else(|_| panic!("validated Qwen3.5 {field} must be non-negative"))
    };
    crate::models::dflash2::DFlash2HybridCacheGeometry {
        layers: positive(cfg.num_hidden_layers, "layer count"),
        full_attention_interval: positive(cfg.full_attention_interval, "full-attention interval"),
        kv_heads: positive(cfg.num_key_value_heads, "KV head count"),
        head_dim: positive(cfg.effective_head_dim(), "head dimension"),
        linear_value_heads: positive(cfg.linear_num_value_heads, "linear value head count"),
        linear_key_heads: positive(cfg.linear_num_key_heads, "linear key head count"),
        linear_key_dim: positive(cfg.linear_key_head_dim, "linear key dimension"),
        linear_value_dim: positive(cfg.linear_value_head_dim, "linear value dimension"),
        linear_conv_kernel: positive(cfg.linear_conv_kernel_dim, "linear convolution width"),
    }
    .cache_cost()
}

impl DenseVlMethods for Qwen35Model {
    fn batched_prefill_vl(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        attention_mask: &mlx::Array,
        linear_attention_mask: &mlx::Array,
        per_row_lens: &[i32],
        per_row_pixel_values: &[Option<&[mlx::Array]>],
        per_row_grid_thw: &[Option<&[(i32, i32, i32)]>],
        image_token_id: i32,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::batched_prefill_vl(
            self,
            input_ids,
            position_ids,
            attention_mask,
            linear_attention_mask,
            per_row_lens,
            per_row_pixel_values,
            per_row_grid_thw,
            image_token_id,
            cache,
            target,
        )
    }

    fn estimate_vision_prefill_tensor_bytes(
        &self,
        pixel_values: &[mlx::Array],
        grid_thw: &[(i32, i32, i32)],
    ) -> crate::Result<usize> {
        anyhow::ensure!(
            pixel_values.len() == grid_thw.len(),
            "Qwen35Model vision peak estimator requires pixel_values.len()={} to equal grid_thw.len()={}",
            pixel_values.len(),
            grid_thw.len()
        );
        anyhow::ensure!(
            self.vision_available(),
            "Qwen35Model vision peak estimator requires a vision encoder"
        );
        let config =
            self.config().vision_config.as_ref().ok_or_else(|| {
                anyhow!("Qwen35Model vision peak estimator requires vision_config")
            })?;
        let merge = usize::try_from(config.spatial_merge_size)
            .map_err(|_| anyhow!("Qwen35Model spatial_merge_size must be positive"))?;
        estimate_transformer_vision_prefill_tensor_bytes(
            pixel_values,
            grid_thw,
            VisionPrefillMemoryProfile {
                hidden_size: usize::try_from(config.hidden_size)
                    .map_err(|_| anyhow!("Qwen35Model vision hidden_size must be positive"))?,
                intermediate_size: usize::try_from(config.intermediate_size).map_err(|_| {
                    anyhow!("Qwen35Model vision intermediate_size must be positive")
                })?,
                num_attention_heads: usize::try_from(config.num_heads)
                    .map_err(|_| anyhow!("Qwen35Model vision num_heads must be positive"))?,
                output_hidden_size: usize::try_from(config.out_hidden_size)
                    .map_err(|_| anyhow!("Qwen35Model vision out_hidden_size must be positive"))?,
                spatial_merge_area: merge.saturating_mul(merge),
                activation_bytes: self.hidden_dtype().byte_size(),
                // The tower's attention is MLX's fused SDPA without a mask.
                attention: crate::core::vision::VisionAttention::FusedSdpa {
                    head_dim: config.head_dim()?,
                },
            },
        )
    }

    fn compute_vision_embeds(
        &self,
        pixel_values: &[mlx::Array],
        grid_thw: &[(i32, i32, i32)],
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::compute_vision_embeds(self, pixel_values, grid_thw, target)
    }

    fn forward_vl_chunk(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&mlx::Array>,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        vision_embeds_slice: Option<&mlx::Array>,
        image_token_id: i32,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::forward_vl_chunk(
            self,
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            vision_embeds_slice,
            image_token_id,
            target,
        )
    }

    fn forward_vl_hidden(
        &self,
        input_ids: &mlx::Array,
        position_ids: &mlx::Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&mlx::Array>,
        cache: Option<&mut [crate::core::cache::layer::LayerCache]>,
        vision_embeds_slice: Option<&mlx::Array>,
        image_token_id: i32,
        target: mlx::StreamOrDevice,
    ) -> crate::Result<mlx::Array> {
        Qwen35Model::forward_vl_hidden(
            self,
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            vision_embeds_slice,
            image_token_id,
            target,
        )
    }
}

#[cfg(test)]
mod tests {
    type ImageGrid = (i32, i32, i32);

    use super::*;
    use crate::nn::AttnKind;
    use mlx::{Array, Dtype};
    use serial_test::serial;

    fn make_cfg() -> Qwen35Config {
        // 4 layers, full_attention_interval=2 → layers {1, 3} are Full.
        Qwen35Config {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: Some(8),
            vocab_size: 1024,
            rms_norm_eps: 1e-6,
            attention_bias: false,
            tie_word_embeddings: true,
            full_attention_interval: 2,
            mtp_num_hidden_layers: 1,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            rope_parameters: super::super::config::RopeParams {
                partial_rotary_factor: 1.0,
                rope_theta: 1e7,
                mrope_section: vec![2, 1, 1],
            },
            vision_config: None,
            max_position_embeddings: 32768,
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn m1_plan_runs_complete_quantized_text_model_and_cached_continuation() -> Result<()> {
        use crate::core::model_input::build_position_ids;
        use crate::nn::{
            Conv1d, Conv1dConfig, DecoderLayer, DecoderLayerConfig, GatedDeltaNet,
            GatedDeltaNetConfig, Mlp, Mrope, RmsNorm, RmsNormGated,
        };
        use ironmlx_core::m1_profile::{M1Device, M1ExecutionPlan};
        let root = std::env::var("MLX_DIR").expect("MLX_DIR");
        mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        // Small, non-zero quantized fixture. Only this private test injects
        // an active plan; production still rejects models outside 27B.
        let mut cfg = make_cfg();
        cfg.hidden_size = 512;
        cfg.intermediate_size = 1024;
        cfg.num_hidden_layers = 1;
        cfg.head_dim = Some(128);
        cfg.linear_num_key_heads = 1;
        cfg.linear_num_value_heads = 2;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.tie_word_embeddings = false;
        cfg.rope_parameters.mrope_section = vec![22, 21, 21];
        let key = mlx::random::key(487)?;
        let random = |shape: &[i32]| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .dtype(Dtype::Bfloat16)
                .scale(0.02)
                .key(&key)
                .sample()?)
        };
        let quant = |n, k| -> Result<Linear> {
            let q =
                mlx::quantization::quantize(&random(&[n, k])?, Some(64), Some(4), "affine", None)?;
            Ok(Linear::new_quant(
                q[0].clone(),
                q[1].clone(),
                Some(q[2].clone()),
                None,
                64,
                4,
            ))
        };
        let ones = |n| mlx::ops::constructors::ones((n,), Dtype::Bfloat16);
        let gcfg = GatedDeltaNetConfig {
            hidden_size: 512,
            num_v_heads: 2,
            num_k_heads: 1,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
        };
        let gdn = GatedDeltaNet::from_components(
            quant(512, 512)?,
            quant(256, 512)?,
            quant(2, 512)?,
            quant(2, 512)?,
            Conv1d::new(
                random(&[512, 4, 1])?,
                None,
                Conv1dConfig {
                    in_channels: 512,
                    out_channels: 512,
                    kernel_size: 4,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: 512,
                },
            ),
            RmsNormGated::new(ones(128)?, 1e-6),
            quant(512, 256)?,
            random(&[2])?,
            ones(2)?,
            gcfg,
        );
        let layer = DecoderLayer::from_components_linear(
            RmsNorm::new(ones(512)?, 1e-6),
            gdn,
            RmsNorm::new(ones(512)?, 1e-6),
            Mlp::from_components(quant(1024, 512)?, quant(1024, 512)?, quant(512, 1024)?),
            DecoderLayerConfig {
                hidden_size: 512,
                intermediate_size: 1024,
                num_heads: 4,
                num_kv_heads: 2,
                head_dim: 128,
                rms_norm_eps: 1e-6,
                attention_bias: false,
                linear_num_value_heads: 2,
                linear_num_key_heads: 1,
                linear_key_head_dim: 128,
                linear_value_head_dim: 128,
                linear_conv_kernel_dim: 4,
            },
        );
        let text = Qwen35TextModel::from_components(
            crate::nn::Embedding::from_components_fp_for_test(random(&[1024, 512])?),
            vec![layer],
            RmsNorm::new(ones(512)?, 1e-6),
            Mrope::new(128, 1e7, 1.0, &[22, 21, 21], true)?,
            cfg,
        );
        let mut model = Qwen35Model::from_components(text, Some(quant(1024, 512)?));
        let bits = |a: &Array| -> Result<Vec<u32>> {
            Ok(mlx::ops::cast::astype(a, Dtype::Float32)?
                .to_vec::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        model.exact_batched_verify_profile =
            crate::models::qwen3_5::speculative::ExactBatchedVerifyProfile::Affine4;
        let run = |model: &Qwen35Model, dflash: bool| -> Result<Vec<Vec<u32>>> {
            let mut cache = model.make_cache(1, 256, Dtype::Bfloat16)?;
            let mut outputs = Vec::new();
            for (start, len) in [(0, 32), (32, 1), (33, 4), (37, 1)] {
                let ids: Vec<u32> = (start..start + len).map(|v| v as u32 + 1).collect();
                let ids: Array = (ids.as_slice(), &[1, len][..]).try_into()?;
                let pos = build_position_ids(start, len)?;
                let _stable = (len == 4).then(crate::nn::product_stable_qmm::scope);
                let y = if dflash {
                    use crate::models::dflash2::{DFlash2Target, DFlash2TargetForwardMode as Mode};
                    let mode = if start == 0 {
                        Mode::Prefill
                    } else if len == 1 {
                        Mode::OrdinaryDecode
                    } else {
                        Mode::GreedyVerify
                    };
                    let out = model.dflash2_forward_target_on(
                        &ids,
                        &pos,
                        Some(&mut cache),
                        &[0],
                        mode,
                        ().into(),
                    )?;
                    model.slice_last_and_project(&out.hidden, None, ().into())?
                } else {
                    model.forward_on(&ids, &pos, None, None, Some(&mut cache), ())?
                };
                outputs.push(bits(&y)?);
            }
            Ok(outputs)
        };
        let baseline = run(&model, false)?;
        let dflash_baseline = run(&model, true)?;
        let mtp_hidden = random(&[1, 4, 512])?;
        let mtp_projection = bits(&model.project_mtp_verify_hidden_on(&mtp_hidden, ())?)?;
        for device in [M1Device::Pro, M1Device::Max] {
            let plan = std::sync::Arc::new(M1ExecutionPlan::resolve(true, Some(device)));
            model.text.m1_plan = Some(plan.clone());
            assert_eq!(
                run(&model, false)?,
                baseline,
                "full text/cache logits {device:?}"
            );
            assert_eq!(
                run(&model, true)?,
                dflash_baseline,
                "DFlash2 target/cache logits {device:?}"
            );
            assert_eq!(
                bits(&model.project_mtp_verify_hidden_on(&mtp_hidden, ())?)?,
                mtp_projection,
                "MTP target projection {device:?}"
            );
            let snapshot = plan.snapshot();
            assert!(
                snapshot.narrow_projection_calls > 0
                    && snapshot.prefill_projection_calls > 0
                    && snapshot.fallback_projection_calls > 0
            );
            assert!(!crate::nn::m1_gpu::active());
        }
        // The production selector must reject this fixture despite having
        // exercised the complete GPU/model wiring under a private test plan.
        model.configure_m1_profile(ironmlx_core::m1_profile::M1ProfileMode::Auto);
        println!(
            "M1_ACTUAL_SELECTOR {:?}",
            crate::core::Model::m1_execution_plan(&model)
                .unwrap()
                .snapshot()
        );
        assert!(!crate::core::Model::m1_execution_plan(&model)
            .unwrap()
            .is_active());
        model.configure_m1_profile(ironmlx_core::m1_profile::M1ProfileMode::Off);
        assert!(crate::core::Model::m1_execution_plan(&model).is_none());
        Ok(())
    }

    #[test]
    fn dflash2_cache_cost_separates_full_attention_growth_from_linear_state() {
        let cost = qwen35_dflash2_target_cache_cost(&make_cfg());

        assert_eq!(cost.bytes_per_token, 128);
        assert_eq!(cost.fixed_bytes_per_sequence, 2_816);
        assert_eq!(cost.request_bytes(10), 4_096);
    }

    #[test]
    fn make_cache_layer_kinds_match_partition() {
        let cfg = make_cfg();
        // Verify partition logic on the config alone first.
        assert_eq!(cfg.layer_kind(0), AttnKind::Linear);
        assert_eq!(cfg.layer_kind(1), AttnKind::Full);
        assert_eq!(cfg.layer_kind(2), AttnKind::Linear);
        assert_eq!(cfg.layer_kind(3), AttnKind::Full);

        let model = Qwen35Model::from_cfg_for_test(cfg);
        let cache = model
            .make_cache(/* batch */ 1, /* cap */ 16, Dtype::Bfloat16)
            .unwrap();
        assert_eq!(cache.len(), 4);
        assert!(
            matches!(cache[0], LayerCache::Linear(_)),
            "layer 0 should be Linear"
        );
        assert!(
            matches!(cache[1], LayerCache::Full(_)),
            "layer 1 should be Full"
        );
        assert!(
            matches!(cache[2], LayerCache::Linear(_)),
            "layer 2 should be Linear"
        );
        assert!(
            matches!(cache[3], LayerCache::Full(_)),
            "layer 3 should be Full"
        );
    }

    #[test]
    fn model_meta_uses_exact_loaded_tensor_bytes() {
        let mut model = Qwen35Model::from_cfg_for_test(make_cfg());
        let fallback = model.model_meta().weight_bytes;
        let affine8_storage_bytes = fallback * 2;

        model.loaded_weight_bytes = Some(affine8_storage_bytes);

        assert_eq!(model.model_meta().weight_bytes, affine8_storage_bytes);
    }

    #[test]
    #[serial(mlx_metal)]
    fn mtp_forward_projects_every_mtp_position() {
        use crate::core::model_input::build_position_ids;
        use crate::nn::{DecoderLayerConfig, Linear, Mtp, MtpConfig, RmsNorm};

        let cfg = make_cfg();
        let model = Qwen35Model::from_cfg_for_test(cfg.clone());
        let layer_cfg = DecoderLayerConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.effective_head_dim(),
            rms_norm_eps: cfg.rms_norm_eps,
            attention_bias: cfg.attention_bias,
            linear_num_value_heads: cfg.linear_num_value_heads,
            linear_num_key_heads: cfg.linear_num_key_heads,
            linear_key_head_dim: cfg.linear_key_head_dim,
            linear_value_head_dim: cfg.linear_value_head_dim,
            linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
        };
        let mtp_cfg = MtpConfig {
            hidden_size: cfg.hidden_size,
            num_mtp_layers: 0,
            layer: layer_cfg,
        };
        let ones = mlx::ops::constructors::ones((cfg.hidden_size,), Dtype::Float32).unwrap();
        let fc_weight =
            mlx::Array::zeros((cfg.hidden_size, 2 * cfg.hidden_size), Dtype::Float32).unwrap();
        let mtp = Mtp::from_components(
            RmsNorm::new(ones.clone(), cfg.rms_norm_eps),
            RmsNorm::new(ones.clone(), cfg.rms_norm_eps),
            Linear::new_fp(fc_weight, None),
            Vec::new(),
            RmsNorm::new(ones, cfg.rms_norm_eps),
            mtp_cfg,
        );

        let hidden = mlx::Array::zeros((1, 2, cfg.hidden_size), Dtype::Float32).unwrap();
        let next_token_ids: mlx::Array = (&[1_i32, 2][..], &[1_i32, 2][..]).try_into().unwrap();
        let position_ids = build_position_ids(0, 2).expect("position ids");

        let out = model
            .mtp_forward_on(
                &mtp,
                &hidden,
                &next_token_ids,
                &position_ids,
                None,
                None,
                (),
            )
            .expect("mtp forward");

        assert_eq!(
            out.hidden_states.shape().as_slice(),
            &[1, 2, cfg.hidden_size]
        );
        assert_eq!(out.logits.shape().as_slice(), &[1, 2, cfg.vocab_size]);
    }

    fn qwen35_checkpoint(env_name: &str) -> Option<std::path::PathBuf> {
        let path = match std::env::var(env_name) {
            Ok(path) => std::path::PathBuf::from(path),
            Err(_) => {
                eprintln!("skip: set {env_name} to a local Qwen3.5 checkpoint");
                return None;
            }
        };
        if !path.exists() {
            eprintln!("skip: {} not found", path.display());
            return None;
        }
        Some(path)
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target checkpoint"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_verify_matches_ordinary_q1_logits_exactly() {
        use crate::core::model_input::build_position_ids;
        use crate::core::Model;
        use crate::models::dflash2::{DFlash2Target, DFlash2TargetForwardMode};

        let Some(model_dir) = qwen35_checkpoint("QWEN38_MODEL") else {
            return;
        };
        let mut loader = crate::core::Loader::open(&model_dir).expect("open Qwen3.8 model");
        let model = Qwen35Model::from_loader_dflash2(&mut loader)
            .expect("load DFlash2-optimized Qwen3.8 model");
        let cap = 32;
        let mut ordinary_cache = model
            .make_cache(1, cap, model.cache_dtype())
            .expect("ordinary cache");
        let mut ordinary_prefix_cache = model
            .make_cache(1, cap, model.cache_dtype())
            .expect("ordinary prefix cache");
        let mut dflash_cache = model
            .make_cache(1, cap, model.cache_dtype())
            .expect("DFlash2 cache");
        let mut sampled_dflash_cache = model
            .make_cache(1, cap, model.cache_dtype())
            .expect("sampled DFlash2 cache");
        let target_layers = [5_usize, 19, 33, 47, 61];

        let prefill: Array = (&[100_u32, 200, 300][..], &[1_i32, 3][..])
            .try_into()
            .expect("prefill ids");
        let prefill_positions = build_position_ids(0, 3).expect("prefill positions");
        let ordinary_first = model
            .forward_on(
                &prefill,
                &prefill_positions,
                None,
                None,
                Some(&mut ordinary_cache),
                (),
            )
            .expect("ordinary prefill");
        let ordinary_prefix_first = model
            .forward_on(
                &prefill,
                &prefill_positions,
                None,
                None,
                Some(&mut ordinary_prefix_cache),
                (),
            )
            .expect("ordinary prefix prefill");
        let dflash_prefill = model
            .dflash2_forward_target_on(
                &prefill,
                &prefill_positions,
                Some(&mut dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::Prefill,
                ().into(),
            )
            .expect("DFlash2 prefill");
        let sampled_dflash_prefill = model
            .dflash2_forward_target_on(
                &prefill,
                &prefill_positions,
                Some(&mut sampled_dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::Prefill,
                ().into(),
            )
            .expect("sampled DFlash2 prefill");
        let dflash_last_hidden = mlx::ops::indexing::slice_strided(
            &dflash_prefill.hidden,
            &[0_i32, 2, 0][..],
            &[1_i32, 3, model.config().hidden_size][..],
            &[1_i32, 1, 1][..],
        )
        .expect("slice DFlash2 last prefill hidden");
        let dflash_first = model
            .dflash2_project_hidden_on(&dflash_last_hidden, ().into())
            .expect("DFlash2 first logits");
        let sampled_dflash_last_hidden = mlx::ops::indexing::slice_strided(
            &sampled_dflash_prefill.hidden,
            &[0_i32, 2, 0][..],
            &[1_i32, 3, model.config().hidden_size][..],
            &[1_i32, 1, 1][..],
        )
        .expect("slice sampled DFlash2 last prefill hidden");
        let sampled_dflash_first = model
            .dflash2_project_hidden_on(&sampled_dflash_last_hidden, ().into())
            .expect("sampled DFlash2 first logits");
        mlx::transforms::eval(&[
            &ordinary_first,
            &ordinary_prefix_first,
            &dflash_first,
            &sampled_dflash_first,
        ])
        .expect("evaluate prefill logits");
        assert_array_exact(&ordinary_first, &ordinary_prefix_first, "ordinary prefill");
        assert_array_exact(&ordinary_first, &dflash_first, "DFlash2 prefill");
        assert_array_exact(
            &ordinary_first,
            &sampled_dflash_first,
            "sampled DFlash2 prefill",
        );

        let verify_ids = [400_u32, 500, 600, 700];
        let mut ordinary_logits = Vec::with_capacity(verify_ids.len());
        for (index, &token) in verify_ids.iter().enumerate() {
            let input: Array = (&[token][..], &[1_i32, 1][..])
                .try_into()
                .expect("ordinary verify input");
            let positions = build_position_ids(3 + index as i32, 1).expect("verify position");
            let logits = model
                .forward_on(
                    &input,
                    &positions,
                    None,
                    None,
                    Some(&mut ordinary_cache),
                    (),
                )
                .expect("ordinary Q=1 verify");
            mlx::transforms::eval(&[&logits]).expect("evaluate ordinary Q=1 logits");
            ordinary_logits.push(logits);
        }
        let ordinary_refs = ordinary_logits.iter().collect::<Vec<_>>();
        let ordinary_logits = mlx::ops::shape::concatenate(&ordinary_refs, 1)
            .expect("concatenate ordinary verify logits");

        let dflash_snapshots = dflash_cache
            .iter()
            .map(|layer| {
                layer
                    .dflash2_transaction_snapshot()
                    .expect("capture zero-copy DFlash2 transaction snapshot")
            })
            .collect::<Vec<_>>();
        for layer in &mut dflash_cache {
            layer
                .begin_speculative_prefix_capture()
                .expect("begin DFlash2 prefix capture");
        }
        let verify: Array = (&verify_ids[..], &[1_i32, verify_ids.len() as i32][..])
            .try_into()
            .expect("DFlash2 verify ids");
        let verify_positions =
            build_position_ids(3, verify_ids.len() as i32).expect("DFlash2 verify positions");
        let dflash_verify = model
            .dflash2_forward_target_on(
                &verify,
                &verify_positions,
                Some(&mut dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::GreedyVerify,
                ().into(),
            )
            .expect("DFlash2 sequence-stable verify");
        let dflash_logits = model
            .dflash2_project_hidden_on(&dflash_verify.hidden, ().into())
            .expect("DFlash2 verify logits");
        mlx::transforms::eval(&[&ordinary_logits, &dflash_logits]).expect("evaluate verify logits");
        assert_array_exact(&ordinary_logits, &dflash_logits, "DFlash2 verify");

        let sampled_dflash_snapshots = sampled_dflash_cache
            .iter()
            .map(|layer| {
                layer
                    .dflash2_transaction_snapshot()
                    .expect("capture sampled zero-copy DFlash2 transaction snapshot")
            })
            .collect::<Vec<_>>();
        for layer in &mut sampled_dflash_cache {
            layer
                .begin_speculative_prefix_capture()
                .expect("begin sampled DFlash2 prefix capture");
        }
        let sampled_dflash_verify = model
            .dflash2_forward_target_on(
                &verify,
                &verify_positions,
                Some(&mut sampled_dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::SampledVerify,
                ().into(),
            )
            .expect("sampled DFlash2 verify");
        let sampled_dflash_logits = model
            .dflash2_project_hidden_on(&sampled_dflash_verify.hidden, ().into())
            .expect("sampled DFlash2 verify logits");
        mlx::transforms::eval(&[&ordinary_logits, &sampled_dflash_logits])
            .expect("evaluate sampled verify logits");
        assert_array_exact(
            &ordinary_logits,
            &sampled_dflash_logits,
            "sampled DFlash2 verify",
        );

        for (index, &token) in verify_ids[..2].iter().enumerate() {
            let input: Array = (&[token][..], &[1_i32, 1][..])
                .try_into()
                .expect("ordinary prefix verify input");
            let positions =
                build_position_ids(3 + index as i32, 1).expect("ordinary prefix verify position");
            let logits = model
                .forward_on(
                    &input,
                    &positions,
                    None,
                    None,
                    Some(&mut ordinary_prefix_cache),
                    (),
                )
                .expect("ordinary accepted-prefix verify");
            mlx::transforms::eval(&[&logits]).expect("evaluate accepted-prefix logits");
        }
        model
            .dflash2_restore_target_prefix_on(&mut dflash_cache, &dflash_snapshots, 2, ().into())
            .expect("restore accepted DFlash2 prefix");
        model
            .dflash2_restore_target_prefix_on(
                &mut sampled_dflash_cache,
                &sampled_dflash_snapshots,
                2,
                ().into(),
            )
            .expect("restore accepted sampled DFlash2 prefix");

        let correction: Array = (&[800_u32][..], &[1_i32, 1][..])
            .try_into()
            .expect("correction input");
        let correction_position = build_position_ids(5, 1).expect("correction position");
        let ordinary_correction = model
            .forward_on(
                &correction,
                &correction_position,
                None,
                None,
                Some(&mut ordinary_prefix_cache),
                (),
            )
            .expect("ordinary correction");
        let dflash_correction = model
            .dflash2_forward_target_on(
                &correction,
                &correction_position,
                Some(&mut dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::GreedyVerify,
                ().into(),
            )
            .expect("DFlash2 correction");
        let dflash_correction = model
            .dflash2_project_hidden_on(&dflash_correction.hidden, ().into())
            .expect("DFlash2 correction logits");
        let sampled_dflash_correction = model
            .dflash2_forward_target_on(
                &correction,
                &correction_position,
                Some(&mut sampled_dflash_cache),
                &target_layers,
                DFlash2TargetForwardMode::SampledVerify,
                ().into(),
            )
            .expect("sampled DFlash2 correction");
        let sampled_dflash_correction = model
            .dflash2_project_hidden_on(&sampled_dflash_correction.hidden, ().into())
            .expect("sampled DFlash2 correction logits");
        mlx::transforms::eval(&[
            &ordinary_correction,
            &dflash_correction,
            &sampled_dflash_correction,
        ])
        .expect("evaluate correction logits");
        assert_array_exact(
            &ordinary_correction,
            &dflash_correction,
            "DFlash2 restored prefix continuation",
        );
        assert_array_exact(
            &ordinary_correction,
            &sampled_dflash_correction,
            "sampled DFlash2 restored prefix continuation",
        );
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target checkpoint"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_q2_q4_q8_q16_full_accept_matches_ordinary_state() {
        use crate::core::model_input::build_position_ids;
        use crate::core::Model;
        use crate::models::dflash2::{DFlash2Target, DFlash2TargetForwardMode, DFlash2VerifyPlan};

        let Some(model_dir) = qwen35_checkpoint("QWEN38_MODEL") else {
            return;
        };
        let mut loader = crate::core::Loader::open(&model_dir).expect("open Qwen3.8 model");
        let model = Qwen35Model::from_loader_dflash2(&mut loader)
            .expect("load DFlash2-optimized Qwen3.8 model");
        let capabilities = model.dflash2_verify_capabilities();
        let target_layers = [5_usize, 19, 33, 47, 61];
        let verify_seed = [
            400_u32, 500, 600, 700, 800, 900, 1_000, 1_100, 1_200, 1_300, 1_400, 1_500, 1_600,
            1_700, 1_800, 1_900,
        ];

        for verify_width in [2_usize, 4, 8, 16] {
            if DFlash2VerifyPlan::build(&capabilities, 1, verify_width - 1).is_err() {
                eprintln!(
                    "skip B1/Q{verify_width}: profile {} does not advertise it",
                    capabilities.profile
                );
                continue;
            }
            for mode in [
                DFlash2TargetForwardMode::GreedyVerify,
                DFlash2TargetForwardMode::SampledVerify,
            ] {
                let cap = 32;
                let mut ordinary_cache = model
                    .make_cache(1, cap, model.cache_dtype())
                    .expect("ordinary cache");
                let mut dflash_cache = model
                    .make_cache(1, cap, model.cache_dtype())
                    .expect("DFlash2 cache");
                let prefill: Array = (&[100_u32, 200, 300][..], &[1_i32, 3][..])
                    .try_into()
                    .expect("prefill ids");
                let prefill_positions = build_position_ids(0, 3).expect("prefill positions");
                model
                    .forward_on(
                        &prefill,
                        &prefill_positions,
                        None,
                        None,
                        Some(&mut ordinary_cache),
                        (),
                    )
                    .expect("ordinary prefill");
                model
                    .dflash2_forward_target_on(
                        &prefill,
                        &prefill_positions,
                        Some(&mut dflash_cache),
                        &target_layers,
                        DFlash2TargetForwardMode::Prefill,
                        ().into(),
                    )
                    .expect("DFlash2 prefill");

                let verify_ids = &verify_seed[..verify_width];
                let mut ordinary_logits = Vec::with_capacity(verify_width);
                for (index, &token) in verify_ids.iter().enumerate() {
                    let input: Array = (&[token][..], &[1_i32, 1][..])
                        .try_into()
                        .expect("ordinary verify input");
                    let positions =
                        build_position_ids(3 + index as i32, 1).expect("verify position");
                    ordinary_logits.push(
                        model
                            .forward_on(
                                &input,
                                &positions,
                                None,
                                None,
                                Some(&mut ordinary_cache),
                                (),
                            )
                            .expect("ordinary Q1 verify"),
                    );
                }
                let ordinary_refs = ordinary_logits.iter().collect::<Vec<_>>();
                let ordinary_logits = mlx::ops::shape::concatenate(&ordinary_refs, 1)
                    .expect("concatenate ordinary logits");
                let verify: Array = (verify_ids, &[1_i32, verify_width as i32][..])
                    .try_into()
                    .expect("DFlash2 verify ids");
                let verify_positions =
                    build_position_ids(3, verify_width as i32).expect("DFlash2 verify positions");
                let dflash_verify = model
                    .dflash2_forward_target_on(
                        &verify,
                        &verify_positions,
                        Some(&mut dflash_cache),
                        &target_layers,
                        mode,
                        ().into(),
                    )
                    .expect("DFlash2 verify");
                let dflash_logits = model
                    .dflash2_project_hidden_on(&dflash_verify.hidden, ().into())
                    .expect("DFlash2 verify projection");
                mlx::transforms::eval(&[&ordinary_logits, &dflash_logits])
                    .expect("evaluate verify logits");
                assert_array_exact(
                    &ordinary_logits,
                    &dflash_logits,
                    &format!("{mode:?} B1/Q{verify_width} full-chain verify"),
                );

                let continuation: Array = (&[2_000_u32][..], &[1_i32, 1][..])
                    .try_into()
                    .expect("continuation input");
                let continuation_position =
                    build_position_ids(3 + verify_width as i32, 1).expect("continuation position");
                let ordinary_continuation = model
                    .forward_on(
                        &continuation,
                        &continuation_position,
                        None,
                        None,
                        Some(&mut ordinary_cache),
                        (),
                    )
                    .expect("ordinary continuation");
                let dflash_continuation = model
                    .dflash2_forward_target_on(
                        &continuation,
                        &continuation_position,
                        Some(&mut dflash_cache),
                        &target_layers,
                        DFlash2TargetForwardMode::OrdinaryDecode,
                        ().into(),
                    )
                    .and_then(|output| model.dflash2_project_hidden_on(&output.hidden, ().into()))
                    .expect("DFlash2 continuation");
                mlx::transforms::eval(&[&ordinary_continuation, &dflash_continuation])
                    .expect("evaluate continuation logits");
                assert_array_exact(
                    &ordinary_continuation,
                    &dflash_continuation,
                    &format!("{mode:?} B1/Q{verify_width} accepted-state continuation"),
                );
            }
        }
    }

    fn repeat_rank3_row(row: &Array, batch: i32) -> Array {
        let rows = std::iter::repeat_n(row, batch as usize).collect::<Vec<_>>();
        mlx::ops::shape::concatenate(&rows, 0).expect("repeat rank-3 row")
    }

    fn slice_rank3_row(array: &Array, row: i32) -> Array {
        let dims = array.shape();
        let dims = dims.as_slice();
        assert_eq!(dims.len(), 3, "expected rank-3 array");
        mlx::ops::indexing::slice(
            array,
            &[row, 0_i32, 0_i32][..],
            &[row + 1, dims[1], dims[2]][..],
        )
        .expect("slice rank-3 row")
    }

    fn assert_array_exact(reference: &Array, candidate: &Array, label: &str) {
        let reference = mlx::ops::cast::astype(reference, Dtype::Float32)
            .expect("cast reference")
            .to_vec::<f32>()
            .expect("read reference");
        let candidate = mlx::ops::cast::astype(candidate, Dtype::Float32)
            .expect("cast candidate")
            .to_vec::<f32>()
            .expect("read candidate");
        assert_eq!(reference, candidate, "{label}");
    }

    #[test]
    #[ignore = "loads full local Qwen3.5 main and MTP checkpoints"]
    fn qwen35_product_stable_mtp_batched_matches_b1_rows_exactly() {
        let Some(model_dir) = qwen35_checkpoint("QWEN35_MODEL") else {
            return;
        };
        let Some(mtp_dir) = qwen35_checkpoint("QWEN35_MTP_MODEL") else {
            return;
        };
        let loader = crate::core::Loader::open(&model_dir).expect("open Qwen3.5 model");
        let model = Qwen35Model::from_loader(&loader).expect("load Qwen3.5 model");
        let mtp_loader = crate::core::Loader::open(&mtp_dir).expect("open Qwen3.5 MTP");
        let mtp = model.load_mtp_head(&mtp_loader).expect("load Qwen3.5 MTP");
        let key = mlx::random::key(20260729).expect("random key");
        let hidden_row = mlx::random::normal()
            .shape((1_i32, 1_i32, model.config().hidden_size))
            .dtype(model.hidden_dtype())
            .key(&key)
            .sample()
            .expect("sample hidden row");
        let token_row: Array = (&[100_u32][..], &[1_i32, 1_i32][..])
            .try_into()
            .expect("token row");
        let position_row =
            crate::core::model_input::build_position_ids(0, 1).expect("position row");
        let reference = model
            .mtp_forward_on(
                &mtp,
                &hidden_row,
                &token_row,
                &position_row,
                None,
                None,
                mlx::StreamOrDevice::default(),
            )
            .expect("B1 MTP reference");

        for batch in [2_i32, 4, 8] {
            let hidden = repeat_rank3_row(&hidden_row, batch);
            let token_values = vec![100_u32; batch as usize];
            let tokens: Array = (&token_values[..], &[batch, 1_i32][..])
                .try_into()
                .expect("batched tokens");
            let positions =
                mlx::ops::shape::broadcast_to(&position_row, &[3_i32, batch, 1_i32][..])
                    .expect("batched positions");
            let candidate = model
                .mtp_forward_on(
                    &mtp,
                    &hidden,
                    &tokens,
                    &positions,
                    None,
                    None,
                    mlx::StreamOrDevice::default(),
                )
                .expect("batched product-stable MTP");
            mlx::transforms::eval(&[
                &reference.hidden_states,
                &reference.logits,
                &candidate.hidden_states,
                &candidate.logits,
            ])
            .expect("evaluate MTP outputs");

            for row in 0..batch {
                assert_array_exact(
                    &reference.hidden_states,
                    &slice_rank3_row(&candidate.hidden_states, row),
                    &format!("B{batch} row {row} hidden state diverged from B1"),
                );
                assert_array_exact(
                    &reference.logits,
                    &slice_rank3_row(&candidate.logits, row),
                    &format!("B{batch} row {row} logits diverged from B1"),
                );
            }
        }
    }

    /// Integration test: text-only `forward_vl` (pixel_values=None) must produce
    /// output numerically identical to `forward_on`.
    ///
    /// Run with:
    /// ```
    /// QWEN35_MODEL=<path> cargo test -p ironmlx-lm --lib --release forward_vl_text_only_matches_forward_on -- --ignored
    /// ```
    #[test]
    #[ignore] // real-model heavy
    fn forward_vl_text_only_matches_forward_on() {
        use crate::core::model_input::build_position_ids;
        use crate::core::Loader;

        let env = std::env::var("QWEN35_MODEL").expect("QWEN35_MODEL not set");
        let loader =
            Loader::open_multimodal(std::path::Path::new(&env)).expect("loader open_multimodal");
        let model = Qwen35Model::from_loader(&loader).expect("model");

        let input_ids: mlx::Array = (&[100_i32, 101, 102][..], &[1_i32, 3][..])
            .try_into()
            .expect("input_ids");
        let pos = build_position_ids(0, 3).expect("build_position_ids");

        // text-only path via forward_on
        let logits_a = model
            .forward_on(&input_ids, &pos, None, None, None, ())
            .expect("forward_on");

        // forward_vl with pixel_values=None must be numerically identical
        let logits_b = model
            .forward_vl(
                &input_ids,
                &pos,
                None,
                None,
                None,
                None,
                None,
                crate::core::model_input::IMAGE_TOKEN_ID,
                (),
            )
            .expect("forward_vl text-only");

        // Compute max absolute difference
        let diff = mlx::ops::subtract(&logits_a, &logits_b).expect("subtract");
        let abs_diff = mlx::ops::abs(&diff).expect("abs");
        let max_diff_arr = mlx::ops::max(&abs_diff, mlx::ops::All, false).expect("max");
        let max_diff_f32: Vec<f32> = mlx::ops::astype(&max_diff_arr, mlx::Dtype::Float32)
            .expect("astype")
            .to_vec()
            .expect("to_vec");
        let max_diff = max_diff_f32[0];

        assert!(
            max_diff < 1e-5,
            "forward_vl text-only diverged from forward_on: max_diff={max_diff}"
        );
    }

    /// Integration test: text-only batch (all per_row_pv = None) →
    /// `batched_prefill_vl` must be byte-equal to `batched_prefill` because
    /// the vision path is fully skipped when no row carries pixel_values.
    ///
    /// Run with:
    /// ```
    /// IRONMLX_MODEL_DIR=<path> cargo test -p ironmlx-lm --lib \
    ///   batched_prefill_vl_text_only_matches_batched_prefill -- --nocapture
    /// ```
    #[test]
    #[ignore] // real-model heavy: needs IRONMLX_MODEL_DIR
    fn batched_prefill_vl_text_only_matches_batched_prefill() {
        use crate::core::model_input::{
            build_batch_attention_mask, build_batch_linear_mask, build_position_ids_batched,
            IMAGE_TOKEN_ID,
        };
        use crate::core::Loader;

        let model_dir = std::env::var("IRONMLX_MODEL_DIR")
            .or_else(|_| {
                let glob = format!(
                    "{}/.ironmlx/models/huggingface/mlx-community--Qwen3.5-4B-MLX-4bit/snapshots",
                    std::env::var("HOME").unwrap()
                );
                let entries = std::fs::read_dir(&glob).map_err(|e| e.to_string())?;
                let first = entries
                    .filter_map(|e| e.ok())
                    .next()
                    .ok_or_else(|| "no snapshot dir".to_string())?;
                Ok::<String, String>(first.path().to_string_lossy().into_owned())
            })
            .expect("model dir");
        let model_path = std::path::PathBuf::from(model_dir);

        let loader = Loader::open(&model_path).expect("Loader::open");
        let model = Qwen35Model::from_loader(&loader).expect("Qwen35Model::from_loader");

        let prompt_lens = vec![5_i32, 4_i32];
        let max_len = 5_i32;
        let b = prompt_lens.len() as i32;

        // Build input_ids [B=2, max_len=5] right-padded
        let mut flat: Vec<i32> = vec![0; (b * max_len) as usize];
        flat[0..5].copy_from_slice(&[1_i32, 2, 3, 4, 5]);
        flat[5..9].copy_from_slice(&[10, 11, 12, 13]);
        // flat[9] stays 0 (pad)
        let input_ids: Array = (&flat[..], &[b, max_len][..]).try_into().unwrap();

        let position_ids = build_position_ids_batched(&prompt_lens, max_len).unwrap();
        let attention_mask =
            build_batch_attention_mask(&prompt_lens, max_len, Dtype::Bfloat16).unwrap();
        let linear_mask = build_batch_linear_mask(&prompt_lens, max_len).unwrap();

        let mut cache_a = model.make_cache(b, max_len, Dtype::Bfloat16).unwrap();
        let mut cache_b = model.make_cache(b, max_len, Dtype::Bfloat16).unwrap();

        let logits_baseline = model
            .batched_prefill(
                &input_ids,
                &position_ids,
                &attention_mask,
                &linear_mask,
                &prompt_lens,
                Some(&mut cache_a),
                (),
            )
            .unwrap();

        let per_row_pv: Vec<Option<&[Array]>> = vec![None, None];
        let per_row_grids: Vec<Option<&[ImageGrid]>> = vec![None, None];
        let logits_vl = model
            .batched_prefill_vl(
                &input_ids,
                &position_ids,
                &attention_mask,
                &linear_mask,
                &prompt_lens,
                &per_row_pv,
                &per_row_grids,
                IMAGE_TOKEN_ID,
                Some(&mut cache_b),
                (),
            )
            .unwrap();

        let a: Vec<f32> = mlx::ops::astype(&logits_baseline, Dtype::Float32)
            .unwrap()
            .to_vec()
            .unwrap();
        let b_vec: Vec<f32> = mlx::ops::astype(&logits_vl, Dtype::Float32)
            .unwrap()
            .to_vec()
            .unwrap();

        assert_eq!(a.len(), b_vec.len(), "logits length");
        for (i, (av, bv)) in a.iter().zip(b_vec.iter()).enumerate() {
            assert_eq!(av, bv, "logits[{i}] differ: {av} vs {bv}");
        }
    }
}

#[cfg(test)]
mod per_row_slice_tests {
    use super::*;

    #[test]
    fn per_row_slice_last_uniform_pick() {
        // hidden [2, 4, 3] with deterministic values: hidden[i, j, c] = (i*4 + j)*3 + c.
        let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
        let hidden: Array = (&data[..], (2_i32, 4_i32, 3_i32))
            .try_into()
            .expect("hidden try_into");
        // Pick last positions [3, 3] (the same column = degenerate per-row case).
        let out = per_row_slice_last(&hidden, &[3, 3], ()).expect("per_row_slice_last");
        assert_eq!(out.shape().as_slice(), &[2, 1, 3]);
        // Row 0 last (j=3): values 9,10,11
        // Row 1 last (j=3): values 21,22,23
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert_eq!(v, vec![9.0, 10.0, 11.0, 21.0, 22.0, 23.0]);
    }

    #[test]
    fn per_row_slice_last_ragged_pick() {
        // hidden [2, 4, 3] same as above.
        let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
        let hidden: Array = (&data[..], (2_i32, 4_i32, 3_i32))
            .try_into()
            .expect("hidden try_into");
        // Row 0 last position = 1 (only 2 real tokens); row 1 last position = 3 (all 4).
        let out = per_row_slice_last(&hidden, &[1, 3], ()).expect("per_row_slice_last ragged");
        assert_eq!(out.shape().as_slice(), &[2, 1, 3]);
        // Row 0 j=1: values 3,4,5
        // Row 1 j=3: values 21,22,23
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert_eq!(v, vec![3.0, 4.0, 5.0, 21.0, 22.0, 23.0]);
    }

    #[test]
    fn per_row_slice_last_invalid_args_return_err() {
        let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
        let hidden: Array = (&data[..], (2_i32, 4_i32, 3_i32))
            .try_into()
            .expect("hidden try_into");
        // len mismatch (3 vs batch=2)
        let r1 = per_row_slice_last(&hidden, &[0, 1, 2], ());
        assert!(r1.is_err(), "len mismatch must Err");
        // negative position
        let r2 = per_row_slice_last(&hidden, &[-1, 1], ());
        assert!(r2.is_err(), "negative position must Err");
        // position >= s (s=4)
        let r3 = per_row_slice_last(&hidden, &[0, 4], ());
        assert!(r3.is_err(), "out-of-range position must Err");
    }
}
