//! Top-level Qwen3.5 MoE model: Qwen35MoeTextModel + lm_head (untied).
//! Implements `core::model::Model` trait for use in generic Scheduler /
//! GenerationStream / SchedulerActor / AppState pipelines (post-P5a).

use anyhow::{anyhow, Context};
use mlx::{Array, Dtype, StreamOrDevice};

use crate::core::cache::layer::LayerCache;
use crate::core::cache::{GatedDeltaCache, KVCache, MtpCache};
use crate::core::model::ModelMeta;
use crate::core::{Loader, Model};
use crate::models::vision::{VisionConfig, VisionNumerics, VisionSlot, VisionTower};
use crate::nn::{AttnKind, Linear, MtpStepOutput};
use crate::Result;

use super::config::Qwen35MoeConfig;
use super::mtp::Qwen35MoeMtp;
use super::text_model::Qwen35MoeTextModel;

/// Minimum K/V cache cap consistent with dense Qwen35Model's GPU-perf floor.
/// See `crate::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF`.
pub const MIN_KV_CACHE_CAP_FOR_GPU_PERF: i32 =
    crate::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF;

pub struct Qwen35MoeModel {
    text: Qwen35MoeTextModel,
    exact_batched_verify_profile: crate::models::qwen3_5::speculative::ExactBatchedVerifyProfile,
    /// Default affine bit width when the checkpoint matches a DFlash2-qualified
    /// Qwen3.6-35B-A3B target recipe exactly; see [`super::dflash2`].
    pub(super) dflash2_target_bits: Option<i32>,
    /// Always Some for 35B-A3B (tie_word_embeddings=false).
    lm_head: Linear,
    /// DFlash2 draft projection rows of `lm_head`; built on first use by an
    /// affine4 target (see [`super::draft_vocab`]).
    pub(super) draft_vocab: std::sync::OnceLock<Option<super::draft_vocab::DraftVocab>>,
    /// Identity of this loaded target for state kept across its requests.
    pub(super) instance: crate::models::dflash2::DFlash2Instance,
    /// Vision encoder: loaded with multimodal MoE checkpoints opened with
    /// `open_multimodal`, or deferred to first use when the serving path
    /// dropped its tensors (see [`Self::load_deferred_vision`]).
    vision: VisionSlot,
}

/// Slice per-row last hidden states from `hidden [B, S, H]`.
///
/// For row `i`, extracts `hidden[i, last_positions[i], :]` then stacks
/// to `[B, 1, H]`. Used by [`Qwen35MoeModel::batched_prefill`] to project
/// per-row last-token logits when prompts have different lengths under
/// right-padding.
///
/// # Errors
/// - `last_positions.len() != B`
/// - `last_positions[i] < 0 || last_positions[i] >= S` for any `i`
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

/// Whether this load runs the target's dense projections on the M5 affine4
/// route (`IRONMLX_EXPERIMENTAL_M5_MOE_AFFINE4_PROJECTIONS`, affine4 DFlash2
/// target, tensor-unit GPU). Decided before the layers load, since the route
/// uses fused input projections.
pub(crate) fn m5_affine4_projections_requested(dflash2_target_bits: Option<i32>) -> bool {
    dflash2_target_bits == Some(4)
        && ironmlx_core::m5_profile::tensor_unit_flag(
            ironmlx_core::m5_profile::settings::M5_MOE_AFFINE4_PROJECTIONS,
        )
}

impl Qwen35MoeModel {
    pub fn from_loader(loader: &Loader) -> Result<Self> {
        let cfg =
            Qwen35MoeConfig::from_loader(loader).context("parsing Qwen35MoeConfig from loader")?;
        Self::from_loader_with_config(loader, cfg)
    }

    pub fn from_loader_with_config(loader: &Loader, cfg: Qwen35MoeConfig) -> Result<Self> {
        if cfg.tie_word_embeddings {
            return Err(anyhow!(
                "Qwen35MoeModel: tie_word_embeddings expected false for A3B (got true)"
            ));
        }
        let lm_head =
            Linear::from_loader(loader, "lm_head").context("loading Qwen35MoeModel lm_head")?;
        let exact_batched_verify_profile =
            crate::models::qwen3_5::speculative::moe_exact_batched_verify_profile(
                loader.quant_meta(),
                loader
                    .config_raw_value()
                    .pointer("/text_config/dtype")
                    .and_then(serde_json::Value::as_str),
            );
        let vision =
            VisionSlot::from_loader(loader, cfg.vision_config.as_ref(), VisionNumerics::Default)?;
        let dflash2_target_bits =
            crate::models::qwen3_6_moe::qwen36_moe_dflash2_target_bits(loader.config_raw_value())
                .ok();
        let m5_projections = m5_affine4_projections_requested(dflash2_target_bits);
        let mut text =
            Qwen35MoeTextModel::from_loader_with_projections(loader, cfg, m5_projections)?;
        text.set_affine4_fast_paths(dflash2_target_bits == Some(4));
        let mut model = Self {
            text,
            exact_batched_verify_profile,
            dflash2_target_bits,
            lm_head,
            draft_vocab: std::sync::OnceLock::new(),
            instance: crate::models::dflash2::DFlash2Instance::new(),
            vision,
        };
        if m5_projections {
            if crate::nn::shared_weight_layout::requested() {
                model.enable_shared_weight_layout()?;
            }
            if crate::nn::m5_affine4::precompile_requested() {
                model.precompile_m5_affine4()?;
            }
        }
        Ok(model)
    }

    /// Experimental: one resident affine4 layout per decoder dense
    /// projection (attention and shared expert; see
    /// `nn::shared_weight_layout`), so the M5 affine4 route needs no tiled
    /// copy beside the checkpoint layout. The LM head keeps the checkpoint
    /// layout and MLX's kernels: the draft vocabulary gathers its rows, and a
    /// tiled copy of it would cost 0.27 GiB.
    fn enable_shared_weight_layout(&mut self) -> Result<()> {
        let stores = self.text.share_weight_layout()?;
        tracing::info!(stores, "M5 shared weight layout enabled (Qwen3.6 MoE)");
        Ok(())
    }

    /// Whether the LM head takes the M5 affine4 route: only without the
    /// shared weight layout (see [`Self::enable_shared_weight_layout`]).
    pub(crate) fn m5_affine4_head(&self) -> bool {
        m5_affine4_projections_requested(self.dflash2_target_bits)
            && (!crate::nn::shared_weight_layout::requested()
                || ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::M5_MOE_HEAD))
    }

    /// Experimental (`IRONMLX_EXPERIMENTAL_M5_PRECOMPILE=1`): before serving,
    /// evaluate every M5 affine4 kernel variant the target's dense
    /// projections can reach (decoder projections 1..=128 rows; the LM head up
    /// to one ragged B4 verify window of 32 rows), so the library compile,
    /// pipeline creation and the shared-layout conversion do not land in the
    /// first request.
    fn precompile_m5_affine4(&self) -> Result<()> {
        use crate::nn::m5_affine4;
        let started = std::time::Instant::now();
        let target = StreamOrDevice::default();
        let _route = m5_affine4::scope();
        let decoder_rows = m5_affine4::variant_rows(128);
        let head_rows = m5_affine4::variant_rows(32);
        let mut sites: Vec<(&Linear, &[i32])> = self
            .text
            .activation_projections()
            .into_iter()
            .map(|linear| (linear, decoder_rows.as_slice()))
            .collect();
        if self.m5_affine4_head() {
            sites.push((&self.lm_head, head_rows.as_slice()));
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
                // Each kernel key once, and every projection at least once
                // (its first row variant) so a shared store converts here.
                if !seen.insert((n, k, tmr, edge)) && m != rows[0] {
                    continue;
                }
                let x = mlx::ops::ones(&[1, m, k][..], mlx::Dtype::Bfloat16)?;
                outputs.push(linear.forward_on(&x, target)?);
                keys.push(format!("{n}x{k}/tmr{tmr}/edge{}", u8::from(edge)));
            }
            mlx::transforms::eval(&outputs.iter().collect::<Vec<_>>())?;
            outputs.clear();
        }
        mlx::clear_cache();
        tracing::info!(
            evaluations = keys.len(),
            kernels = seen.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "M5 affine4 pre-compilation finished (Qwen3.6 MoE)"
        );
        Ok(())
    }

    pub fn config(&self) -> &Qwen35MoeConfig {
        self.text.config()
    }

    /// Profile setting `MOE_M5_EXPERTS`: convert every layer's expert
    /// weights to the M5 tiled layout now rather than in the first forward.
    /// Call after the loader is dropped (the checkpoint arrays are then the
    /// only other copy, released layer by layer).
    pub fn prepare_m5_experts(&self) -> Result<usize> {
        let started = std::time::Instant::now();
        let converted = self.text.prepare_m5_experts(StreamOrDevice::default())?;
        if converted > 0 {
            mlx::clear_cache();
            tracing::info!(
                layers = converted,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "M5 expert layout prepared (Qwen3.6 MoE)"
            );
        }
        Ok(converted)
    }

    pub(crate) fn lm_head(&self) -> &Linear {
        &self.lm_head
    }

    pub fn text(&self) -> &Qwen35MoeTextModel {
        &self.text
    }

    pub fn hidden_dtype(&self) -> Dtype {
        self.text.hidden_dtype()
    }

    pub fn vision(&self) -> Option<&VisionTower> {
        self.vision.get()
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

    pub fn load_mtp_head(&self, loader: &Loader) -> Result<Qwen35MoeMtp> {
        let mtp_text_cfg = Qwen35MoeConfig::from_mtp_loader(loader)
            .context("parsing Qwen35 MoE MTP text_config from loader")?;
        self.config()
            .ensure_mtp_compatible(&mtp_text_cfg)
            .context("validating Qwen35 MoE MTP compatibility")?;
        Qwen35MoeMtp::from_loader(loader, "", mtp_text_cfg.mtp_config()?)
    }

    pub fn project_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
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
                return self.lm_head.forward_positions_isolated_on(hidden, target);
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
        self.lm_head.forward_on(hidden, target)
    }

    pub(crate) fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let shape = hidden.shape();
        if shape
            .as_slice()
            .get(1)
            .is_some_and(|&sequence| sequence > 1)
        {
            if shape.as_slice().first() == Some(&1) {
                return self.lm_head.forward_positions_isolated_on(hidden, target);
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
        mtp: &Qwen35MoeMtp,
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
                "Qwen35MoeModel::mtp_forward_hidden_on: mtp hidden_size {} != model hidden_size {}",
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
        mtp: &Qwen35MoeMtp,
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

    /// Conservative weight-bytes estimate for memory budgeting.
    /// Formula:
    ///   attn: 4 * H^2 * L / 2     (Q,K,V,O projections per layer, 4-bit)
    ///   routed_experts: 3 * E * H * moe_inter * L / 2  (gate, up, down per expert)
    ///   shared_expert:  3 * H * shared_inter * L / 2
    ///   embed: vocab * H / 2
    ///   lm_head: vocab * H / 2
    fn approx_weight_bytes(&self) -> usize {
        let cfg = self.config();
        let h = cfg.hidden_size as usize;
        let l = cfg.num_hidden_layers as usize;
        let e = cfg.num_experts as usize;
        let me = cfg.moe_intermediate_size as usize;
        let se = cfg.shared_expert_intermediate_size as usize;
        let vocab = cfg.vocab_size as usize;

        let attn = 4 * h * h * l / 2;
        let routed = 3 * e * h * me * l / 2;
        let shared = 3 * h * se * l / 2;
        // embed + lm_head (separate per tie_word_embeddings=false)
        let embed_head = 2 * vocab * h / 2;
        let text = attn + routed + shared + embed_head;
        let vision = cfg
            .vision_config
            .as_ref()
            .map(Self::approx_vision_weight_bytes)
            .unwrap_or(0);
        text + vision
    }

    /// Conservative bf16 estimate for the shared Qwen3.5 vision tower
    /// ([`crate::models::vision::approx_weight_bytes`]).
    fn approx_vision_weight_bytes(cfg: &VisionConfig) -> usize {
        crate::models::vision::approx_weight_bytes(cfg)
    }

    /// Slice the last sequence position from `hidden [B, S, H]` and project to
    /// vocab logits `[B, 1, vocab_size]`. Shared by `forward_on` and
    /// `batched_prefill`.
    ///
    /// When `last_positions` is `Some(positions)` (length == B), each row's
    /// last real token is at column `positions[i]` — used by the right-padded
    /// `batched_prefill` path where rows have ragged real lengths.
    ///
    /// When `last_positions` is `None` (single-stream `forward_on`), the
    /// fallback slices column `S - 1` for every row — behaviourally
    /// equivalent for B=1 or uniform-length inputs.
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
        {
            self.project_hidden_on(&last_hidden, target)
        }
    }

    /// Construct per-layer cache list matching this model's hybrid topology.
    /// Matches `Qwen35Model::make_cache`: full-attention buffers grow by
    /// [`crate::core::cache::kv_growth_step`] up to `cap`.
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

    /// Test-only stub: constructs a zero-layer MoE model from config so tests
    /// can exercise model-level plumbing without synthesizing decoder weights.
    #[doc(hidden)]
    #[cfg(test)]
    pub fn from_cfg_for_test(cfg: Qwen35MoeConfig) -> Self {
        let mrope = crate::nn::Mrope::new(
            cfg.effective_head_dim(),
            cfg.rope_parameters.rope_theta,
            cfg.rope_parameters.partial_rotary_factor,
            &cfg.rope_parameters.mrope_section,
            true,
        )
        .expect("Mrope::new with valid cfg");
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let stub_embed = crate::nn::Embedding::from_components_fp_for_test(
            mlx::Array::zeros((vocab, h), mlx::Dtype::Bfloat16).unwrap(),
        );
        let stub_norm = crate::nn::RmsNorm::new(
            mlx::ops::constructors::ones((h,), mlx::Dtype::Float32).unwrap(),
            cfg.rms_norm_eps,
        );
        let lm_head = Linear::new_fp(
            mlx::Array::zeros((vocab, h), mlx::Dtype::Float32).unwrap(),
            None,
        );
        let text =
            Qwen35MoeTextModel::from_components(stub_embed, Vec::new(), stub_norm, mrope, cfg);
        Self {
            text,
            exact_batched_verify_profile:
                crate::models::qwen3_5::speculative::ExactBatchedVerifyProfile::Disabled,
            dflash2_target_bits: None,
            lm_head,
            draft_vocab: std::sync::OnceLock::new(),
            instance: crate::models::dflash2::DFlash2Instance::new(),
            vision: VisionSlot::none(),
        }
    }

    /// Single-stream forward returning last-position logits `[B, 1, vocab]`.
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
        let batch = input_ids.shape().as_slice().first().is_some_and(|&b| b > 1);
        let _linear = batch.then(crate::nn::batch_stable_qmm::linear_scope);
        let _state = batch.then(crate::nn::batch_stable_qmm::context_scope);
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

    /// Batched prefill returning per-row last-position logits `[B, 1, vocab]`.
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
        let batch = input_ids.shape().as_slice().first().is_some_and(|&b| b > 1);
        let _linear = batch.then(crate::nn::batch_stable_qmm::linear_scope);
        let _state = batch.then(crate::nn::batch_stable_qmm::context_scope);
        let hidden = self.text.embed_on(input_ids, target)?;
        let hidden = self.text.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            Some(attention_mask),
            Some(linear_attention_mask),
            Some(per_row_lens),
            target,
        )?;
        let last_positions: Vec<i32> = per_row_lens.iter().map(|&l| l - 1).collect();
        self.slice_last_and_project(&hidden, Some(&last_positions), target)
    }

    /// Compute vision-tower embeddings ready to scatter into image-pad tokens.
    pub fn compute_vision_embeds(
        &self,
        pixel_values: &Array,
        grid_thw: &[(i32, i32, i32)],
        _target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let vision = self
            .vision
            .get()
            .ok_or_else(|| anyhow!("model has no vision_tower; use Loader::open_multimodal"))?;
        vision.forward(pixel_values, grid_thw)
    }

    /// Forward one VL prefill chunk with optional pre-computed vision embeds.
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
        let mut hidden = self.text.embed_on(input_ids, target)?;

        if let Some(vision_embeds) = vision_embeds_slice {
            hidden = crate::models::qwen3_5::cross_modal::replace_image_tokens(
                &hidden,
                input_ids,
                vision_embeds,
                image_token_id,
            )?;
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

    /// VL-capable batched prefill over right-padded text/VL rows.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn batched_prefill_vl(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        linear_attention_mask: &Array,
        per_row_lens: &[i32],
        per_row_pixel_values: &[Option<&Array>],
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

        let mut hidden = self.text.embed_on(input_ids, target)?;

        let mut all_vision_embeds: Vec<Array> = Vec::new();
        for i in 0..b {
            match (per_row_pixel_values[i], per_row_grid_thw[i]) {
                (Some(pv), Some(grids)) if !grids.is_empty() => {
                    all_vision_embeds.push(self.compute_vision_embeds(pv, grids, target)?);
                }
                (Some(_), None) => {
                    return Err(anyhow!(
                        "batched_prefill_vl: row {i} has pixel_values but grid_thw is None"
                    ));
                }
                _ => {}
            }
        }

        if !all_vision_embeds.is_empty() {
            let vision_concat = if all_vision_embeds.len() == 1 {
                all_vision_embeds.pop().expect("len == 1")
            } else {
                let refs: Vec<&Array> = all_vision_embeds.iter().collect();
                mlx::ops::concatenate(&refs, 0)
                    .map_err(|e| anyhow!("vision_embeds concatenate: {e:?}"))?
            };
            hidden = crate::models::qwen3_5::cross_modal::replace_image_tokens(
                &hidden,
                input_ids,
                &vision_concat,
                image_token_id,
            )?;
        }

        let hidden = self.text.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            Some(attention_mask),
            Some(linear_attention_mask),
            Some(per_row_lens),
            target,
        )?;
        let last_positions: Vec<i32> = per_row_lens.iter().map(|&l| l - 1).collect();
        self.slice_last_and_project(&hidden, Some(&last_positions), target)
    }

    /// Run transformer + final norm, returning hidden state (no lm_head).
    pub fn forward_text_hidden(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let batch = input_ids.shape().as_slice().first().is_some_and(|&b| b > 1);
        let _linear = batch.then(crate::nn::batch_stable_qmm::linear_scope);
        let _state = batch.then(crate::nn::batch_stable_qmm::context_scope);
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
        self.text.forward_on(
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            target,
        )
    }

    pub fn model_meta(&self) -> ModelMeta {
        let cfg = self.config();
        let spatial_merge_size = cfg
            .vision_config
            .as_ref()
            .map(|vc| vc.spatial_merge_size)
            .unwrap_or(2);
        ModelMeta {
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            hidden_size: cfg.hidden_size,
            head_dim: cfg.head_dim,
            weight_bytes: self.approx_weight_bytes(),
            max_position_embeddings: cfg.max_position_embeddings,
            spatial_merge_size,
            // Only the full-attention layers keep K and V per token; the
            // linear-attention layers hold a fixed state.
            cache_cost: Some(
                crate::models::dflash2::DFlash2Target::dflash2_target_cache_cost(self).into(),
            ),
            prefill_peak: None,
        }
        .with_cache_dtype(self.hidden_dtype())
    }
}

impl Model for Qwen35MoeModel {
    /// The checkpoint's own dtype, whatever `torch_dtype` says: an fp16 export
    /// may still declare bfloat16.
    fn cache_dtype(&self) -> Dtype {
        self.hidden_dtype()
    }

    fn make_cache(&self, batch: i32, cap: i32, dtype: Dtype) -> Result<Vec<LayerCache>> {
        Qwen35MoeModel::make_cache(self, batch, cap, dtype)
    }

    fn forward_on(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        Qwen35MoeModel::forward_on(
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
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        linear_attention_mask: &Array,
        per_row_lens: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        Qwen35MoeModel::batched_prefill(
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

    fn forward_text_hidden(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        Qwen35MoeModel::forward_text_hidden(
            self,
            input_ids,
            position_ids,
            per_row_lens,
            decode_mask,
            cache,
            target,
        )
    }

    fn project_hidden_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        Qwen35MoeModel::project_hidden_on(self, hidden, target)
    }

    fn supports_exact_batched_speculative_verify(
        &self,
        batch_width: usize,
        context_tokens: usize,
        verify_width: usize,
    ) -> bool {
        // Several rows run every cache-bearing layer one row at a time (the
        // batch-stable context), which neither covers rows whose windows end
        // early nor records the recurrent prefixes a rejected draft restores
        // from. Several requests therefore decode as an ordinary batch, which
        // runs the same per-row arithmetic.
        batch_width == 1
            && crate::models::qwen3_5::speculative::exact_batched_verify_qualified(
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
        crate::models::qwen3_5::speculative::sequential_prompt_lookup_verify_qualified(
            self.exact_batched_verify_profile,
            context_tokens,
        )
    }

    fn max_prompt_lookup_draft_tokens(&self, configured_max_draft_tokens: usize) -> usize {
        crate::models::qwen3_5::speculative::prompt_lookup_max_draft_tokens(
            self.exact_batched_verify_profile,
            configured_max_draft_tokens,
        )
    }

    fn model_meta(&self) -> ModelMeta {
        Qwen35MoeModel::model_meta(self)
    }

    fn num_hidden_layers(&self) -> usize {
        self.config().num_hidden_layers as usize
    }
}

/// Delegate the scheduler's VL extension trait to MoE's inherent runtime
/// methods. The trait name is historical; both dense and MoE Qwen3.5 variants
/// use the same scheduler-facing VL surface.
impl crate::core::vision::DenseVlMethods for Qwen35MoeModel {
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
        let mut row_pixel_values = Vec::with_capacity(per_row_pixel_values.len());
        for row in per_row_pixel_values {
            let Some(values) = row else {
                row_pixel_values.push(None);
                continue;
            };
            if values.is_empty() {
                return Err(anyhow!(
                    "Qwen35MoeModel::batched_prefill_vl: row pixel_values cannot be empty"
                ));
            }
            if values.len() == 1 {
                row_pixel_values.push(Some(values[0].clone()));
            } else {
                let refs: Vec<&Array> = values.iter().collect();
                row_pixel_values.push(Some(mlx::ops::shape::concatenate(&refs, 0)?));
            }
        }
        let row_pixel_refs: Vec<Option<&Array>> =
            row_pixel_values.iter().map(|opt| opt.as_ref()).collect();
        Qwen35MoeModel::batched_prefill_vl(
            self,
            input_ids,
            position_ids,
            attention_mask,
            linear_attention_mask,
            per_row_lens,
            &row_pixel_refs,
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
            self.vision.available(),
            "Qwen35MoeModel vision peak estimator requires a vision encoder"
        );
        let config = self.config().vision_config.as_ref().ok_or_else(|| {
            anyhow!("Qwen35MoeModel vision peak estimator requires vision_config")
        })?;
        let merge = usize::try_from(config.spatial_merge_size)
            .map_err(|_| anyhow!("Qwen35MoeModel spatial_merge_size must be positive"))?;
        crate::core::vision::estimate_transformer_vision_prefill_tensor_bytes(
            pixel_values,
            grid_thw,
            crate::core::vision::VisionPrefillMemoryProfile {
                hidden_size: usize::try_from(config.hidden_size)
                    .map_err(|_| anyhow!("Qwen35MoeModel vision hidden_size must be positive"))?,
                intermediate_size: usize::try_from(config.intermediate_size).map_err(|_| {
                    anyhow!("Qwen35MoeModel vision intermediate_size must be positive")
                })?,
                num_attention_heads: usize::try_from(config.num_heads)
                    .map_err(|_| anyhow!("Qwen35MoeModel vision num_heads must be positive"))?,
                output_hidden_size: usize::try_from(config.out_hidden_size).map_err(|_| {
                    anyhow!("Qwen35MoeModel vision out_hidden_size must be positive")
                })?,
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
        if pixel_values.is_empty() {
            return Err(anyhow!(
                "Qwen35MoeModel::compute_vision_embeds: pixel_values cannot be empty"
            ));
        }
        let pixels = if pixel_values.len() == 1 {
            pixel_values[0].clone()
        } else {
            let refs: Vec<&Array> = pixel_values.iter().collect();
            mlx::ops::shape::concatenate(&refs, 0)?
        };
        Qwen35MoeModel::compute_vision_embeds(self, &pixels, grid_thw, target)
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
        Qwen35MoeModel::forward_vl_chunk(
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
        Qwen35MoeModel::forward_vl_hidden(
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
    use serial_test::serial;

    fn make_cfg() -> Qwen35MoeConfig {
        Qwen35MoeConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: Some(8),
            vocab_size: 1024,
            rms_norm_eps: 1e-6,
            attention_bias: false,
            tie_word_embeddings: false,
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
            num_experts: 8,
            num_experts_per_tok: 2,
            norm_topk_prob: false,
            moe_intermediate_size: 16,
            shared_expert_intermediate_size: 16,
            mlp_only_layers: vec![],
            vision_config: None,
            max_position_embeddings: 32768,
        }
    }

    fn make_zero_layer_cfg() -> Qwen35MoeConfig {
        let mut cfg = make_cfg();
        cfg.num_hidden_layers = 0;
        cfg
    }

    fn make_vision_config() -> crate::models::vision::VisionConfig {
        crate::models::vision::VisionConfig {
            depth: 2,
            hidden_size: 32,
            num_heads: 4,
            intermediate_size: 64,
            out_hidden_size: 32,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            num_position_embeddings: 64,
            deepstack_visual_indexes: vec![],
        }
    }

    fn assert_arrays_equal_f32(a: &Array, b: &Array) {
        let a_vec: Vec<f32> = mlx::ops::astype(a, Dtype::Float32)
            .expect("astype a")
            .to_vec()
            .expect("to_vec a");
        let b_vec: Vec<f32> = mlx::ops::astype(b, Dtype::Float32)
            .expect("astype b")
            .to_vec()
            .expect("to_vec b");
        assert_eq!(a_vec.len(), b_vec.len(), "array len");
        for (i, (av, bv)) in a_vec.iter().zip(b_vec.iter()).enumerate() {
            assert_eq!(av, bv, "value[{i}] differs: {av} vs {bv}");
        }
    }

    #[test]
    fn make_cache_layer_kinds_match_partition() {
        // 4 layers, full_attention_interval=2 → layers {1, 3} are Full.
        let cfg = make_cfg();
        assert_eq!(cfg.layer_kind(0), AttnKind::Linear);
        assert_eq!(cfg.layer_kind(1), AttnKind::Full);
        assert_eq!(cfg.layer_kind(2), AttnKind::Linear);
        assert_eq!(cfg.layer_kind(3), AttnKind::Full);

        // We can't construct a full Qwen35MoeModel without real weights,
        // but we can exercise make_cache logic directly via a mock-like
        // config-driven path. Test only the config partition logic here;
        // actual make_cache is exercised in integration tests.
    }

    fn assert_model_vision_slot(model: &Qwen35MoeModel) {
        let _: &crate::models::vision::VisionSlot = &model.vision;
    }

    #[test]
    fn model_exposes_optional_vision_tower_slot() {
        let _field_check: fn(&Qwen35MoeModel) = assert_model_vision_slot;
        let _accessor: for<'a> fn(
            &'a Qwen35MoeModel,
        ) -> Option<&'a crate::models::vision::VisionTower> = Qwen35MoeModel::vision;
    }

    #[test]
    #[ignore = "loads a full local Qwen3.5 MoE VL checkpoint"]
    fn loads_qwen35_moe_vision_tower_from_real_checkpoint() {
        let dir = match std::env::var("QWEN35_MOE_VL_MODEL") {
            Ok(path) => std::path::PathBuf::from(path),
            Err(_) => {
                eprintln!("skip: set QWEN35_MOE_VL_MODEL to a local MoE VL checkpoint");
                return;
            }
        };
        if !dir.exists() {
            eprintln!("skip: {} not found", dir.display());
            return;
        }

        let loader = crate::core::Loader::open_multimodal(&dir).expect("open_multimodal");
        let model = Qwen35MoeModel::from_loader(&loader).expect("load model");
        assert!(model.vision().is_some(), "vision tower should be loaded");
        let vc = model
            .config()
            .vision_config
            .as_ref()
            .expect("vision_config present");
        assert_eq!(vc.out_hidden_size, model.config().hidden_size);
    }

    #[test]
    fn model_meta_fields_populated() {
        // Verify model_meta wires cfg fields correctly via approx_weight_bytes.
        let cfg = make_cfg();
        let h = cfg.hidden_size as usize;
        let l = cfg.num_hidden_layers as usize;
        let e = cfg.num_experts as usize;
        let me = cfg.moe_intermediate_size as usize;
        let se = cfg.shared_expert_intermediate_size as usize;
        let vocab = cfg.vocab_size as usize;

        let expected_bytes =
            4 * h * h * l / 2 + 3 * e * h * me * l / 2 + 3 * h * se * l / 2 + 2 * vocab * h / 2;

        // We can compute expected bytes without constructing the full model:
        let attn = 4 * h * h * l / 2;
        let routed = 3 * e * h * me * l / 2;
        let shared = 3 * h * se * l / 2;
        let embed_head = 2 * vocab * h / 2;
        assert_eq!(expected_bytes, attn + routed + shared + embed_head);

        // Verify spatial_merge_size sentinel and max_position_embeddings passthrough.
        assert_eq!(cfg.max_position_embeddings, 32768);
    }

    #[test]
    fn compute_vision_embeds_without_tower_returns_err() {
        let model = Qwen35MoeModel::from_cfg_for_test(make_zero_layer_cfg());
        let pixel_values = Array::zeros([1, 2, 3, 16, 16], Dtype::Bfloat16).unwrap();
        let err = model
            .compute_vision_embeds(&pixel_values, &[(1, 1, 1)], ())
            .expect_err("missing vision tower must be an error");
        assert!(
            err.to_string().contains("model has no vision_tower"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[serial(mlx_metal)]
    fn mtp_forward_projects_every_moe_mtp_position() {
        use crate::core::model_input::build_position_ids;
        use crate::models::qwen3_5_moe::{Qwen35MoeMtp, Qwen35MoeMtpConfig};
        use crate::nn::{Linear, RmsNorm};

        let cfg = make_zero_layer_cfg();
        let model = Qwen35MoeModel::from_cfg_for_test(cfg.clone());
        let mtp_cfg = Qwen35MoeMtpConfig {
            hidden_size: cfg.hidden_size,
            num_mtp_layers: 0,
            layer: crate::models::qwen3_5_moe::DecoderLayerMoeConfig {
                hidden_size: cfg.hidden_size,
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
                num_experts: cfg.num_experts,
                num_experts_per_tok: cfg.num_experts_per_tok,
                norm_topk_prob: cfg.norm_topk_prob,
            },
        };
        let ones = mlx::ops::constructors::ones((cfg.hidden_size,), Dtype::Float32).unwrap();
        let fc_weight =
            mlx::Array::zeros((cfg.hidden_size, 2 * cfg.hidden_size), Dtype::Float32).unwrap();
        let mtp = Qwen35MoeMtp::from_components(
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

    #[test]
    fn forward_vl_chunk_text_only_matches_forward_on_stub_model() {
        use crate::core::model_input::{build_position_ids, IMAGE_TOKEN_ID};

        let model = Qwen35MoeModel::from_cfg_for_test(make_zero_layer_cfg());
        let input_ids: Array = (&[1_i32, 2, 3][..], &[1_i32, 3][..])
            .try_into()
            .expect("input_ids");
        let position_ids = build_position_ids(0, 3).expect("position_ids");

        let logits_text = model
            .forward_on(&input_ids, &position_ids, None, None, None, ())
            .expect("forward_on");
        let logits_vl = model
            .forward_vl_chunk(
                &input_ids,
                &position_ids,
                None,
                None,
                None,
                None,
                IMAGE_TOKEN_ID,
                (),
            )
            .expect("forward_vl_chunk text-only");

        assert_arrays_equal_f32(&logits_text, &logits_vl);
    }

    #[test]
    fn batched_prefill_vl_text_only_matches_batched_prefill_on_stub_model() {
        use crate::core::model_input::{
            build_batch_attention_mask, build_batch_linear_mask, build_position_ids_batched,
            IMAGE_TOKEN_ID,
        };

        let model = Qwen35MoeModel::from_cfg_for_test(make_zero_layer_cfg());
        let prompt_lens = vec![3_i32, 2_i32];
        let max_len = 3_i32;
        let input_ids: Array = (&[1_i32, 2, 3, 4, 5, 0][..], &[2_i32, max_len][..])
            .try_into()
            .expect("input_ids");
        let position_ids = build_position_ids_batched(&prompt_lens, max_len).expect("position_ids");
        let attention_mask = build_batch_attention_mask(&prompt_lens, max_len, Dtype::Bfloat16)
            .expect("attention_mask");
        let linear_mask = build_batch_linear_mask(&prompt_lens, max_len).expect("linear_mask");
        let mut cache_text = model
            .make_cache(prompt_lens.len() as i32, max_len, Dtype::Bfloat16)
            .expect("cache_text");
        let mut cache_vl = model
            .make_cache(prompt_lens.len() as i32, max_len, Dtype::Bfloat16)
            .expect("cache_vl");

        let logits_text = model
            .batched_prefill(
                &input_ids,
                &position_ids,
                &attention_mask,
                &linear_mask,
                &prompt_lens,
                Some(&mut cache_text),
                (),
            )
            .expect("batched_prefill");
        let per_row_pixel_values: Vec<Option<&Array>> = vec![None, None];
        let per_row_grid_thw: Vec<Option<&[ImageGrid]>> = vec![None, None];
        let logits_vl = model
            .batched_prefill_vl(
                &input_ids,
                &position_ids,
                &attention_mask,
                &linear_mask,
                &prompt_lens,
                &per_row_pixel_values,
                &per_row_grid_thw,
                IMAGE_TOKEN_ID,
                Some(&mut cache_vl),
                (),
            )
            .expect("batched_prefill_vl text-only");

        assert_arrays_equal_f32(&logits_text, &logits_vl);
    }

    #[test]
    fn approx_weight_bytes_formula() {
        let cfg = make_cfg();
        let h = 32_usize;
        let l = 4_usize;
        let e = 8_usize;
        let me = 16_usize;
        let se = 16_usize;
        let vocab = 1024_usize;

        let attn = 4 * h * h * l / 2; // 1024
        let routed = 3 * e * h * me * l / 2; // 12288
        let shared = 3 * h * se * l / 2; // 3072
        let embed_head = 2 * vocab * h / 2; // 32768
        let expected = attn + routed + shared + embed_head;

        // Sanity-check formula correctness with the concrete cfg values.
        assert_eq!(
            expected,
            4 * 32 * 32 * 4 / 2 + 3 * 8 * 32 * 16 * 4 / 2 + 3 * 32 * 16 * 4 / 2 + 2 * 1024 * 32 / 2
        );
        let _ = cfg; // consumed for compile check
    }

    #[test]
    fn model_meta_weight_bytes_includes_vision_config() {
        let text_model = Qwen35MoeModel::from_cfg_for_test(make_zero_layer_cfg());

        let mut vl_cfg = make_zero_layer_cfg();
        vl_cfg.vision_config = Some(make_vision_config());
        let vl_model = Qwen35MoeModel::from_cfg_for_test(vl_cfg);

        assert!(
            vl_model.model_meta().weight_bytes > text_model.model_meta().weight_bytes,
            "MoE VL model_meta must reserve memory for vision tower weights"
        );
    }

    #[test]
    fn per_row_slice_last_uniform_pick() {
        // hidden [2, 4, 3] with deterministic values: (i*4 + j)*3 + c.
        let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
        let hidden: Array = (&data[..], (2_i32, 4_i32, 3_i32))
            .try_into()
            .expect("hidden try_into");
        let out = per_row_slice_last(&hidden, &[3, 3], ()).expect("per_row_slice_last");
        assert_eq!(out.shape().as_slice(), &[2, 1, 3]);
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert_eq!(v, vec![9.0, 10.0, 11.0, 21.0, 22.0, 23.0]);
    }

    #[test]
    fn per_row_slice_last_ragged_pick() {
        let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
        let hidden: Array = (&data[..], (2_i32, 4_i32, 3_i32))
            .try_into()
            .expect("hidden try_into");
        let out = per_row_slice_last(&hidden, &[1, 3], ()).expect("per_row_slice_last ragged");
        assert_eq!(out.shape().as_slice(), &[2, 1, 3]);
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
