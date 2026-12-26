//! Qwen3.5 text model — embed + N×DecoderLayer + final RmsNorm.
//!
//! Owns the per-instance Mrope so cos/sin tables are computed once per forward
//! and shared across all layers. Caller drives token-id input + per-layer
//! caches. Logit projection (tied or via lm_head) lives in [`super::Qwen35Model`].

use anyhow::anyhow;
use mlx::{Array, Dtype, StreamOrDevice};

use crate::core::cache::layer::LayerCache;
use crate::core::Loader;
use crate::nn::{AttnKind, DecoderLayer, DecoderLayerConfig, Embedding, Mrope, RmsNorm};
use crate::Result;

use super::config::Qwen35Config;

/// Qwen3.5 text-only core: embed_tokens + N×DecoderLayer + final RmsNorm + per-instance Mrope.
pub struct Qwen35TextModel {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    mrope: Mrope,
    cfg: Qwen35Config,
    pub(crate) m1_plan: Option<std::sync::Arc<ironmlx_core::m1_profile::M1ExecutionPlan>>,
}

impl Qwen35TextModel {
    /// Production constructor. Reads `model.embed_tokens`, `model.layers.{i}.*`,
    /// `model.norm`. Constructs `Mrope` from `cfg.rope_parameters` + effective
    /// head_dim. Per-layer kind picked by `cfg.layer_kind(i)`.
    pub fn from_loader(loader: &Loader, cfg: Qwen35Config) -> Result<Self> {
        let embed_tokens = Embedding::from_loader(loader, "model.embed_tokens")?;

        let head_dim = cfg.effective_head_dim();
        if cfg.rope_parameters.mrope_section.is_empty() {
            return Err(anyhow!(
                "Qwen35TextModel::from_loader: rope_parameters.mrope_section must be non-empty"
            ));
        }
        let mrope = Mrope::new(
            head_dim,
            cfg.rope_parameters.rope_theta,
            cfg.rope_parameters.partial_rotary_factor,
            &cfg.rope_parameters.mrope_section,
            /* interleaved = */ true,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let layer_cfg = DecoderLayerConfig {
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim,
                rms_norm_eps: cfg.rms_norm_eps,
                attention_bias: cfg.attention_bias,
                linear_num_value_heads: cfg.linear_num_value_heads,
                linear_num_key_heads: cfg.linear_num_key_heads,
                linear_key_head_dim: cfg.linear_key_head_dim,
                linear_value_head_dim: cfg.linear_value_head_dim,
                linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
            };
            let kind = cfg.layer_kind(i);
            let use_ane = super::dflash2_lane::is_qwen38_27b(&cfg)
                && super::speculative::dense_exact_batched_verify_profile(
                    loader.quant_meta(),
                    loader
                        .config_raw_value()
                        .pointer("/text_config/dtype")
                        .and_then(serde_json::Value::as_str),
                ) == super::speculative::ExactBatchedVerifyProfile::Affine4
                && ironmlx_core::ane::eligible(ironmlx_core::ane::Model::Dense27B)
                && loader.quant_meta().is_some_and(|q| {
                    q.bits == 4
                        && q.group_size == 64
                        && q.mode == crate::core::weights::QuantMode::Affine
                });
            let load = if use_ane {
                DecoderLayer::from_loader_ane
            } else {
                DecoderLayer::from_loader
            };
            layers.push(load(loader, &format!("model.layers.{i}"), layer_cfg, kind)?);
        }
        let norm = RmsNorm::from_loader(loader, "model.norm", cfg.rms_norm_eps)?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            mrope,
            cfg,
            m1_plan: None,
        })
    }

    /// DFlash2-only constructor. It materializes fused input projections one
    /// layer at a time and immediately releases the loader-owned source rows,
    /// keeping load-time peak memory bounded to one layer of duplicate weights.
    pub(crate) fn activation_projections(&self) -> Vec<&crate::nn::linear::Linear> {
        self.layers
            .iter()
            .flat_map(|layer| layer.activation_projections())
            .collect()
    }

    pub(crate) fn share_weight_layout(&mut self) -> Result<usize> {
        let mut stores = 0;
        for layer in &mut self.layers {
            stores += layer.share_weight_layout()?;
        }
        Ok(stores)
    }

    pub(crate) fn from_loader_dflash2(loader: &mut Loader, cfg: Qwen35Config) -> Result<Self> {
        let embed_tokens = Embedding::from_loader(loader, "model.embed_tokens")?;

        let head_dim = cfg.effective_head_dim();
        if cfg.rope_parameters.mrope_section.is_empty() {
            return Err(anyhow!(
                "Qwen35TextModel::from_loader_dflash2: rope_parameters.mrope_section must be non-empty"
            ));
        }
        let mrope = Mrope::new(
            head_dim,
            cfg.rope_parameters.rope_theta,
            cfg.rope_parameters.partial_rotary_factor,
            &cfg.rope_parameters.mrope_section,
            /* interleaved = */ true,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let layer_cfg = DecoderLayerConfig {
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                num_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim,
                rms_norm_eps: cfg.rms_norm_eps,
                attention_bias: cfg.attention_bias,
                linear_num_value_heads: cfg.linear_num_value_heads,
                linear_num_key_heads: cfg.linear_num_key_heads,
                linear_key_head_dim: cfg.linear_key_head_dim,
                linear_value_head_dim: cfg.linear_value_head_dim,
                linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
            };
            let kind = cfg.layer_kind(i);
            let prefix = format!("model.layers.{i}");
            layers.push(DecoderLayer::from_loader_dflash2(
                loader, &prefix, layer_cfg, kind,
            )?);

            let mut released = vec![
                format!("{prefix}.mlp.gate_proj"),
                format!("{prefix}.mlp.up_proj"),
            ];
            match kind {
                AttnKind::Full => released.extend([
                    format!("{prefix}.self_attn.q_proj"),
                    format!("{prefix}.self_attn.k_proj"),
                    format!("{prefix}.self_attn.v_proj"),
                ]),
                AttnKind::Linear => released.extend([
                    format!("{prefix}.linear_attn.in_proj_qkv"),
                    format!("{prefix}.linear_attn.in_proj_z"),
                    format!("{prefix}.linear_attn.in_proj_b"),
                    format!("{prefix}.linear_attn.in_proj_a"),
                ]),
            }
            loader.release_projection_prefixes(&released);
            mlx::clear_cache();
        }
        let norm = RmsNorm::from_loader(loader, "model.norm", cfg.rms_norm_eps)?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            mrope,
            cfg,
            m1_plan: None,
        })
    }

    /// Test seam — accept pre-built building blocks.
    #[doc(hidden)]
    pub fn from_components(
        embed_tokens: Embedding,
        layers: Vec<DecoderLayer>,
        norm: RmsNorm,
        mrope: Mrope,
        cfg: Qwen35Config,
    ) -> Self {
        Self {
            embed_tokens,
            layers,
            norm,
            mrope,
            cfg,
            m1_plan: None,
        }
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.cfg
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn hidden_dtype(&self) -> Dtype {
        self.embed_tokens.output_dtype()
    }

    pub fn mrope(&self) -> &Mrope {
        &self.mrope
    }

    /// Embed token ids to hidden states `[B, S, hidden_size]`.
    ///
    /// Thin wrapper around `embed_tokens.forward_on` exposed for the VL path so
    /// that `Qwen35Model::forward_vl` can embed first, inject vision embeddings,
    /// then continue through the transformer layers.
    pub fn embed_on(&self, input_ids: &Array, target: impl Into<StreamOrDevice>) -> Result<Array> {
        self.embed_tokens.forward_on(input_ids, target)
    }

    /// Transformer + final-norm forward on a pre-embedded hidden state `[B, S, hidden_size]`.
    ///
    /// Runs `cos/sin → N×DecoderLayer → RmsNorm`, returns post-norm hidden states.
    /// The caller is responsible for validating `hidden` shape and cache length.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_post_embedding_on(
        &self,
        hidden: &Array,
        position_ids: &Array,
        cache: Option<&mut [LayerCache]>,
        attention_mask: Option<&Array>,
        linear_attention_mask: Option<&Array>,
        per_row_lens: Option<&[i32]>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let _m1 = crate::nn::m1_gpu::Scope::enter_on(self.m1_plan.as_ref(), target);
        if let Some(c) = cache.as_deref() {
            if c.len() != self.layers.len() {
                return Err(anyhow!(
                    "Qwen35TextModel::forward_post_embedding_on: cache.len()={} != num_layers={}",
                    c.len(),
                    self.layers.len()
                ));
            }
        }
        let cast_mask =
            crate::core::model_input::attention_mask_for(attention_mask, hidden.dtype(), target)?;
        let attention_mask = cast_mask.as_ref().or(attention_mask);
        let (cos, sin) = self.mrope.cos_sin(position_ids)?;
        let mut x = hidden.clone();
        match cache {
            Some(c) => {
                for (i, (layer, cell)) in self.layers.iter().zip(c.iter_mut()).enumerate() {
                    x = layer.forward_on_with_layer_idx(
                        &x,
                        &self.mrope,
                        &cos,
                        &sin,
                        attention_mask,
                        linear_attention_mask,
                        per_row_lens,
                        Some(cell),
                        target,
                        i as i32,
                    )?;
                }
            }
            None => {
                for (i, layer) in self.layers.iter().enumerate() {
                    x = layer.forward_on_with_layer_idx(
                        &x,
                        &self.mrope,
                        &cos,
                        &sin,
                        attention_mask,
                        linear_attention_mask,
                        per_row_lens,
                        None,
                        target,
                        i as i32,
                    )?;
                }
            }
        }
        self.norm.forward_on(&x, target)
    }

    pub(crate) fn restore_dflash2_speculative_prefix_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_len: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        if cache.len() != self.layers.len() || snapshots.len() != self.layers.len() {
            return Err(anyhow!(
                "Qwen35 DFlash2 restore requires {} cache layers, got cache={} snapshots={}",
                self.layers.len(),
                cache.len(),
                snapshots.len()
            ));
        }
        let target = target.into();
        for ((layer, cache), snapshot) in self.layers.iter().zip(cache).zip(snapshots) {
            layer.restore_speculative_prefix_on(cache, snapshot, accepted_len, target)?;
        }
        Ok(())
    }

    /// Device half of the per-row commit for every layer (see the decoder
    /// layer); one flag per layer.
    pub(crate) fn commit_dflash2_rows_device_on(
        &self,
        cache: &mut [LayerCache],
        counts: &Array,
        target: StreamOrDevice,
    ) -> Result<Vec<bool>> {
        anyhow::ensure!(
            cache.len() == self.layers.len(),
            "DFlash2 commit cache layer count"
        );
        self.layers
            .iter()
            .zip(cache.iter_mut())
            .map(|(layer, cache)| layer.commit_speculative_rows_device_on(cache, counts, target))
            .collect()
    }

    /// Host half of the per-row commit.
    pub(crate) fn finish_dflash2_rows_host_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        device_done: &[bool],
        target: StreamOrDevice,
    ) -> Result<()> {
        anyhow::ensure!(
            cache.len() == self.layers.len()
                && snapshots.len() == self.layers.len()
                && device_done.len() == self.layers.len(),
            "DFlash2 commit layer count"
        );
        for (((layer, cache), snapshot), &done) in self
            .layers
            .iter()
            .zip(cache.iter_mut())
            .zip(snapshots)
            .zip(device_done)
        {
            layer.finish_speculative_rows_host_on(cache, snapshot, accepted_lens, done, target)?;
        }
        Ok(())
    }

    pub(crate) fn restore_dflash2_speculative_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        if cache.len() != self.layers.len() || snapshots.len() != self.layers.len() {
            return Err(anyhow!(
                "Qwen35 DFlash2 per-row restore requires {} cache layers, got cache={} snapshots={}",
                self.layers.len(),
                cache.len(),
                snapshots.len()
            ));
        }
        let target = target.into();
        for ((layer, cache), snapshot) in self.layers.iter().zip(cache).zip(snapshots) {
            layer.restore_speculative_prefix_rows_on(cache, snapshot, accepted_lens, target)?;
        }
        Ok(())
    }

    /// DFlash2-only target forward that captures the post-layer hidden states
    /// selected by the draft checkpoint.
    ///
    /// This is a separate execution entry point so the existing text/MTP
    /// forwards retain their signatures and graphs unchanged. Captured tensors
    /// are concatenated on the feature axis in `target_layer_ids` order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_dflash2_taps_on(
        &self,
        input_ids: &Array,
        image_embeds: Option<(&Array, i32)>,
        position_ids: &Array,
        cache: Option<&mut [LayerCache]>,
        target_layer_ids: &[usize],
        layer_submit_interval: Option<usize>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array)> {
        let target = target.into();
        let _m1 = crate::nn::m1_gpu::Scope::enter_on(self.m1_plan.as_ref(), target);
        if input_ids.ndim() != 2 || input_ids.shape().as_slice()[0] <= 0 {
            return Err(anyhow!(
                "Qwen35 DFlash2 target forward requires input_ids [B,S] with B>0, got {:?}",
                input_ids.shape().as_slice()
            ));
        }
        if target_layer_ids.is_empty() {
            return Err(anyhow!(
                "Qwen35 DFlash2 target forward requires at least one target layer"
            ));
        }
        if layer_submit_interval == Some(0) {
            return Err(anyhow!(
                "Qwen35 DFlash2 layered graph submission interval must be positive"
            ));
        }
        let mut previous = None;
        for &layer in target_layer_ids {
            if layer >= self.layers.len() {
                return Err(anyhow!(
                    "Qwen35 DFlash2 target layer {layer} is outside {} layers",
                    self.layers.len()
                ));
            }
            if previous.is_some_and(|prior| layer <= prior) {
                return Err(anyhow!(
                    "Qwen35 DFlash2 target layers must be strictly increasing"
                ));
            }
            previous = Some(layer);
        }
        if let Some(cache) = cache.as_deref() {
            if cache.len() != self.layers.len() {
                return Err(anyhow!(
                    "Qwen35 DFlash2 target cache has {} layers, expected {}",
                    cache.len(),
                    self.layers.len()
                ));
            }
        }

        let mut hidden = self.embed_on(input_ids, target)?;
        // Image-pad tokens of a VL prefill take the vision encoder's rows.
        if let Some((embeds, image_token_id)) = image_embeds {
            hidden = super::cross_modal::replace_image_tokens(
                &hidden,
                input_ids,
                embeds,
                image_token_id,
            )?;
        }
        let (cos, sin) = self.mrope.cos_sin(position_ids)?;
        let mut x = hidden;
        let mut captured = Vec::with_capacity(target_layer_ids.len());
        let mut next_capture = 0_usize;
        let dims = x.shape().as_slice().to_vec();
        let pipelined = crate::nn::dense_fast_path::ane_armed()
            && crate::nn::dense_fast_path::prefill_ane_ffn_pipelined()
            && dims[0] == 1
            && dims[1] as usize == crate::nn::dense_fast_path::PREFILL_DEQUANT_ROWS;
        match cache {
            Some(cache) if pipelined => {
                // Half-chunk pipeline (`DENSE_PREFILL_ANE_FFN_PIPELINE`): the
                // two halves interleaved layer by layer.
                let half = dims[1] / 2;
                let rows = |a: &Array, start: i32, end: i32| -> Result<Array> {
                    let mut lo = vec![0; a.ndim()];
                    let mut hi = a.shape().as_slice().to_vec();
                    lo[1] = start;
                    hi[1] = end;
                    Ok(mlx::ops::indexing::slice_on(a, &lo[..], &hi[..], target)?)
                };
                let cos = [rows(&cos, 0, half)?, rows(&cos, half, dims[1])?];
                let sin = [rows(&sin, 0, half)?, rows(&sin, half, dims[1])?];
                // Each layer's second half is resolved by the next layer's
                // step (after that layer's first half is submitted), so a
                // captured layer is concatenated one step later.
                let mut first = rows(&x, 0, half)?;
                let mut second =
                    crate::nn::decoder_layer::PairTail::Ready(rows(&x, half, dims[1])?);
                let mut capture_pending = false;
                for (index, (layer, layer_cache)) in
                    self.layers.iter().zip(cache.iter_mut()).enumerate()
                {
                    let step = layer.forward_pair_on(
                        &first,
                        second,
                        &self.mrope,
                        [&cos[0], &cos[1]],
                        [&sin[0], &sin[1]],
                        layer_cache,
                        target,
                        index as i32,
                    )?;
                    if capture_pending {
                        captured.push(mlx::ops::shape::concatenate_on(
                            &[&first, &step.previous_second],
                            1,
                            target,
                        )?);
                        capture_pending = false;
                    }
                    first = step.first;
                    second = step.second;
                    if target_layer_ids.get(next_capture) == Some(&index) {
                        capture_pending = true;
                        next_capture += 1;
                    }
                }
                let last = second.resolve(target)?;
                if capture_pending {
                    captured.push(mlx::ops::shape::concatenate_on(
                        &[&first, &last],
                        1,
                        target,
                    )?);
                }
                x = mlx::ops::shape::concatenate_on(&[&first, &last], 1, target)?;
            }
            Some(cache) => {
                for (index, (layer, layer_cache)) in
                    self.layers.iter().zip(cache.iter_mut()).enumerate()
                {
                    x = layer.forward_on_with_layer_idx(
                        &x,
                        &self.mrope,
                        &cos,
                        &sin,
                        None,
                        None,
                        None,
                        Some(layer_cache),
                        target,
                        index as i32,
                    )?;
                    if target_layer_ids.get(next_capture) == Some(&index) {
                        captured.push(x.clone());
                        next_capture += 1;
                    }
                    if should_submit_dflash2_layer(index, self.layers.len(), layer_submit_interval)
                    {
                        // `async_eval` is a submission boundary, not a host
                        // synchronization point.  Four-layer chunks keep the
                        // GPU fed while Rust constructs the remaining verify
                        // graph, and are deliberately enabled only by the
                        // Qwen3.8 wide-verify lane profile.
                        mlx::transforms::async_eval(&[&x])?;
                    }
                }
            }
            None => {
                for (index, layer) in self.layers.iter().enumerate() {
                    x = layer.forward_on_with_layer_idx(
                        &x,
                        &self.mrope,
                        &cos,
                        &sin,
                        None,
                        None,
                        None,
                        None,
                        target,
                        index as i32,
                    )?;
                    if target_layer_ids.get(next_capture) == Some(&index) {
                        captured.push(x.clone());
                        next_capture += 1;
                    }
                    if should_submit_dflash2_layer(index, self.layers.len(), layer_submit_interval)
                    {
                        mlx::transforms::async_eval(&[&x])?;
                    }
                }
            }
        }
        if captured.len() != target_layer_ids.len() {
            return Err(anyhow!(
                "Qwen35 DFlash2 captured {} layers, expected {}",
                captured.len(),
                target_layer_ids.len()
            ));
        }
        let refs = captured.iter().collect::<Vec<_>>();
        let context_hidden = mlx::ops::shape::concatenate_on(&refs, -1, target)?;
        Ok((self.norm.forward_on(&x, target)?, context_hidden))
    }

    /// Forward through embed → 32 × DecoderLayer → final RmsNorm.
    ///
    /// `input_ids: [B, S] uint32` — token ids.
    /// `position_ids: [3, B, S] int32` — three streams per Mrope contract.
    /// `cache: Some(slice)` — `slice.len() == self.num_layers()`; per-layer kind
    /// must match the layer's `AttnPath` (mismatch returns Err from DecoderLayer).
    /// Returns hidden states `[B, S, hidden_size]` (post-final-norm).
    #[allow(clippy::too_many_arguments)]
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
        if input_ids.ndim() != 2 {
            return Err(anyhow!(
                "Qwen35TextModel::forward_on: input_ids must be rank-2 [B, S], got rank {}",
                input_ids.ndim()
            ));
        }
        if let Some(c) = cache.as_deref() {
            if c.len() != self.layers.len() {
                return Err(anyhow!(
                    "Qwen35TextModel::forward_on: cache.len()={} != num_layers={}",
                    c.len(),
                    self.layers.len()
                ));
            }
        }
        let hidden = self.embed_on(input_ids, target)?;
        self.forward_post_embedding_on(
            &hidden,
            position_ids,
            cache,
            decode_mask,
            None,
            per_row_lens,
            target,
        )
    }

    /// Project hidden state to vocab logits via the (tied) `embed_tokens` matrix.
    pub fn as_output_on(&self, hidden: &Array, target: impl Into<StreamOrDevice>) -> Result<Array> {
        let target = target.into();
        let _m1 = crate::nn::m1_gpu::Scope::enter_on(self.m1_plan.as_ref(), target);
        self.embed_tokens.as_output_on(hidden, target)
    }
}

fn should_submit_dflash2_layer(
    zero_based_layer: usize,
    layer_count: usize,
    interval: Option<usize>,
) -> bool {
    let Some(interval) = interval.filter(|interval| *interval > 0) else {
        return false;
    };
    let completed = zero_based_layer.saturating_add(1);
    completed < layer_count && completed.is_multiple_of(interval)
}

#[cfg(test)]
mod tests {
    use super::should_submit_dflash2_layer;

    #[test]
    fn layered_submission_skips_final_layer_and_disabled_path() {
        let submitted = (0..12)
            .filter(|&layer| should_submit_dflash2_layer(layer, 12, Some(4)))
            .collect::<Vec<_>>();
        assert_eq!(submitted, vec![3, 7]);
        assert!(!(0..12).any(|layer| should_submit_dflash2_layer(layer, 12, None)));
        assert!(!(0..12).any(|layer| should_submit_dflash2_layer(layer, 12, Some(0))));
    }
}
