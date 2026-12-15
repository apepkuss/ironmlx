//! Qwen4 uniform affine-4 target with next-layer HC captures.
use super::text_model::Qwen4TextModel;
use crate::{
    core::{
        cache::layer::{LayerCache, LayerCacheSnapshot},
        Model,
    },
    models::dflash2::*,
};
use anyhow::Result;
use mlx::{Array, StreamOrDevice};

impl DFlash2Target for Qwen4TextModel {
    fn dflash2_sequential_verify_cost(&self) -> bool {
        !self.qwen4_m5.is_enabled()
    }

    fn dflash2_window_cost_budget_policy(&self) -> bool {
        true
    }

    fn dflash2_validate_draft_config(&self, draft: &DFlash2Config) -> Result<()> {
        anyhow::ensure!(
            self.dflash_instance.is_some() && !self.use_mtp_hidden() && draft.is_qwen4_draft(),
            "DFlash2 requires the uniform Qwen4 4-bit target and matching causal draft"
        );
        draft.validate()?;
        draft.ensure_target_compatible(&self.dflash2_target_spec())
    }
    fn dflash2_supports_images(&self) -> bool {
        self.vision.available()
    }
    fn dflash2_load_vision(&self, on_loaded: &dyn Fn(&crate::core::Loader)) -> Result<bool> {
        self.vision.load_deferred(on_loaded)
    }
    fn dflash2_vision_embeds_on(
        &self,
        pixels: &[Array],
        grids: &[(i32, i32, i32)],
        target: StreamOrDevice,
    ) -> Result<Array> {
        crate::core::vision::DenseVlMethods::compute_vision_embeds(self, pixels, grids, target)
    }
    fn dflash2_forward_target_vl_on(
        &self,
        ids: &Array,
        embeds: &Array,
        image_id: i32,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let embeddings = self.image_inputs_on(ids, Some(embeds), image_id, target)?;
        self.runtime_inputs_on(
            ids,
            Some(positions),
            Some(&embeddings),
            None,
            None,
            cache,
            captures,
            DFlash2TargetForwardMode::Prefill,
            target,
        )
    }
    fn dflash2_target_spec(&self) -> DFlash2TargetSpec {
        (&self.config).into()
    }
    fn dflash2_target_cache_cost(&self) -> DFlash2TargetCacheCost {
        DFlash2TargetCacheCost {
            bytes_per_token: self.active_cache_cost().0,
            fixed_bytes_per_sequence: self.active_cache_cost().1,
        }
    }
    fn dflash2_verify_capabilities(&self) -> DFlash2VerifyCapabilities {
        DFlash2VerifyCapabilities {
            profile: if self.layer_major_verify {
                "qwen4-affine4-next-mix-layer-v1"
            } else {
                "qwen4-affine4-next-mix-chain-v1"
            }
            .into(),
            row_bit_exact_qmm: true,
            row_bit_exact_attention: true,
            transactional_state_restore: true,
            supported_shapes: (2..=8)
                .map(|verify_width| DFlash2VerifyShape {
                    batch_width: 1,
                    verify_width,
                })
                .collect(),
            lane_kernel_pack: None,
            flat_tree_max_nodes: 0,
            ragged_rows_only: true,
        }
    }
    fn dflash2_supports_durable_prefix(&self) -> bool {
        true
    }

    fn dflash2_execution_fingerprint(&self) -> String {
        format!(
            "qwen4-affine4-dflash2-next-mix-v1;{}",
            self.execution_fingerprint()
        )
    }
    fn dflash2_instance(&self) -> Option<&DFlash2Instance> {
        self.dflash_instance.as_ref()
    }
    fn dflash2_embed_on(&self, ids: &Array, target: StreamOrDevice) -> Result<Array> {
        self.embed_on(ids, target)
    }
    fn dflash2_forward_target_on(
        &self,
        ids: &Array,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        self.runtime_inputs_on(
            ids,
            Some(positions),
            None,
            None,
            None,
            cache,
            captures,
            mode,
            target,
        )
    }
    fn dflash2_restore_target_prefix_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        accepted: usize,
        target: StreamOrDevice,
    ) -> Result<()> {
        let rows = match cache.first() {
            Some(LayerCache::Flash(layer)) => layer.offsets().len(),
            _ => anyhow::bail!("expected Flash cache"),
        };
        self.dflash2_restore_target_prefix_rows_on(cache, base, &vec![accepted; rows], target)
    }
    fn dflash2_restore_target_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        accepted: &[usize],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.restore_prefix_rows_on(cache, base, accepted, target)
    }
    fn dflash2_project_hidden_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        let _stable = crate::nn::position_stable_qmm::scope();
        self.project_hidden_on(hidden, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4_moe::load_plan::{Qwen4LoadPlan, Qwen4LoadRequest};
    use mlx::Dtype;
    use DFlash2TargetForwardMode::*;

    fn bits(a: &Array) -> Result<Vec<u32>> {
        Ok(a.astype(Dtype::Float32)?
            .to_vec::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    /// Compare all five draft features and the target hidden state at every
    /// position, including the first decode after a partially retained window.
    #[test]
    #[ignore = "requires IRONMLX_QWEN4_AFFINE4 and an Apple GPU"]
    fn qwen4_dflash2_verify_and_rollback_match_single_steps() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_AFFINE4")?);
        mlx::memory::set_cache_limit(512 << 20);
        let req = Qwen4LoadRequest::new(92 << 30, 1, 4096, 2048, 1536 << 20).with_environment()?;
        let plan = Qwen4LoadPlan::inspect(&path, &req)?;
        let loader = plan.open_loader(&path)?;
        let model = plan.build_model(&loader, crate::core::residency::ResidentWeightsMode::Auto)?;
        anyhow::ensure!(model.dflash2_instance().is_some());
        let step = |cache: &mut [LayerCache],
                    offset: i32,
                    ids: &[u32],
                    mode|
         -> Result<DFlash2TargetOutput> {
            let n = ids.len() as i32;
            let pos: Vec<_> = (offset..offset + n).cycle().take(3 * ids.len()).collect();
            model.dflash2_forward_target_on(
                &Array::try_from((ids, [1, n]))?,
                &Array::try_from((pos.as_slice(), [3, 1, n]))?,
                Some(cache),
                &[19, 23, 27, 31, 35],
                mode,
                StreamOrDevice::Default,
            )
        };
        let setup = || -> Result<_> {
            let mut cache = model.make_cache(1, 4096, Dtype::Bfloat16)?;
            step(
                &mut cache,
                0,
                &[248045, 846, 198, 7734, 264, 12654, 709, 310],
                Prefill,
            )?;
            Ok(cache)
        };
        let ids = [10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29];
        let mut reference = setup()?;
        let mut expected = Vec::new();
        let mut features = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            let result = step(&mut reference, 8 + i as i32, &[*id], OrdinaryDecode)?;
            expected.extend(bits(&result.hidden)?);
            features.extend(bits(&result.context_hidden)?);
        }
        for width in 2..=8 {
            for retained in 0..=width {
                let mut cache = setup()?;
                let base = cache
                    .iter()
                    .map(LayerCache::dflash2_transaction_snapshot)
                    .collect::<Result<Vec<_>>>()?;
                for layer in &mut cache {
                    layer.begin_speculative_prefix_capture()?;
                }
                let out = step(&mut cache, 8, &ids[..width], GreedyVerify)?;
                anyhow::ensure!(
                    bits(&out.hidden)? == expected[..width * 2048],
                    "Q{width} target mismatch"
                );
                anyhow::ensure!(
                    bits(&out.context_hidden)? == features[..width * 10240],
                    "Q{width} draft capture mismatch"
                );
                model.dflash2_restore_target_prefix_on(
                    &mut cache,
                    &base,
                    retained,
                    StreamOrDevice::Default,
                )?;
                let next = step(
                    &mut cache,
                    8 + retained as i32,
                    &[ids[retained]],
                    OrdinaryDecode,
                )?;
                anyhow::ensure!(
                    bits(&next.hidden)? == expected[retained * 2048..(retained + 1) * 2048],
                    "Q{width} retained {retained} mismatch"
                );
            }
        }
        Ok(())
    }
}
