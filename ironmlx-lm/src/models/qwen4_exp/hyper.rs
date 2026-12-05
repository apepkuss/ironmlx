//! Learned hyper-connection mixing and branch injection. The final output
//! mixer has no injection projection. Draft capture uses raw stream means.
use anyhow::{ensure, Result};
use mlx::{Array, StreamOrDevice};

use super::{config::FlashTextConfig, math};
use crate::core::weights::WeightSource;
use crate::nn::Linear;

struct HyperWeights {
    norm: math::GroupedRms,
    down: Linear,
    up: Linear,
    inject: Option<Linear>,
    streams: i32,
    hidden: i32,
    /// `streams` and 2 as scalars in the activation dtype.
    stream_count: math::Scalar,
    two: math::Scalar,
}

pub use crate::models::flash_core::math::HyperBranch;

impl HyperWeights {
    fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        branch: bool,
    ) -> Result<Self> {
        let weight = source.tensor(&format!("{prefix}.hc_norm.weight"))?.clone();
        let down = Linear::from_loader(source, &format!("{prefix}.input_mix_weight_down"))?;
        let up = Linear::from_loader(source, &format!("{prefix}.input_mix_weight_up"))?;
        let inject = branch
            .then(|| Linear::from_loader(source, &format!("{prefix}.block_inject_weight")))
            .transpose()?;
        let width = usize::try_from(
            cfg.hidden_size
                .checked_mul(cfg.hc_count)
                .ok_or_else(|| anyhow::anyhow!("HC width overflow"))?,
        )?;
        ensure!(
            weight.shape().as_slice() == [i32::try_from(width)?]
                && down.in_features() == width
                && down.out_features() == cfg.hc_lowrank as usize
                && up.in_features() == cfg.hc_lowrank as usize
                && up.out_features() == width,
            "HC checkpoint projection shape mismatch at {prefix}"
        );
        if let Some(inject) = &inject {
            ensure!(
                inject.in_features() == width && inject.out_features() == cfg.hc_count as usize,
                "HC injection shape mismatch at {prefix}"
            );
        }
        ensure!(
            cfg.hc_count > 1,
            "hyper-connection requires multiple streams"
        );
        // Activations share the checkpoint weight dtype.
        let dtype = weight.dtype();
        Ok(Self {
            norm: math::GroupedRms::new(&weight, cfg.hidden_size, cfg.rms_norm_eps)?,
            down,
            up,
            inject,
            streams: cfg.hc_count,
            hidden: cfg.hidden_size,
            stream_count: math::Scalar::new(cfg.hc_count as f32, dtype)?,
            two: math::Scalar::new(2.0, dtype)?,
        })
    }

    fn project_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<(Array, Array)> {
        let normed = math::grouped_residual_rms_on(hyper, &self.norm, target)?;
        let down = self.down.forward_on(&normed, target)?;
        let activated = math::hc_activate_on(&down, &self.stream_count, target)?;
        let projected = self.up.forward_on(&activated, target)?;
        let input = math::hc_mix_on(&projected, &normed, self.streams, self.hidden, target)?;
        Ok((input, normed))
    }

    fn branch_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<HyperBranch> {
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("final HC mixer has no branch"))?;
        let (input, normed) = self.project_on(hyper, target)?;
        let projected = inject.forward_singleton_gather_on(&normed, target)?;
        Ok(HyperBranch {
            input,
            residual: hyper.clone(),
            injection: math::hc_injection_gate_on(
                &projected,
                &self.stream_count,
                &self.two,
                target,
            )?,
        })
    }

    fn final_mix_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<Array> {
        ensure!(
            self.inject.is_none(),
            "branch HC requires residual injection"
        );
        Ok(self.project_on(hyper, target)?.0)
    }
}

pub struct HyperConnection {
    weights: HyperWeights,
}

impl HyperConnection {
    pub fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        branch: bool,
    ) -> Result<Self> {
        Ok(Self {
            weights: HyperWeights::from_weights(source, prefix, cfg, branch)?,
        })
    }

    pub(super) fn after_branch_on(
        &self,
        prev: &HyperBranch,
        out: &Array,
        t: StreamOrDevice,
    ) -> Result<HyperBranch> {
        self.branch_on(&prev.combine_on(out, t)?, t)
    }

    pub fn branch_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<HyperBranch> {
        self.weights.branch_on(hyper, target)
    }

    pub fn final_mix_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<Array> {
        self.weights.final_mix_on(hyper, target)
    }
}
