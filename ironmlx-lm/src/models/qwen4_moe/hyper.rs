//! Learned hyper-connection mixing and branch injection. The final output
//! mixer has no injection projection. Draft capture uses raw stream means.
use anyhow::{ensure, Result};
use mlx::{Array, StreamOrDevice};

use super::{config::FlashTextConfig, math};
use crate::core::weights::WeightSource;
use crate::nn::Linear;

pub(super) struct HyperWeights {
    norm: math::GroupedRms,
    down: Linear,
    down_inject: Option<Linear>,
    final_projection: bool,
    ordinary: bool,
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
    pub fn from_weights(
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
            norm: math::GroupedRms::from_checkpoint(
                &weight,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.folded_norms,
            )?,
            down,
            down_inject: None,
            final_projection: false,
            ordinary: false,
            up,
            inject,
            streams: cfg.hc_count,
            hidden: cfg.hidden_size,
            stream_count: math::Scalar::new(cfg.hc_count as f32, dtype)?,
            two: math::Scalar::new(2.0, dtype)?,
        })
    }

    fn project_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<(Array, Array)> {
        let normed = if self.ordinary && matches!(target, StreamOrDevice::Default) {
            math::vector_grouped_rms_on(hyper, &self.norm, target)?
        } else {
            math::grouped_residual_rms_on(hyper, &self.norm, target)?
        };
        let down = self.down.forward_on(&normed, target)?;
        let input = self.mix_on(&normed, &down, target)?;
        Ok((input, normed))
    }

    fn mix_on(&self, normed: &Array, down: &Array, target: StreamOrDevice) -> Result<Array> {
        let activated = math::hc_activate_on(down, &self.stream_count, target)?;
        let projected = self.up.forward_on(&activated, target)?;
        if self.ordinary
            && self.streams == 4
            && self.hidden == 2048
            && projected.dtype() == mlx::Dtype::Bfloat16
            && normed.shape() == projected.shape()
            && matches!(projected.shape().as_slice(), [1, _, 8192])
            && matches!(target, StreamOrDevice::Default)
        {
            return super::ordinary_hc::mix_projected(&projected, normed, target);
        }
        math::hc_mix_on(&projected, normed, self.streams, self.hidden, target)
    }

    fn prepare_joint_down(&mut self, folded: bool) -> Result<()> {
        let bits = if folded { 4 } else { 8 };
        let eligible = |linear: &Linear| {
            linear.quantized_parts().is_some_and(|p| {
                p.bits == bits
                    && p.group_size == 64
                    && p.mode == crate::core::weights::QuantMode::Affine
                    && p.bias.is_none()
                    && p.biases.is_some()
                    && p.scales.dtype() == mlx::Dtype::Bfloat16
            })
        };
        let Some(inject) = &self.inject else {
            self.final_projection = self.down.in_features() == 8192
                && self.down.out_features() == 256
                && self.up.in_features() == 256
                && self.up.out_features() == 8192
                && eligible(&self.down)
                && eligible(&self.up);
            return Ok(());
        };
        if self.down.in_features() == 8192
            && self.down.out_features() == 256
            && inject.out_features() == 4
            && self.up.in_features() == 256
            && self.up.out_features() == 8192
            && eligible(&self.up)
            && eligible(&self.down)
            && eligible(inject)
        {
            let combined = Linear::fuse_quantized_outputs(
                &[&self.down, inject],
                "Qwen4 HC down and injection",
            )?;
            let mut views = combined
                .split_quantized_outputs(&[256, 4], "Qwen4 HC row views")?
                .into_iter();
            self.down = views.next().unwrap();
            self.inject = views.next();
            self.down_inject = Some(combined);
        }
        Ok(())
    }

    pub(super) fn after_branch_on(
        &self,
        previous: &HyperBranch,
        output: &Array,
        t: StreamOrDevice,
    ) -> Result<HyperBranch> {
        self.after_branch_with(previous, output, false, t)
    }

    /// [`Self::after_branch_on`] for the bound M1 pair, as
    /// [`Self::m1_branch_on`].
    pub(super) fn m1_after_branch_on(
        &self,
        previous: &HyperBranch,
        output: &Array,
        t: StreamOrDevice,
    ) -> Result<HyperBranch> {
        self.after_branch_with(previous, output, true, t)
    }

    fn after_branch_with(
        &self,
        previous: &HyperBranch,
        output: &Array,
        affine4: bool,
        t: StreamOrDevice,
    ) -> Result<HyperBranch> {
        if self.ordinary
            && self.hidden == 2048
            && self.streams == 4
            && previous.residual.shape().as_slice() == [1, 1, 8192]
            && output.shape().as_slice() == [1, 1, 2048]
            && [output, &previous.residual, &previous.injection]
                .iter()
                .all(|a| a.dtype() == mlx::Dtype::Bfloat16)
        {
            let (residual, norm) = math::vector_inject_norm_on(
                &previous.residual,
                output,
                &previous.injection,
                &self.norm,
                t,
            )?;
            if let Some(inject) = &self.inject {
                if let Some((input, injection)) =
                    super::ordinary_hc::mix(&norm, &self.down, &self.up, inject, affine4, t)?
                {
                    return Ok(HyperBranch {
                        input,
                        injection,
                        residual,
                    });
                }
            }
        }
        if let Some(down) = self.down_inject.as_ref().filter(|_| {
            previous.residual.dtype() == mlx::Dtype::Bfloat16
                && matches!(previous.residual.shape().as_slice(), [1, s, 8192] if (1..=crate::nn::product_stable_qmm::stable_rows()).contains(s))
                && matches!(output.shape().as_slice(), [1, s, 2048] if (1..=crate::nn::product_stable_qmm::stable_rows()).contains(s))
                && output.dtype() == mlx::Dtype::Bfloat16
        }) {
            let (residual, normed) = math::vector_inject_norm_on(
                &previous.residual,
                output,
                &previous.injection,
                &self.norm,
                t,
            )?;
            let (activated, injection) = super::qwen4_m5::hc_projection_on(&normed, down, t)?;
            let input = super::qwen4_m5::hc_mix_on(&activated, &self.up, &normed, t)?;
            return Ok(HyperBranch {
                input,
                residual,
                injection,
            });
        }
        // A prefill chunk: the residual update and its stream norms in one
        // dispatch, then the chunk-sized projections.
        if let Some(inject) = self.inject.as_ref().filter(|_| {
            self.down_inject.is_some()
                && self.streams == 4
                && self.hidden == 2048
                && matches!(
                    previous.residual.shape().as_slice(),
                    [1, 5..=i32::MAX, 8192]
                )
                && previous.injection.shape().as_slice().last() == Some(&4)
                && output.shape().as_slice().last() == Some(&2048)
                && [&previous.residual, &previous.injection, output]
                    .iter()
                    .all(|a| a.dtype() == mlx::Dtype::Bfloat16)
        }) {
            let (residual, normed) = math::vector_inject_norm_on(
                &previous.residual,
                output,
                &previous.injection,
                &self.norm,
                t,
            )?;
            let (input, injection) = self.prefill_projections_on(&normed, inject, t)?;
            return Ok(HyperBranch {
                input,
                residual,
                injection,
            });
        }
        self.branch_on(&previous.combine_on(output, t)?, t)
    }

    /// A prefill chunk's branch input and injection gates from its stream norms.
    fn prefill_projections_on(
        &self,
        normed: &Array,
        inject: &Linear,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        let down = self.down.forward_on(normed, target)?;
        let activated = math::hc_activate_on(&down, &self.stream_count, target)?;
        let projected = self.up.forward_on(&activated, target)?;
        super::qwen4_m5::prefill_mix_injection_on(&projected, normed, inject, target)
    }

    pub fn branch_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<HyperBranch> {
        self.branch_with(hyper, false, target)
    }

    /// [`Self::branch_on`] for the bound M1 pair, whose 4-bit weights may use
    /// the fused single-token mix.
    pub(super) fn m1_branch_on(
        &self,
        hyper: &Array,
        target: StreamOrDevice,
    ) -> Result<HyperBranch> {
        self.branch_with(hyper, true, target)
    }

    fn branch_with(
        &self,
        hyper: &Array,
        affine4: bool,
        target: StreamOrDevice,
    ) -> Result<HyperBranch> {
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("final HC mixer has no branch"))?;
        if self.ordinary
            && matches!(target, StreamOrDevice::Default)
            && hyper.shape().as_slice() == [1, 1, 8192]
        {
            let norm = math::vector_grouped_rms_on(hyper, &self.norm, target)?;
            if let Some((input, injection)) =
                super::ordinary_hc::mix(&norm, &self.down, &self.up, inject, affine4, target)?
            {
                return Ok(HyperBranch {
                    input,
                    injection,
                    residual: hyper.clone(),
                });
            }
        }
        let dedicated = hyper.dtype() == mlx::Dtype::Bfloat16
            && matches!(hyper.shape().as_slice(), [1, 1, 8192])
            || hyper.dtype() == mlx::Dtype::Bfloat16
                && crate::nn::product_stable_qmm::q1_batch_armed()
                && matches!(hyper.shape().as_slice(), [1, s, 8192] if (2..=crate::nn::product_stable_qmm::stable_rows()).contains(s));
        let (input, injection) =
            if let Some(combined) = self.down_inject.as_ref().filter(|_| dedicated) {
                let normed = math::vector_grouped_rms_on(hyper, &self.norm, target)?;
                let (activated, injection) =
                    super::qwen4_m5::hc_projection_on(&normed, combined, target)?;
                let input = super::qwen4_m5::hc_mix_on(&activated, &self.up, &normed, target)?;
                (input, injection)
            } else if self.down_inject.is_some()
                && hyper.dtype() == mlx::Dtype::Bfloat16
                && matches!(hyper.shape().as_slice(), [1, 5..=i32::MAX, 8192])
            {
                let normed = math::vector_grouped_rms_on(hyper, &self.norm, target)?;
                self.prefill_projections_on(&normed, inject, target)?
            } else {
                let (input, normed) = self.project_on(hyper, target)?;
                let projected = inject.forward_singleton_gather_on(&normed, target)?;
                (
                    input,
                    math::hc_injection_gate_on(&projected, &self.stream_count, &self.two, target)?,
                )
            };
        Ok(HyperBranch {
            input,
            residual: hyper.clone(),
            injection,
        })
    }

    pub fn final_mix_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<Array> {
        ensure!(
            self.inject.is_none(),
            "branch HC requires residual injection"
        );
        if self.final_projection
            && hyper.dtype() == mlx::Dtype::Bfloat16
            && HyperConnection::small_default(hyper, target)
        {
            let normed = math::vector_grouped_rms_on(hyper, &self.norm, target)?;
            let (act, _) = super::qwen4_m5::hc_projection_on(&normed, &self.down, target)?;
            return super::qwen4_m5::hc_mix_on(&act, &self.up, &normed, target);
        }
        Ok(self.project_on(hyper, target)?.0)
    }
}

pub struct HyperConnection {
    inner: HyperExecution,
}

enum HyperExecution {
    Plain(std::sync::Arc<std::sync::Mutex<HyperWeights>>),
    Compiled {
        weights: std::sync::Arc<std::sync::Mutex<HyperWeights>>,
        graph: mlx::compile::CompiledFn,
    },
}

impl HyperConnection {
    /// The buffers of the joined down and injection projection, when it
    /// replaced the checkpoint's two.
    pub(super) fn joined_arrays(&self) -> Result<Option<Vec<mlx::Array>>> {
        let weights = match &self.inner {
            HyperExecution::Plain(weights) | HyperExecution::Compiled { weights, .. } => weights,
        };
        Ok(weights
            .lock()
            .map_err(|_| anyhow::anyhow!("HC weights poisoned"))?
            .down_inject
            .as_ref()
            .map(Linear::quantized_arrays))
    }

    /// Tile the projections of the verification window; `None` without them.
    pub(super) fn prepare_window_tiles(&self) -> Result<Option<Vec<mlx::Array>>> {
        let HyperExecution::Compiled { weights, .. } = &self.inner else {
            return Ok(None);
        };
        let w = weights
            .lock()
            .map_err(|_| anyhow::anyhow!("HC weights poisoned"))?;
        let down = match &w.down_inject {
            Some(joined) => joined,
            None if w.final_projection => &w.down,
            None => return Ok(None),
        };
        for linear in [down, &w.up] {
            if !linear.prepare_window_tiles(StreamOrDevice::Default)? {
                return Ok(None);
            }
        }
        Ok(Some(
            [down, &w.up]
                .into_iter()
                .filter_map(Linear::window_tiles)
                .flat_map(|tiles| tiles.arrays())
                .collect(),
        ))
    }

    pub(super) fn plain_weights(&self) -> Option<std::sync::Arc<std::sync::Mutex<HyperWeights>>> {
        match &self.inner {
            HyperExecution::Plain(w) => Some(w.clone()),
            _ => None,
        }
    }

    pub(super) fn compiled_weights(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<HyperWeights>>> {
        match &self.inner {
            HyperExecution::Compiled { weights, .. } => Some(weights.clone()),
            HyperExecution::Plain(_) => None,
        }
    }
    /// The connection on the ordinary arithmetic path, M5 kernels off: what
    /// non-Qwen4 checkpoints always run and the reference oracles pin.
    pub fn from_weights_ordinary(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        branch: bool,
    ) -> Result<Self> {
        Self::from_weights(
            source,
            prefix,
            cfg,
            branch,
            super::qwen4_m5::Qwen4M5Profile::default(),
        )
    }

    pub(super) fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        branch: bool,
        profile: super::qwen4_m5::Qwen4M5Profile,
    ) -> Result<Self> {
        let mut weights = HyperWeights::from_weights(source, prefix, cfg, branch)?;
        if !profile.is_enabled() {
            weights.ordinary = true;
            return Ok(Self {
                inner: HyperExecution::Plain(std::sync::Arc::new(std::sync::Mutex::new(weights))),
            });
        }
        weights.prepare_joint_down(cfg.folded_norms)?;
        let weights = std::sync::Arc::new(std::sync::Mutex::new(weights));
        let params = std::sync::Arc::clone(&weights);
        let graph = mlx::compile::compile(
            move |inputs| {
                let _window = profile.window_scope();
                let w = params
                    .lock()
                    .map_err(|_| mlx::Error::Mlx("Qwen4 HC parameters poisoned".into()))?;
                let result: Result<_> = if branch {
                    w.branch_on(inputs[0], StreamOrDevice::Default)
                        .map(|b| vec![b.input, b.injection])
                } else {
                    w.final_mix_on(inputs[0], StreamOrDevice::Default)
                        .map(|y| vec![y])
                };
                result.map_err(|e| mlx::Error::Mlx(e.to_string()))
            },
            mlx::compile::ShapeMode::Fixed,
        )?;
        Ok(Self {
            inner: HyperExecution::Compiled { weights, graph },
        })
    }

    pub(super) fn after_branch_on(
        &self,
        prev: &HyperBranch,
        out: &Array,
        t: StreamOrDevice,
    ) -> Result<HyperBranch> {
        // Decode-sized rows and prefill chunks have fused residual updates.
        if let (HyperExecution::Compiled { weights, .. }, true) = (
            &self.inner,
            Self::small_default(&prev.residual, t) || Self::chunk_default(&prev.residual, t),
        ) {
            return weights
                .lock()
                .map_err(|_| anyhow::anyhow!("HC weights poisoned"))?
                .after_branch_on(prev, out, t);
        }
        self.branch_on(&prev.combine_on(out, t)?, t)
    }

    pub fn branch_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<HyperBranch> {
        match &self.inner {
            HyperExecution::Plain(w) => w
                .lock()
                .map_err(|_| anyhow::anyhow!("HC weights poisoned"))?
                .branch_on(hyper, target),
            HyperExecution::Compiled { graph, .. } if Self::small_default(hyper, target) => {
                let [input, injection] = graph
                    .invoke_metal_block(&[hyper])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 HC branch arity"))?;
                Ok(HyperBranch {
                    input,
                    injection,
                    residual: hyper.clone(),
                })
            }
            HyperExecution::Compiled { weights, .. } => weights
                .lock()
                .map_err(|_| anyhow::anyhow!("Qwen4 HC parameters poisoned"))?
                .branch_on(hyper, target),
        }
    }

    pub fn final_mix_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<Array> {
        match &self.inner {
            HyperExecution::Plain(w) => w
                .lock()
                .map_err(|_| anyhow::anyhow!("HC weights poisoned"))?
                .final_mix_on(hyper, target),
            HyperExecution::Compiled { graph, .. } if Self::small_default(hyper, target) => {
                let [out] = graph
                    .invoke_metal_block(&[hyper])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 HC mixer arity"))?;
                Ok(out)
            }
            HyperExecution::Compiled { weights, .. } => weights
                .lock()
                .map_err(|_| anyhow::anyhow!("Qwen4 HC parameters poisoned"))?
                .final_mix_on(hyper, target),
        }
    }

    fn chunk_default(hyper: &Array, target: StreamOrDevice) -> bool {
        matches!(target, StreamOrDevice::Default)
            && hyper.dtype() == mlx::Dtype::Bfloat16
            && matches!(hyper.shape().as_slice(), [1, 5..=i32::MAX, 8192])
    }

    fn small_default(hyper: &Array, target: StreamOrDevice) -> bool {
        matches!(target, StreamOrDevice::Default)
            && (matches!(hyper.shape().as_slice(), [1, 1, _])
                || (crate::nn::product_stable_qmm::q1_batch_armed()
                    && matches!(hyper.shape().as_slice(), [1, s, _] if (2..=crate::nn::product_stable_qmm::stable_rows()).contains(s))))
    }
}
