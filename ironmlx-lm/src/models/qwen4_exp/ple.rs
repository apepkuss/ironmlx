//! PLE token lookup and dilated short convolution. Both n-gram history and
//! convolution state are request-owned and included in rollback snapshots.
use super::{
    config::FlashTextConfig,
    math::{grouped_residual_rms_on, GroupedRms},
    ple_index::PleHistory,
    ple_rows::PleRows,
};
use crate::{
    core::weights::WeightSource,
    nn::{Conv1d, Conv1dConfig, Linear},
};
use anyhow::{ensure, Context, Result};
use mlx::ops::{
    binary::{add_on, divide_on, maximum_on, multiply_on},
    shape::{concatenate_on, expand_dims_on},
};
use mlx::{Array, StreamOrDevice};
use std::sync::Mutex;

#[derive(Clone)]
pub struct PleState {
    pub history: PleHistory,
    pub convolution: Option<Array>,
    initial_history: PleHistory,
}
impl PleState {
    pub(crate) fn from_history(history: PleHistory) -> Self {
        Self {
            initial_history: history.clone(),
            history,
            convolution: None,
        }
    }
    pub fn reset(&mut self) {
        self.history = self.initial_history.clone();
        self.convolution = None;
    }
}

pub struct PleLayer {
    rows: Mutex<PleRows>,
    key: Linear,
    value: Linear,
    key_norm: GroupedRms,
    query_norm: GroupedRms,
    conv_norm: GroupedRms,
    conv: Conv1d,
    cfg: FlashTextConfig,
    history_rows: i32,
}

impl PleLayer {
    pub fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        rows: PleRows,
    ) -> Result<Self> {
        let channels = cfg
            .hidden_size
            .checked_mul(cfg.hc_count)
            .context("PLE channel overflow")?;
        let dilation = i32::try_from(cfg.ngram_size)?;
        let history_rows = (cfg.ple_conv_kernel_size - 1)
            .checked_mul(dilation)
            .context("PLE history overflow")?;
        let grouped = |name: &str| {
            GroupedRms::new(
                source.tensor(&format!("{prefix}.{name}.weight"))?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )
        };
        Ok(Self {
            rows: Mutex::new(rows),
            key: Linear::from_loader(source, &format!("{prefix}.key_proj"))?,
            value: Linear::from_loader(source, &format!("{prefix}.value_proj"))?,
            key_norm: grouped("norm_key")?,
            query_norm: grouped("norm_query")?,
            conv_norm: grouped("norm_conv")?,
            conv: Conv1d::from_loader(
                source,
                &format!("{prefix}.conv1d"),
                Conv1dConfig {
                    in_channels: channels,
                    out_channels: channels,
                    kernel_size: cfg.ple_conv_kernel_size,
                    stride: 1,
                    padding: 0,
                    dilation,
                    groups: channels,
                },
            )?,
            cfg: cfg.clone(),
            history_rows,
        })
    }

    pub(super) fn load_resident(&self) -> Result<()> {
        self.rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .load_resident()
    }
    pub fn new_state(&self) -> Result<PleState> {
        let history = self
            .rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .index()
            .history();
        Ok(PleState::from_history(history))
    }

    pub fn forward_on(
        &self,
        hidden: &Array,
        tokens: &[u32],
        state: &mut PleState,
        target: StreamOrDevice,
    ) -> Result<Array> {
        self.forward_collect_on(hidden, tokens, None, state, None, target)
    }

    pub(super) fn forward_collect_on(
        &self,
        hidden: &Array,
        tokens: &[u32],
        device_ids: Option<&Array>,
        state: &mut PleState,
        mut snapshots: Option<&mut Vec<PleState>>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let mut histories = Vec::new();
        let cfg = &self.cfg;
        let seq = i32::try_from(device_ids.map_or(tokens.len(), Array::size))?;
        let width = cfg.hidden_size * cfg.hc_count;
        ensure!(
            seq > 0 && hidden.shape().as_slice() == [1, seq, width],
            "invalid PLE B1 input"
        );
        let mut history = state.history.clone();
        let embeddings = {
            let mut rows = self
                .rows
                .lock()
                .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?;
            if let Some(ids) = device_ids {
                histories.resize(seq as usize, history.clone());
                rows.resident()
                    .context("device PLE requires resident rows")?
                    .embeddings(ids, &history, target)?
            } else {
                let indices: Vec<u64> = if snapshots.is_some() {
                    let mut rows_per_position =
                        Vec::with_capacity(tokens.len() * rows.index().heads());
                    for token in tokens {
                        rows_per_position.extend(
                            rows.index()
                                .indices(std::slice::from_ref(token), &mut history)?
                                .into_iter()
                                .flatten(),
                        );
                        histories.push(history.clone());
                    }
                    rows_per_position
                } else {
                    rows.index()
                        .indices(tokens, &mut history)?
                        .into_iter()
                        .flatten()
                        .collect()
                };
                let per_chunk =
                    rows.max_gather_rows() / rows.index().heads() * rows.index().heads();
                // A single decode token is one small gather inside its staging
                // reservation, so it is left to the forward's own evaluation.
                // Longer inputs keep the wait that frees each chunk's staging.
                let wait = seq > 1 && (snapshots.is_none() || indices.len() > per_chunk);
                let mut chunks = Vec::new();
                for chunk in indices.chunks(per_chunk) {
                    chunks.push(rows.gather_on(chunk, wait, target)?);
                }
                let refs: Vec<&Array> = chunks.iter().collect();
                let embeddings = mlx::ops::shape::concatenate_on(&refs, 0, target)?
                    .reshape_on([1, seq, cfg.ple_embed_dim], target)?;
                if wait {
                    embeddings.eval()?;
                }
                embeddings
            }
        };
        let norm = |x: &Array, norm: &GroupedRms| {
            if snapshots.is_some() {
                super::math::vector_grouped_rms_on(x, norm, target)
            } else {
                grouped_residual_rms_on(x, norm, target)
            }
        };
        let keys = norm(&self.key.forward_on(&embeddings, target)?, &self.key_norm)?
            .reshape_on([1, seq, cfg.hc_count, cfg.hidden_size], target)?;
        let queries = norm(hidden, &self.query_norm)?
            .reshape_on([1, seq, cfg.hc_count, cfg.hidden_size], target)?;
        let values = self.value.forward_on(&embeddings, target)?;
        let gate = multiply_on(&keys, &queries, target)?.sum_on(-1, true, target)?;
        let scalar = |value| -> Result<Array> {
            Ok(Array::try_from((&[value][..], ()))?.astype_on(gate.dtype(), target)?)
        };
        let gate = divide_on(&gate, &scalar((cfg.hidden_size as f32).sqrt())?, target)?;
        let magnitude =
            maximum_on(&gate.abs_on(target)?, &scalar(1e-6)?, target)?.sqrt_on(target)?;
        let gate = multiply_on(&gate.sign_on(target)?, &magnitude, target)?.sigmoid_on(target)?;
        let gated = multiply_on(&gate, &expand_dims_on(&values, -2, target)?, target)?
            .reshape_on([1, seq, width], target)?;
        let normed = norm(&gated, &self.conv_norm)?;
        let initial;
        let previous = match &state.convolution {
            Some(previous) => {
                ensure!(
                    previous.shape().as_slice() == [1, self.history_rows, width]
                        && previous.dtype() == hidden.dtype(),
                    "PLE convolution state mismatch"
                );
                previous
            }
            None => {
                initial = Array::zeros([1, self.history_rows, width], hidden.dtype())?;
                &initial
            }
        };
        let conv_input = concatenate_on(&[previous, &normed], 1, target)?;
        let fast = crate::nn::product_stable_qmm::q1_batch_armed()
            && seq <= 4
            && width == 8192
            && self.conv.bias().is_none()
            && self.conv.weight().shape().as_slice() == [width, 4, 1]
            && conv_input.dtype() == mlx::Dtype::Bfloat16
            && self.conv.weight().dtype() == conv_input.dtype();
        let output = if fast {
            m5_conv_residual(
                &conv_input,
                self.conv.weight(),
                &gated,
                i32::try_from(cfg.ngram_size)?,
                target,
            )?
        } else {
            let convolved = self.conv.forward_on(&conv_input, target)?;
            let activated = multiply_on(&convolved, &convolved.sigmoid_on(target)?, target)?;
            add_on(&gated, &activated, target)?
        };
        let convolution =
            conv_input.slice(&[0, seq, 0][..], &[1, seq + self.history_rows, width][..])?;
        if let Some(snapshots) = snapshots.as_mut() {
            for (i, history) in histories.into_iter().enumerate() {
                let end = i32::try_from(i + 1)?;
                snapshots.push(PleState {
                    history,
                    convolution: Some(conv_input.slice_on(
                        [0, end, 0],
                        [1, end + self.history_rows, width],
                        target,
                    )?),
                    initial_history: state.initial_history.clone(),
                });
            }
        }
        state.history = history;
        state.convolution = Some(convolution);
        Ok(output)
    }
}

fn m5_conv_residual(
    input: &Array,
    weights: &Array,
    gated: &Array,
    dilation: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_ple_convolution")
            .inputs(&["x", "w", "gated"])
            .outputs(&["out"])
            .source(
                r#"
            const uint c=thread_position_in_grid.x, t=thread_position_in_grid.y;
            float z=0.f;
            for(uint i=0;i<4;++i) z=metal::fma(float(x[(t+i*DILATION)*8192+c]),float(w[c*4+i]),z);
            const bfloat value=bfloat(z);
            const auto e=1/(1+metal::precise::exp(metal::abs(value)));
            const bfloat sig=value<0?e:1-e;
            const bfloat activated=bfloat(float(value)*float(sig));
            out[t*8192+c]=bfloat(float(gated[t*8192+c])+float(activated));
            "#,
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let shape = gated.shape();
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[input, weights, gated])
        .output_shapes(&[Shape::from(shape.as_slice())])
        .output_dtypes(&[gated.dtype()])
        .template_int("DILATION", dilation)
        .grid(8192, shape.as_slice()[1], 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m5_depthwise_residual_matches_causal_convolution() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let noise = |shape: &[i32], seed| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?
                .astype(mlx::Dtype::Bfloat16)?)
        };
        for seq in 1..=4 {
            let w = noise(&[8192, 4, 1], 9)?;
            let x = noise(&[1, seq + 9, 8192], 11)?;
            let gated = noise(&[1, seq, 8192], 12)?;
            let value = mlx::ops::conv::conv1d_on(&x, &w, 1, 0, 3, 8192, t)?;
            let expected = &gated + &(&value * &value.sigmoid_on(t)?);
            let result = m5_conv_residual(&x, &w, &gated, 3, t)?;
            assert!(
                result
                    .not_equal(&expected)?
                    .astype(mlx::Dtype::Int32)?
                    .reshape([-1])?
                    .to_vec::<i32>()?
                    .into_iter()
                    .all(|v| v == 0),
                "sequence {seq}"
            );
        }
        Ok(())
    }
}
