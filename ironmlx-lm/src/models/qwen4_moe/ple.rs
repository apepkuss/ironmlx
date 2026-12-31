//! PLE token lookup and dilated short convolution. Both n-gram history and
//! convolution state are request-owned and included in rollback snapshots.
use super::{
    config::FlashTextConfig,
    math::{grouped_residual_rms_on, GroupedRms},
    ple_rows::PleRows,
};
use crate::core::load_observer::CancelFlag;
pub use crate::models::flash_core::layer_state::PleState;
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

/// How the device finds the rows of a verification window whose tokens the
/// host has not seen.
#[derive(Clone, Copy)]
pub(super) enum DeviceLookup<'a> {
    /// The window's tokens, looked up in the resident table.
    Tokens(&'a Array),
    /// [`PleLayer::stage_on`]'s rows for at least the window's tokens.
    Staged(&'a Array),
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
            GroupedRms::from_checkpoint(
                source.tensor(&format!("{prefix}.{name}.weight"))?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.folded_norms,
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

    /// Tiled copies of the key and value projections for a verification
    /// window; `None` when a layout has no window kernel.
    pub(super) fn prepare_window_tiles(&self) -> Result<Option<Vec<Array>>> {
        let mut arrays = Vec::new();
        for linear in [&self.key, &self.value] {
            if !linear.prepare_window_tiles(StreamOrDevice::Default)? {
                return Ok(None);
            }
            arrays.extend(linear.window_tiles().into_iter().flat_map(|t| t.arrays()));
        }
        Ok(Some(arrays))
    }

    /// The gated values of a window and their norm, `[1, seq, 8192]` each.
    /// `None` for layouts the kernel does not take.
    fn window_gate_on(
        &self,
        hidden: &Array,
        embeddings: &Array,
        seq: i32,
        target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        use mlx::{Dtype, MetalKernel, Shape};
        use std::sync::OnceLock;
        let norms = [&self.key_norm, &self.query_norm, &self.conv_norm];
        if hidden.dtype() != Dtype::Bfloat16
            || (self.cfg.hidden_size, self.cfg.hc_count) != (2048, 4)
            || norms.iter().any(|n| (n.width, n.group) != (8192, 2048))
        {
            return Ok(None);
        }
        let keys = self.key.forward_on(embeddings, target)?;
        let values = self.value.forward_on(embeddings, target)?;
        if keys.dtype() != Dtype::Bfloat16 || values.dtype() != Dtype::Bfloat16 {
            return Ok(None);
        }
        static SLOT: OnceLock<MetalKernel> = OnceLock::new();
        if SLOT.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_ple_gate")
                .inputs(&[
                    "keys",
                    "hidden",
                    "values",
                    "key_norm",
                    "query_norm",
                    "conv_norm",
                    "eps",
                ])
                .outputs(&["gated", "normed"])
                .source(include_str!("qwen4_m5_ple_gate.metal"))
                .build()?;
            let _ = SLOT.set(kernel);
        }
        let eps = self.key_norm.eps.cast.reshape_on([1], target)?;
        let shape = Shape::from([1, seq, 8192]);
        let mut out = SLOT
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                &keys,
                hidden,
                &values,
                &self.key_norm.gamma,
                &self.query_norm.gamma,
                &self.conv_norm.gamma,
                &eps,
            ])
            .output_shapes(&[shape.clone(), shape])
            .output_dtypes(&[Dtype::Bfloat16; 2])
            .grid(512, seq * 4, 1)
            .threadgroup(512, 1, 1)
            .stream(target)
            .dispatch()?;
        Ok(Some((out.take_at(0)?, out.take_at(0)?)))
    }

    pub(super) fn load_resident(&self, lease: bool, cancelled: &CancelFlag) -> Result<()> {
        self.rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .load_resident(lease, cancelled)
    }
    pub(super) fn release_resident(&self) -> Result<bool> {
        Ok(self
            .rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .release_resident())
    }
    /// See [`PleRows::fill_file_cache`].
    pub(super) fn fill_file_cache(&self) -> Result<()> {
        self.rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .fill_file_cache()
    }
    /// Start reading the rows of a window of `ids` `[1, W]` that follow
    /// `parents` `[W]` and `state`. `None` when the table is resident.
    pub(super) fn stage_on(
        &self,
        windows: &[(&Array, &Array, &PleState)],
        target: StreamOrDevice,
    ) -> Result<Option<Vec<Array>>> {
        let mut rows = self
            .rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?;
        if rows.resident().is_some() {
            return Ok(None);
        }
        rows.stream()?
            .stage_on(
                &windows
                    .iter()
                    .map(|(ids, parents, state)| (*ids, *parents, &state.history))
                    .collect::<Vec<_>>(),
                target,
            )
            .map(Some)
    }
    /// [`Self::stage_on`] for tokens and parents the host has seen.
    pub(super) fn stage_seen_on(
        &self,
        windows: &[(&[u32], &[i32], &PleState)],
        target: StreamOrDevice,
    ) -> Result<Option<Vec<Array>>> {
        let mut rows = self
            .rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?;
        if rows.resident().is_some() {
            return Ok(None);
        }
        rows.stream()?
            .stage_seen_on(
                &windows
                    .iter()
                    .map(|(tokens, parents, state)| (*tokens, *parents, &state.history))
                    .collect::<Vec<_>>(),
                target,
            )
            .map(Some)
    }
    /// Whether every window staged so far got its rows.
    pub(super) fn check_staged(&self) -> Result<()> {
        self.rows
            .lock()
            .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?
            .stream()?
            .check()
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
        lookup: Option<DeviceLookup>,
        state: &mut PleState,
        mut snapshots: Option<&mut Vec<PleState>>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let mut histories = Vec::new();
        let cfg = &self.cfg;
        let seq = match lookup {
            Some(DeviceLookup::Tokens(ids)) => i32::try_from(ids.size())?,
            Some(DeviceLookup::Staged(_)) => hidden.shape().as_slice()[1],
            None => i32::try_from(tokens.len())?,
        };
        let width = cfg.hidden_size * cfg.hc_count;
        ensure!(
            seq > 0 && hidden.shape().as_slice() == [1, seq, width],
            "invalid PLE B1 input"
        );
        let mut history = state.history.clone();
        // A verification window's rows follow their parents; any other input
        // is a run of positions.
        let tree = snapshots
            .is_some()
            .then(|| super::window_tree::current(seq as usize))
            .transpose()?;
        let embeddings = {
            let mut rows = self
                .rows
                .lock()
                .map_err(|_| anyhow::anyhow!("PLE cache lock poisoned"))?;
            if let Some(DeviceLookup::Staged(staged)) = lookup {
                histories.resize(seq as usize, history.clone());
                rows.stream()?.embeddings(staged, seq, target)?
            } else if let Some(DeviceLookup::Tokens(ids)) = lookup {
                histories.resize(seq as usize, history.clone());
                rows.resident()
                    .context("device PLE requires resident rows")?
                    .embeddings(
                        ids,
                        &history,
                        tree.as_ref()
                            .context("device PLE needs a verification window")?
                            .array(),
                        target,
                    )?
            } else if let Some(per_chunk) = rows
                .chunk_gather_rows(tokens.len())
                .filter(|_| tree.is_none())
            {
                // A prefill chunk's rows take the host ten milliseconds and
                // more: to work out, to read those the cache lacks and to
                // decode. The submission of the layers before this one lasts
                // about as long as they take the GPU, so another thread
                // gathers the rows meanwhile and the GPU waits for neither.
                let phase = crate::core::paging_stats::current_phase();
                let width = rows.row_width();
                let (cache, history) = (&mut *rows, &mut history);
                let host = std::thread::scope(|scope| {
                    let gather = scope.spawn(move || -> Result<Vec<Vec<half::bf16>>> {
                        let _phase = crate::core::paging_stats::PhaseGuard::enter(phase);
                        let indices: Vec<u64> = cache
                            .index()
                            .indices(tokens, history)?
                            .into_iter()
                            .flatten()
                            .collect();
                        cache.prefetch(&indices, || Ok(()))?;
                        let host = indices
                            .chunks(per_chunk)
                            .map(|chunk| cache.gather_host(chunk))
                            .collect();
                        cache.finish_prefetch();
                        host
                    });
                    let submitted = mlx::transforms::async_eval(&[hidden]);
                    let host = gather
                        .join()
                        .map_err(|_| anyhow::anyhow!("PLE gather thread panicked"))?;
                    submitted?;
                    host
                })?;
                let chunks = host
                    .iter()
                    .map(|rows| PleRows::host_rows_on(rows, width))
                    .collect::<Result<Vec<_>>>()?;
                let refs: Vec<&Array> = chunks.iter().collect();
                mlx::ops::shape::concatenate_on(&refs, 0, target)?
                    .reshape_on([1, seq, cfg.ple_embed_dim], target)?
            } else {
                let indices: Vec<u64> = if let Some(tree) = &tree {
                    let mut rows_per_position =
                        Vec::with_capacity(tokens.len() * rows.index().heads());
                    let base = history.clone();
                    for (token, &parent) in tokens.iter().zip(tree.parents()) {
                        history = histories.get(parent as usize).unwrap_or(&base).clone();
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
                // Resident rows stage nothing.
                let staged =
                    !crate::nn::product_stable_qmm::chunk_armed() || rows.resident().is_none();
                let wait = staged && seq > 1 && (snapshots.is_none() || indices.len() > per_chunk);
                // The rows of a prefill chunk take the host tens of
                // milliseconds: the layers before this one run meanwhile, and
                // nothing here waits for them. The rows gathered stay a few
                // megabytes of host memory until the chunk is evaluated.
                let submit = || -> Result<()> {
                    if wait {
                        mlx::transforms::async_eval(&[hidden])?;
                    }
                    Ok(())
                };
                // A whole lookup's missing rows are read together, during
                // the submission.
                if indices.len() > per_chunk {
                    rows.prefetch(&indices, submit)?;
                } else {
                    submit()?;
                }
                let mut chunks = Vec::new();
                for chunk in indices.chunks(per_chunk) {
                    chunks.push(rows.gather_on(chunk, false, target)?);
                }
                rows.finish_prefetch();
                let refs: Vec<&Array> = chunks.iter().collect();
                mlx::ops::shape::concatenate_on(&refs, 0, target)?
                    .reshape_on([1, seq, cfg.ple_embed_dim], target)?
            }
        };
        // A verification window takes the gate in one dispatch: its operator
        // chain would hold up the first layers the host submits.
        let fused = if crate::nn::product_stable_qmm::window_armed() {
            self.window_gate_on(hidden, &embeddings, seq, target)?
        } else {
            None
        };
        let (gated, normed) = if let Some(outputs) = fused {
            outputs
        } else {
            let norm = |x: &Array, norm: &GroupedRms| {
                // The one-dispatch kernel rounds as the op chain does.
                if snapshots.is_some() || crate::nn::product_stable_qmm::chunk_armed() {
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
            let gate =
                multiply_on(&gate.sign_on(target)?, &magnitude, target)?.sigmoid_on(target)?;
            let gated = multiply_on(&gate, &expand_dims_on(&values, -2, target)?, target)?
                .reshape_on([1, seq, width], target)?;
            let normed = norm(&gated, &self.conv_norm)?;
            (gated, normed)
        };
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
        let fast = (crate::nn::product_stable_qmm::q1_batch_armed()
            && seq <= crate::nn::product_stable_qmm::stable_rows()
            || crate::nn::product_stable_qmm::chunk_armed())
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
                tree.as_deref().filter(|tree| !tree.is_chain()),
                target,
            )?
        } else {
            ensure!(
                tree.as_deref().is_none_or(|tree| tree.is_chain()),
                "a window tree needs the M5 PLE convolution"
            );
            let convolved = self.conv.forward_on(&conv_input, target)?;
            let activated = multiply_on(&convolved, &convolved.sigmoid_on(target)?, target)?;
            add_on(&gated, &activated, target)?
        };
        let convolution =
            conv_input.slice(&[0, seq, 0][..], &[1, seq + self.history_rows, width][..])?;
        if let (Some(snapshots), Some(tree)) = (snapshots.as_mut(), &tree) {
            for (row, history) in histories.into_iter().enumerate() {
                // The last inputs of the row's path, which a chain holds as
                // one run.
                let path = tree.path(row);
                let end = i32::try_from(row + 1)?;
                let window = if path.len() == row + 1 {
                    conv_input.slice_on([0, end, 0], [1, end + self.history_rows, width], target)?
                } else {
                    let rows: Vec<i32> = (0..self.history_rows)
                        .chain(path.iter().map(|r| self.history_rows + r))
                        .skip(path.len())
                        .collect();
                    let rows = Array::try_from((rows.as_slice(), [self.history_rows]))?;
                    mlx::ops::indexing::take_on(&conv_input, &rows, 1, target)?
                };
                snapshots.push(PleState {
                    history,
                    convolution: Some(window),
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
    tree: Option<&super::window_tree::WindowTree>,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_ple_convolution")
            .inputs(&["x", "w", "gated", "taps"])
            .outputs(&["out"])
            .source(
                r#"
            const uint c=thread_position_in_grid.x, t=thread_position_in_grid.y;
            float z=0.f;
            for(uint i=0;i<4;++i) {
              const uint from=TREE?uint(taps[t*4+i]):t+i*DILATION;
              z=metal::fma(float(x[from*8192+c]),float(w[c*4+i]),z);
            }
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
    let rows = shape.as_slice()[1];
    // The input rows a tree's outputs read, spaced by the dilation along
    // their paths; a run of positions needs none.
    let mut taps: Vec<i32> = Vec::new();
    if let Some(tree) = tree {
        for row in 0..tree.rows() {
            let path: Vec<i32> = (0..3 * dilation)
                .chain(tree.path(row).iter().map(|r| 3 * dilation + r))
                .collect();
            let last = path.len() - 1;
            taps.extend((0..4).rev().map(|i| path[last - i * dilation as usize]));
        }
    } else {
        taps.push(0);
    }
    let taps = Array::try_from((taps.as_slice(), [taps.len() as i32]))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[input, weights, gated, &taps])
        .output_shapes(&[Shape::from(shape.as_slice())])
        .output_dtypes(&[gated.dtype()])
        .template_int("DILATION", dilation)
        .template_int("TREE", i32::from(tree.is_some()))
        .grid(8192, rows, 1)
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
        for seq in [1, 2, 3, 4, 700] {
            let w = noise(&[8192, 4, 1], 9)?;
            let x = noise(&[1, seq + 9, 8192], 11)?;
            let gated = noise(&[1, seq, 8192], 12)?;
            let value = mlx::ops::conv::conv1d_on(&x, &w, 1, 0, 3, 8192, t)?;
            let expected = &gated + &(&value * &value.sigmoid_on(t)?);
            let result = m5_conv_residual(&x, &w, &gated, 3, None, t)?;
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
