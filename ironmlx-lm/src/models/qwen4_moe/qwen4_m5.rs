//! Model-local dispatch for the Qwen4 MoE M5+ path.
use crate::models::flash_core::math::ActivationTable;
use crate::nn::moe_fast_path;
use anyhow::{bail, Context, Result};

/// Why the Qwen4 M5 path is or is not in use, as reported in health.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Qwen4M5Status {
    /// Not a Qwen4 MoE model.
    #[default]
    NotApplicable,
    Enabled,
    /// Enabled without the MTP vocabulary tables, which did not fit.
    EnabledWithoutMtpTables,
    DisabledByEnvironment,
    DisabledPagedExperts,
    DisabledUnsupportedGpu,
    /// Its dedicated weights did not fit beside the configured context.
    DisabledInsufficientMemory,
}

impl Qwen4M5Status {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::NotApplicable => "qwen4_m5_not_applicable",
            Self::Enabled => "qwen4_m5_enabled",
            Self::EnabledWithoutMtpTables => "qwen4_m5_enabled_without_mtp_tables",
            Self::DisabledByEnvironment => "qwen4_m5_disabled_by_environment",
            Self::DisabledPagedExperts => "qwen4_m5_disabled_paged_experts",
            Self::DisabledUnsupportedGpu => "qwen4_m5_disabled_unsupported_gpu",
            Self::DisabledInsufficientMemory => "qwen4_m5_disabled_insufficient_memory",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Qwen4M5Profile {
    enabled: bool,
    mtp_tables: bool,
    status: Qwen4M5Status,
}

impl Qwen4M5Profile {
    pub(super) fn for_model(resident_experts: bool) -> Result<Self> {
        let disabled = |status| Self {
            enabled: false,
            mtp_tables: false,
            status,
        };
        let requested = match std::env::var("IRONMLX_QWEN4_M5") {
            Ok(mode) if mode == "on" => true,
            Ok(mode) if mode == "off" => false,
            Ok(_) => bail!("IRONMLX_QWEN4_M5 must be on or off"),
            Err(std::env::VarError::NotPresent) => true,
            Err(err) => return Err(err).context("reading IRONMLX_QWEN4_M5"),
        };
        let profile = if !requested {
            disabled(Qwen4M5Status::DisabledByEnvironment)
        } else if !resident_experts {
            disabled(Qwen4M5Status::DisabledPagedExperts)
        } else if !(crate::nn::m5_affine4::tensor_unit_available()
            && mlx::metal::nax_available().unwrap_or(false))
        {
            disabled(Qwen4M5Status::DisabledUnsupportedGpu)
        } else {
            Self {
                enabled: true,
                mtp_tables: true,
                status: Qwen4M5Status::Enabled,
            }
        };
        tracing::debug!(
            requested,
            eligible = profile.enabled,
            status = profile.status.as_str(),
            "Qwen4 MoE M5 profile"
        );
        Ok(profile)
    }

    /// The M5 path without its MTP vocabulary tables: drafts use the
    /// ordinary projection.
    pub(super) fn without_mtp_tables(self) -> Self {
        Self {
            mtp_tables: false,
            status: if self.enabled {
                Qwen4M5Status::EnabledWithoutMtpTables
            } else {
                self.status
            },
            ..self
        }
    }

    pub(super) fn disabled_for_memory() -> Self {
        Self {
            enabled: false,
            mtp_tables: false,
            status: Qwen4M5Status::DisabledInsufficientMemory,
        }
    }

    pub(super) fn is_enabled(self) -> bool {
        self.enabled
    }

    pub(super) fn mtp_tables_enabled(self) -> bool {
        self.enabled && self.mtp_tables
    }

    pub(crate) fn status(self) -> Qwen4M5Status {
        self.status
    }

    pub(super) fn cos_sin_on(
        self,
        rope: &crate::nn::Mrope,
        positions: &mlx::Array,
        target: mlx::StreamOrDevice,
    ) -> Result<(mlx::Array, mlx::Array)> {
        use mlx::{Dtype, MetalKernel, Shape};
        use std::sync::OnceLock;
        let shape = positions.shape();
        let Some((freq, [_, height, width])) = rope.interleaved_frequencies() else {
            return rope.cos_sin(positions);
        };
        let &[3, 1, seq] = shape.as_slice() else {
            return rope.cos_sin(positions);
        };
        if !self.enabled
            || freq.shape().as_slice() != [32]
            || *height > 11
            || *width > 10
            || !matches!(
                positions.dtype(),
                Dtype::Int32 | Dtype::Int64 | Dtype::Uint32
            )
        {
            return rope.cos_sin(positions);
        }
        static SLOT: OnceLock<MetalKernel> = OnceLock::new();
        if SLOT.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_mrope_angles")
                .inputs(&["ids", "freq"])
                .outputs(&["c", "s"])
                .ensure_row_contiguous(false)
                .source(
                    r#"uint d=thread_position_in_grid.x, t=thread_position_in_grid.y;
                    uint a=d%3;
                    uint stream=(a==1 && d/3<HEIGHT) ? 1 : ((a==2 && d/3<WIDTH) ? 2 : 0);
                    float angle=float(ids[stream*ids_strides[0]+t*ids_strides[2]])*freq[d];
                    float co=metal::precise::cos(angle),si=metal::precise::sin(angle);
                    c[t*64+d]=co; c[t*64+32+d]=co;
                    s[t*64+d]=si; s[t*64+32+d]=si;"#,
                )
                .build()?;
            let _ = SLOT.set(kernel);
        }
        let shape = Shape::from([1, seq, 64]);
        let mut out = SLOT
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[positions, freq])
            .output_shapes(&[shape.clone(), shape])
            .output_dtypes(&[Dtype::Float32, Dtype::Float32])
            .template_int("HEIGHT", *height)
            .template_int("WIDTH", *width)
            .grid(32, seq, 1)
            .threadgroup(32, 1, 1)
            .stream(target)
            .dispatch()?;
        Ok((out.take_at(0)?, out.take_at(0)?))
    }

    /// Reuse the fused router and gather-index cache for the resident experts.
    pub(super) fn expert_scope(self) -> Option<moe_fast_path::Scope> {
        self.enabled.then(moe_fast_path::scope)
    }
}

#[cfg(test)]
use super::index_scores::select_blocks_on;

use crate::{
    core::cache::GatedDeltaCache,
    models::qwen3_5_moe::SparseMoeBlock,
    nn::{GatedDeltaNet, GatedDeltaNetConfig},
};
use mlx::{
    compile::{compile, CompiledFn, ShapeMode},
    Array, StreamOrDevice,
};
use std::sync::{Arc, Mutex};

struct Compiled<T> {
    weights: Arc<Mutex<T>>,
    graph: CompiledFn,
}

impl<T: Send + 'static> Compiled<T> {
    fn new(
        weights: T,
        trace: impl Fn(&T, &[&Array]) -> Result<Vec<Array>> + Send + 'static,
    ) -> Result<Self> {
        let weights = Arc::new(Mutex::new(weights));
        let params = Arc::clone(&weights);
        let graph = compile(
            move |inputs| {
                let weights = params
                    .lock()
                    .map_err(|_| mlx::Error::Mlx("Qwen4 M5 weights poisoned".into()))?;
                trace(&weights, inputs).map_err(|e| mlx::Error::Mlx(e.to_string()))
            },
            ShapeMode::Fixed,
        )?;
        Ok(Self { weights, graph })
    }

    fn weights(&self) -> Result<std::sync::MutexGuard<'_, T>> {
        self.weights
            .lock()
            .map_err(|_| anyhow::anyhow!("Qwen4 M5 weights poisoned"))
    }
}

pub(super) struct Experts(Compiled<SparseMoeBlock>);

impl Experts {
    pub(super) fn new(weights: SparseMoeBlock) -> Result<Self> {
        Ok(Self(Compiled::new(weights, |moe, inputs| {
            let _scope = moe_fast_path::scope();
            let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
            let _stable_router = crate::nn::position_stable_linear::scope();
            if let [x, residual, injection] = inputs {
                let branch = super::hyper::HyperBranch {
                    input: (*x).clone(),
                    residual: (*residual).clone(),
                    injection: (*injection).clone(),
                };
                return Ok(vec![moe.forward_qwen4_branch_on(
                    &branch,
                    StreamOrDevice::Default,
                    0,
                )?]);
            }
            Ok(vec![moe.forward_on(
                inputs[0],
                StreamOrDevice::Default,
                0,
            )?])
        })?))
    }
    pub(super) fn forward_branch_on(
        &self,
        branch: &super::hyper::HyperBranch,
        target: StreamOrDevice,
        layer: i32,
    ) -> Result<Array> {
        if matches!(target, StreamOrDevice::Default)
            && matches!(branch.input.shape().as_slice(), [1, 1..=4, 2048])
            && matches!(branch.residual.shape().as_slice(), [1, 1..=4, 8192])
        {
            let [out] = self
                .0
                .graph
                .invoke_metal_block(&[&branch.input, &branch.residual, &branch.injection])?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Qwen4 M5 hyper expert arity"))?;
            return Ok(out);
        }
        combine_on(
            branch,
            &self.forward_on(&branch.input, target, layer)?,
            target,
        )
    }
    pub(super) fn forward_on(
        &self,
        x: &Array,
        target: StreamOrDevice,
        layer: i32,
    ) -> Result<Array> {
        if matches!(target, StreamOrDevice::Default)
            && matches!(x.shape().as_slice(), [1, 1..=4, _])
        {
            let [output] = self
                .0
                .graph
                .invoke_metal_block(&[x])?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Qwen4 M5 expert graph arity"))?;
            return Ok(output);
        }
        self.0.weights()?.forward_on(x, target, layer)
    }
}

/// A branch's residual update; a prefill chunk's in one dispatch (the op
/// chain's BF16 product and sum).
pub(super) fn combine_on(
    branch: &super::hyper::HyperBranch,
    output: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    let chunk = matches!(branch.residual.shape().as_slice(), [1, 5..=i32::MAX, 8192])
        && branch.injection.shape().as_slice().last() == Some(&4)
        && output.shape().as_slice().last() == Some(&2048)
        && [&branch.residual, &branch.injection, output]
            .iter()
            .all(|a| a.dtype() == mlx::Dtype::Bfloat16);
    if chunk {
        return super::math::vector_inject_on(&branch.residual, output, &branch.injection, target);
    }
    branch.combine_on(output, target)
}

pub(super) struct Delta {
    config: GatedDeltaNetConfig,
    weights: DeltaWeights,
}
enum DeltaWeights {
    Plain(Arc<Mutex<GatedDeltaNet>>),
    M5(Compiled<GatedDeltaNet>),
}
impl Delta {
    pub(super) fn new(mut gdn: GatedDeltaNet, profile: Qwen4M5Profile) -> Result<Self> {
        let config = *gdn.config();
        let weights = if profile.is_enabled() {
            gdn.fuse_prefill_stages();
            DeltaWeights::M5(Compiled::new(gdn, Self::trace)?)
        } else {
            DeltaWeights::Plain(Arc::new(Mutex::new(gdn)))
        };
        Ok(Self { config, weights })
    }
    pub(super) fn trace(gdn: &GatedDeltaNet, inputs: &[&Array]) -> Result<Vec<Array>> {
        let config = gdn.config();
        // An occupied one-row cache selects the ordinary Q1 recurrence.
        // Only tensor states enter the trace; offsets remain host-owned.
        let mut cache = GatedDeltaCache::new_with_cap(
            1,
            config.conv_kernel_size,
            config.conv_dim(),
            config.num_v_heads,
            config.head_v_dim,
            config.head_k_dim,
            inputs[0].dtype(),
            9,
        )?;
        cache.update_conv(inputs[1].clone());
        cache.update_recurrent(inputs[2].clone());
        cache.advance(&[1])?;
        let width = inputs[0].shape().as_slice()[1] as usize;
        let mut prefixes = Vec::new();
        let y = gdn.forward_with_prefixes_on(
            inputs[0],
            None,
            None,
            Some(&mut cache),
            StreamOrDevice::Default,
            0,
            (width > 1).then_some(&mut prefixes),
        )?;
        let mut outputs = vec![y];
        if width == 1 {
            outputs.extend([cache.conv_state().clone(), cache.recurrent_state().clone()]);
        } else {
            outputs.extend(prefixes);
        }
        Ok(outputs)
    }
    /// One token for each of 2 to 4 requests, `x` `[B, 1, H]`, with the
    /// requests' states stacked on axis 0. Every row's arithmetic is its own
    /// width-1 [`Self::trace`]. Returns `[y, conv, recurrent]`.
    fn trace_rows(
        gdn: &GatedDeltaNet,
        x: &Array,
        conv: &Array,
        recurrent: &Array,
    ) -> Result<[Array; 3]> {
        let config = gdn.config();
        let rows = x.shape().as_slice()[0];
        let mut cache = GatedDeltaCache::new_with_cap(
            rows,
            config.conv_kernel_size,
            config.conv_dim(),
            config.num_v_heads,
            config.head_v_dim,
            config.head_k_dim,
            x.dtype(),
            9,
        )?;
        cache.update_conv(conv.clone());
        cache.update_recurrent(recurrent.clone());
        cache.advance(&vec![1; rows as usize])?;
        let y = gdn.forward_with_prefixes_on(
            x,
            None,
            None,
            Some(&mut cache),
            StreamOrDevice::Default,
            0,
            None,
        )?;
        Ok([
            y,
            cache.conv_state().clone(),
            cache.recurrent_state().clone(),
        ])
    }
    /// The buffers of the fused input projection, when the checkpoint's
    /// projections were replaced by one.
    pub(super) fn fused_input_arrays(&self) -> Result<Option<Vec<Array>>> {
        let fused = |gdn: &GatedDeltaNet| {
            gdn.fused_input_projection()
                .map(crate::nn::Linear::quantized_arrays)
        };
        match &self.weights {
            DeltaWeights::Plain(gdn) => {
                let gdn = gdn.lock().map_err(|_| anyhow::anyhow!("GDN poisoned"))?;
                Ok(fused(&gdn))
            }
            DeltaWeights::M5(compiled) => Ok(fused(&*compiled.weights()?)),
        }
    }
    pub(super) fn plain_weights(&self) -> Option<Arc<Mutex<GatedDeltaNet>>> {
        match &self.weights {
            DeltaWeights::Plain(w) => Some(w.clone()),
            _ => None,
        }
    }
    pub(super) fn config(&self) -> &GatedDeltaNetConfig {
        &self.config
    }
    pub(super) fn forward_on(
        &self,
        x: &Array,
        cache: &mut GatedDeltaCache,
        target: StreamOrDevice,
        index: i32,
    ) -> Result<Array> {
        match &self.weights {
            DeltaWeights::M5(compiled)
                if matches!(target, StreamOrDevice::Default)
                    && matches!(x.shape().as_slice(), [1, 1, _])
                    && cache.offsets()[0] > 0 =>
            {
                let [y, conv, state] = compiled
                    .graph
                    .invoke_metal_block(&[x, cache.conv_state(), cache.recurrent_state()])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 M5 GDN graph arity"))?;
                cache.advance(&[1])?;
                cache.update_conv(conv);
                cache.update_recurrent(state);
                Ok(y)
            }
            DeltaWeights::M5(compiled) => {
                compiled
                    .weights()?
                    .forward_on(x, None, None, Some(cache), target, index)
            }
            DeltaWeights::Plain(gdn) => gdn
                .lock()
                .map_err(|_| anyhow::anyhow!("GDN poisoned"))?
                .forward_on(x, None, None, Some(cache), target, index),
        }
    }
}

/// Evaluate several router rows with the same per-lane FP32 accumulation
/// and shuffle-down tree as the native Q1 BF16 GEMV.
pub(crate) fn router_rank_on(
    logits: &Array,
    norm: bool,
    t: StreamOrDevice,
) -> Result<(Array, Array)> {
    use std::sync::OnceLock;
    static SLOT: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_router_rank")
            .inputs(&["logits"])
            .outputs(&["scores", "ids"])
            .source(include_str!("qwen4_m5_router_rank.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let rows = logits.shape().as_slice()[0];
    let shape = mlx::Shape::from([rows, 8]);
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[logits])
        .output_shapes(&[shape.clone(), shape])
        .output_dtypes(&[mlx::Dtype::Bfloat16, mlx::Dtype::Uint32])
        .template_int("NORM", i32::from(norm))
        .grid(32 * rows, 1, 1)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

pub(crate) fn router_on(x: &Array, weight: &Array, target: StreamOrDevice) -> Result<Array> {
    use std::sync::OnceLock;
    static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_router")
            .inputs(&["x", "weight"]).outputs(&["y"])
            .source(r#"
                const uint lane = thread_index_in_simdgroup;
                const uint expert = thread_position_in_grid.x / 32;
                float totals[M] = {};
                for (uint start = lane * 4; start < 2048; start += 128) {
                    const auto w = *reinterpret_cast<const device bfloat4*>(weight + expert * 2048 + start);
                    for (uint m = 0; m < M; ++m) {
                        const auto v = *reinterpret_cast<const device bfloat4*>(x + m * 2048 + start);
                        for (uint j = 0; j < 4; ++j) totals[m] += float(w[j]) * float(v[j]);
                    }
                }
                for (uint m = 0; m < M; ++m) {
                    for (ushort delta = 16; delta > 0; delta /= 2)
                        totals[m] += simd_shuffle_down(totals[m], delta);
                    if (lane == 0) y[m * 256 + expert] = bfloat(totals[m]);
                }
            "#).build()?;
        let _ = KERNEL.set(kernel);
    }
    let rows = x.shape().as_slice()[1];
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, weight])
        .output_shapes(&[mlx::Shape::from([1, rows, 256])])
        .output_dtypes(&[x.dtype()])
        .template_int("M", rows)
        .grid(32 * 256, 1, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

pub(super) fn prefill_mix_on(gates: &Array, norm: &Array, t: StreamOrDevice) -> Result<Array> {
    use std::sync::OnceLock;
    static SLOT: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_prefill_mix")
            .inputs(&["gates", "norm"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_prefill_mix.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let m = norm.shape().as_slice()[1];
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[gates, norm])
        .output_shapes(&[mlx::Shape::from([1, m, 2048])])
        .output_dtypes(&[norm.dtype()])
        .grid(512, m, 1)
        .threadgroup(256, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

pub(crate) struct SharedStage {
    activation: Array,
    probability: Array,
    down: [Array; 3],
    projections: [Array; 9],
    pub(crate) hyper: Option<[Array; 2]>,
}

pub(crate) fn shared_stage_on(
    x: &Array,
    gate: &crate::nn::Linear,
    up: &crate::nn::Linear,
    down: &crate::nn::Linear,
    route: &crate::nn::Linear,
    target: StreamOrDevice,
) -> Result<Option<SharedStage>> {
    use std::sync::OnceLock;
    let shape = x.shape();
    if x.dtype() != mlx::Dtype::Bfloat16
        || shape.as_slice().last() != Some(&2048)
        || !(1..=4).contains(&(x.size() / 2048))
    {
        return Ok(None);
    }
    let (Some(g), Some(u)) = (gate.quantized_parts(), up.quantized_parts()) else {
        return Ok(None);
    };
    let (Some(gb), Some(ub)) = (g.biases, u.biases) else {
        return Ok(None);
    };
    if [&g, &u].iter().any(|p| {
        p.bits != 8
            || p.group_size != 128
            || p.mode != crate::core::weights::QuantMode::Affine
            || p.bias.is_some()
            || p.weight.dtype() != mlx::Dtype::Uint32
            || p.weight.shape().as_slice() != [512, 512]
            || p.scales.shape().as_slice() != [512, 16]
            || p.scales.dtype() != mlx::Dtype::Bfloat16
    }) || [gb, ub]
        .iter()
        .any(|b| b.dtype() != mlx::Dtype::Bfloat16 || b.shape().as_slice() != [512, 16])
    {
        return Ok(None);
    }
    let (Some(down), Some(route)) = (down.quantized_parts(), route.quantized_parts()) else {
        return Ok(None);
    };
    let (Some(db), Some(rb)) = (down.biases, route.biases) else {
        return Ok(None);
    };
    for (p, b, n, k, g) in [(&down, db, 2048, 512, 128), (&route, rb, 1, 2048, 64)] {
        if p.bits != 8
            || p.group_size != g
            || p.bias.is_some()
            || p.mode != crate::core::weights::QuantMode::Affine
            || p.weight.dtype() != mlx::Dtype::Uint32
            || p.weight.shape().as_slice() != [n, k / 4]
            || p.scales.dtype() != mlx::Dtype::Bfloat16
            || p.scales.shape().as_slice() != [n, k / g]
            || b.dtype() != mlx::Dtype::Bfloat16
            || b.shape() != p.scales.shape()
        {
            return Ok(None);
        }
    }
    static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_shared_swiglu")
            .inputs(&[
                "x", "gw", "gs", "gb", "uw", "us", "ub", "rw", "rs", "rb", "silu",
            ])
            .outputs(&["y", "prob"])
            .source(include_str!("qwen4_m5_shared.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let mut dims = shape.as_slice().to_vec();
    *dims.last_mut().unwrap() = 512;
    let rows = i32::try_from(x.size() / 2048)?;
    let mut outputs = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            x,
            g.weight,
            g.scales,
            gb,
            u.weight,
            u.scales,
            ub,
            route.weight,
            route.scales,
            rb,
            &activation_table(ActivationTable::Bf16Silu, target)?,
        ])
        .output_shapes(&[mlx::Shape::from(dims.as_slice()), mlx::Shape::from([rows])])
        .output_dtypes(&[x.dtype(), x.dtype()])
        .template_int("M", rows)
        .grid(513 * 32, 1, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    let act = outputs.take_at(0)?;
    let prob = outputs.take_at(0)?;
    Ok(Some(SharedStage {
        activation: act,
        probability: prob,
        projections: [
            g.weight.clone(),
            g.scales.clone(),
            gb.clone(),
            u.weight.clone(),
            u.scales.clone(),
            ub.clone(),
            route.weight.clone(),
            route.scales.clone(),
            rb.clone(),
        ],
        hyper: None,
        down: [down.weight.clone(), down.scales.clone(), db.clone()],
    }))
}

pub(crate) fn shared_expert_on(
    x: &Array,
    routed: &Array,
    gate: &crate::nn::Linear,
    up: &crate::nn::Linear,
    down: &crate::nn::Linear,
    route: &crate::nn::Linear,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    use std::sync::OnceLock;
    let Some(stage) = shared_stage_on(x, gate, up, down, route, target)? else {
        return Ok(None);
    };
    if routed.dtype() != x.dtype() || routed.size() != x.size() {
        return Ok(None);
    }
    let shape = x.shape();
    let rows = i32::try_from(x.size() / 2048)?;
    let SharedStage {
        activation: act,
        probability: prob,
        down: [w, s, b],
        ..
    } = stage;
    static COMBINE: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if COMBINE.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_shared_down")
            .inputs(&["act", "prob", "w", "sc", "bias", "routed"])
            .outputs(&["out"])
            .source(include_str!("qwen4_m5_shared_down.metal"))
            .build()?;
        let _ = COMBINE.set(kernel);
    }
    let mut result = COMBINE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&act, &prob, &w, &s, &b, routed])
        .output_shapes(&[shape])
        .output_dtypes(&[x.dtype()])
        .template_int("M", rows)
        .grid(64 * 256, 1, 1)
        .threadgroup(64, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(result.take_at(0)?))
}

/// Reuse each packed weight across the verification positions, preserving
/// the lane assignment and accumulation order of a single-token affine QMV.
pub(crate) fn tiled_q8_on(
    x: &Array,
    p: &crate::nn::linear::QuantizedLinearParts<'_>,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    let shape = x.shape();
    let Some((&k, leading)) = shape.as_slice().split_last() else {
        return Ok(None);
    };
    let wshape = p.weight.shape();
    let &[n, packed] = wshape.as_slice() else {
        return Ok(None);
    };
    let m: i32 = leading.iter().product();
    let Some(b) = p.biases else { return Ok(None) };
    if !(2..=4).contains(&m)
        || !matches!((n, k), (12352, 2048) | (9856, 2048) | (2048, 4096))
        || p.bits != 8
        || p.group_size != 64
        || p.bias.is_some()
        || p.mode != crate::core::weights::QuantMode::Affine
        || packed != k / 4
        || x.dtype() != Dtype::Bfloat16
        || p.weight.dtype() != Dtype::Uint32
        || p.scales.dtype() != Dtype::Bfloat16
        || b.dtype() != Dtype::Bfloat16
        || p.scales.shape().as_slice() != [n, k / 64]
        || p.scales.shape() != b.shape()
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_tiled_q8")
            .inputs(&["x", "w", "scales", "biases"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_q8_tiles.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let mut dims = shape.as_slice().to_vec();
    *dims.last_mut().unwrap() = n;
    let (nr, sg) = if k == 2048 { (2, 4) } else { (4, 2) };
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, p.weight, p.scales, b])
        .output_shapes(&[Shape::from(dims.as_slice())])
        .output_dtypes(&[x.dtype()])
        .template_int("M", m)
        .template_int("N", n)
        .template_int("K", k)
        .template_int("NR", nr)
        .template_int("SG", sg)
        .grid(n * 32 / nr, 1, 1)
        .threadgroup(sg * 32, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

pub(crate) fn wide_qmv_on(
    x: &Array,
    p: &crate::nn::linear::QuantizedLinearParts<'_>,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    let shape = x.shape();
    let Some((&k, batch)) = shape.as_slice().split_last() else {
        return Ok(None);
    };
    let ws = p.weight.shape();
    let [n, packed] = *ws.as_slice() else {
        return Ok(None);
    };
    let Some(biases) = p.biases else {
        return Ok(None);
    };
    let rows: i32 = batch.iter().product();
    if !(2..=4).contains(&rows)
        || !matches!(p.bits, 6 | 8)
        || !matches!(p.group_size, 64 | 128)
        || k < 2048
        || k % 256 != 0
        || n < 2048
        || n % 8 != 0
        || packed * 32 != k * p.bits
        || x.dtype() != Dtype::Bfloat16
        || p.weight.dtype() != Dtype::Uint32
        || p.scales.dtype() != Dtype::Bfloat16
        || biases.dtype() != Dtype::Bfloat16
        || p.scales.shape().as_slice() != [n, k / p.group_size]
        || p.scales.shape() != biases.shape()
    {
        return Ok(None);
    }
    if KERNEL.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_wide_qmv")
            .inputs(&["x", "w", "sc", "bias"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_qmv.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let mut out = shape.as_slice().to_vec();
    *out.last_mut().unwrap() = n;
    let mut outputs = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, p.weight, p.scales, biases])
        .output_shapes(&[Shape::from(out.as_slice())])
        .output_dtypes(&[x.dtype()])
        .template_int("M", rows)
        .template_int("N", n)
        .template_int("K", k)
        .template_int("BITS", p.bits)
        .template_int("G", p.group_size)
        .grid(64 * (n / 8), 1, 1)
        .threadgroup(64, 1, 1)
        .stream(target)
        .dispatch()?;
    let y = outputs.take_at(0)?;
    Ok(Some(if let Some(bias) = p.bias {
        mlx::ops::binary::add_on(&y, bias, target)?
    } else {
        y
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_on(
    x: &Array,
    indices: &Array,
    first: [&Array; 3],
    second: [&Array; 3],
    down: [&Array; 3],
    scores: &Array,
    shared: Option<&SharedStage>,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    let shape = x.shape();
    let &[batch @ 1..=4, k @ 2048] = shape.as_slice() else {
        return Ok(None);
    };
    let shape = indices.shape();
    let &[rows, topk @ 8] = shape.as_slice() else {
        return Ok(None);
    };
    let n = 512;
    let [gw, gs, gb] = first;
    let [uw, us, ub] = second;
    let [dw, ds, db] = down;
    if dw.shape().as_slice() != [256, k, n / 8]
        || dw.dtype() != Dtype::Uint32
        || ds.shape().as_slice() != [256, k, n / 64]
        || ds.shape() != db.shape()
        || ds.dtype() != Dtype::Bfloat16
        || db.dtype() != Dtype::Bfloat16
        || scores.shape() != indices.shape()
        || scores.dtype() != Dtype::Bfloat16
    {
        return Ok(None);
    }
    if rows != batch
        || indices.dtype() != Dtype::Uint32
        || x.dtype() != Dtype::Bfloat16
        || [gw, uw]
            .iter()
            .any(|w| w.shape().as_slice() != [256, n, k / 8] || w.dtype() != Dtype::Uint32)
        || [gs, gb, us, ub]
            .iter()
            .any(|w| w.shape().as_slice() != [256, n, k / 64] || w.dtype() != Dtype::Bfloat16)
    {
        return Ok(None);
    }
    static JOINT_GATE: OnceLock<MetalKernel> = OnceLock::new();
    let combine = shared;
    let slot = if combine.is_some() {
        &JOINT_GATE
    } else {
        &KERNEL
    };
    let lut = activation_table(ActivationTable::Bf16Silu, target)?;
    let mut args = vec![x, indices, gw, gs, gb, uw, us, ub, &lut];
    let mut shapes = vec![Shape::from([batch, topk, 1, n])];
    let mut dtypes = vec![x.dtype()];
    let (nr, sg) = (4, 2);
    let routes = if let Some(shared) = combine {
        args.extend(shared.projections.iter());
        shapes.extend([Shape::from([batch, n]), Shape::from([batch])]);
        dtypes.extend([x.dtype(); 2]);
        8 + nr
    } else {
        8
    };
    if slot.get().is_none() {
        let mut names = vec!["x", "indices", "gw", "gs", "gb", "uw", "us", "ub", "silu"];
        let mut outs = vec!["activation"];
        let mut source = String::new();
        if combine.is_some() {
            names.extend([
                "sgw", "sgs", "sgb", "suw", "sus", "sub", "srw", "srs", "srb",
            ]);
            outs.extend(["shared_act", "shared_prob"]);
            source.push_str(include_str!("qwen4_m5_gateup_shared.metal"));
        }
        source.push_str(include_str!("qwen4_m5_experts.metal"));
        let name = if combine.is_some() {
            "ironmlx_qwen4_m5_joint_gate_up"
        } else {
            "ironmlx_qwen4_m5_expert_gate_up"
        };
        let kernel = MetalKernel::builder(name)
            .inputs(&names)
            .outputs(&outs)
            .source(source)
            .build()?;
        let _ = slot.set(kernel);
    }

    let mut outputs = slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&args)
        .output_shapes(&shapes)
        .output_dtypes(&dtypes)
        .template_int("N", n)
        .template_int("K", k)
        .template_int("TOPK", topk)
        .template_int("ROUTES", routes)
        .template_int("NR", nr)
        .template_int("SG", sg)
        .grid(32 * n / nr, batch * routes, 1)
        .threadgroup(sg * 32, 1, 1)
        .stream(target)
        .dispatch()?;
    let act = outputs.take_at(0)?;
    if let Some(shared) = shared {
        static SLOT: OnceLock<MetalKernel> = OnceLock::new();
        if SLOT.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_joint_expert_down")
                .inputs(&[
                    "act", "ids", "scores", "w", "s", "bias", "shared", "prob", "sw", "ss", "sb",
                    "residual", "gate",
                ])
                .outputs(&["y"])
                .source(include_str!("qwen4_m5_joint_down.metal"))
                .build()?;
            let _ = SLOT.set(kernel);
        }
        let [sw, ss, sb] = &shared.down;
        let (shared_act, shared_prob) = if combine.is_some() {
            (outputs.take_at(0)?, outputs.take_at(0)?)
        } else {
            (shared.activation.clone(), shared.probability.clone())
        };
        let hyper = shared.hyper.as_ref();
        let (residual, gate) = hyper.map(|[r, g]| (r, g)).unwrap_or((x, x));
        let streams = if hyper.is_some() { 4 } else { 1 };
        let mut out = SLOT
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                &act,
                indices,
                scores,
                dw,
                ds,
                db,
                &shared_act,
                &shared_prob,
                sw,
                ss,
                sb,
                residual,
                gate,
            ])
            .output_shapes(&[Shape::from([batch, streams * k])])
            .output_dtypes(&[x.dtype()])
            .template_int("STREAMS", streams)
            .grid(256 * (k / 4), batch, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok(Some(out.take_at(0)?));
    }
    static DOWN: OnceLock<MetalKernel> = OnceLock::new();
    if DOWN.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_routed_down")
            .inputs(&["act", "ids", "scores", "w", "s", "bias"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_expert_down.metal"))
            .build()?;
        let _ = DOWN.set(kernel);
    }
    let mut output = DOWN
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&act, indices, scores, dw, ds, db])
        .output_shapes(&[Shape::from([batch, k])])
        .output_dtypes(&[x.dtype()])
        .grid(256 * (k / 4), batch, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(output.take_at(0)?))
}

/// A resident linear-attention decoder block has no host dependencies once
/// its recurrent and convolution states are inputs. Trace the entire residual
/// branch so MLX can fuse the two hyper-connection boundaries.
pub(super) struct LinearBlock(CompiledFn);

impl LinearBlock {
    pub(super) fn new(
        attn: &super::hyper::HyperConnection,
        delta: &Delta,
        mlp: &super::hyper::HyperConnection,
        experts: &Experts,
    ) -> Result<Self> {
        let DeltaWeights::M5(delta) = &delta.weights else {
            bail!("expected Qwen4 M5 GDN")
        };
        let delta = Arc::clone(&delta.weights);
        let experts = Arc::clone(&experts.0.weights);
        let attn = attn
            .compiled_weights()
            .context("missing M5 attention mixer")?;
        let mlp = mlp.compiled_weights().context("missing M5 expert mixer")?;
        let graph = compile(
            move |inputs| {
                let execute = || -> Result<Vec<Array>> {
                    let target = StreamOrDevice::Default;
                    let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
                    let _linear = crate::nn::position_stable_linear::scope();
                    let _experts = moe_fast_path::scope();
                    let branch = attn
                        .lock()
                        .map_err(|_| anyhow::anyhow!("attention mixer poisoned"))?
                        .branch_on(inputs[0], target)?;
                    let mut states = Delta::trace(
                        &*delta.lock().map_err(|_| anyhow::anyhow!("GDN poisoned"))?,
                        &[&branch.input, inputs[1], inputs[2]],
                    )?;
                    let branch = mlp
                        .lock()
                        .map_err(|_| anyhow::anyhow!("expert mixer poisoned"))?
                        .after_branch_on(&branch, &states[0], target)?;
                    states[0] = experts
                        .lock()
                        .map_err(|_| anyhow::anyhow!("experts poisoned"))?
                        .forward_qwen4_branch_on(&branch, target, 0)?;
                    Ok(states)
                };
                execute().map_err(|e| mlx::Error::Mlx(e.to_string()))
            },
            ShapeMode::Fixed,
        )?;
        Ok(Self(graph))
    }

    pub(super) fn forward(
        &self,
        input: &Array,
        cache: &mut GatedDeltaCache,
        mut capture: Option<&mut Vec<super::text_model::LayerSnapshot>>,
    ) -> Result<Array> {
        let count = input.shape().as_slice()[1] as usize;
        let outputs =
            self.0
                .invoke_metal_block(&[input, cache.conv_state(), cache.recurrent_state()])?;
        anyhow::ensure!(
            outputs.len() == count * 2 + 1,
            "invalid Qwen4 linear block graph outputs"
        );
        let mut outputs = outputs.into_iter();
        let y = outputs.next().unwrap();
        for _ in 0..count {
            cache.advance(&[1])?;
            cache.update_conv(outputs.next().unwrap());
            cache.update_recurrent(outputs.next().unwrap());
            if let Some(states) = &mut capture {
                states.push(super::text_model::LayerSnapshot::Linear(
                    cache.snapshot(),
                    None,
                ));
            }
        }
        Ok(y)
    }
}

/// One decode token from each of 2 to 4 requests through a linear-attention
/// layer. The mixers and experts take the rows as one position-stable width
/// and the GDN takes them as a batch, each row on its own state, so every
/// row's arithmetic is that of [`LinearBlock`] on its own token.
pub(super) struct BatchLinearBlock {
    /// Indexed by row count minus two.
    graphs: Vec<CompiledFn>,
}

impl BatchLinearBlock {
    pub(super) const MAX_ROWS: usize = 4;

    pub(super) fn new(
        attn: &super::hyper::HyperConnection,
        delta: &Delta,
        mlp: &super::hyper::HyperConnection,
        experts: &Experts,
    ) -> Result<Self> {
        let DeltaWeights::M5(delta) = &delta.weights else {
            bail!("expected Qwen4 M5 GDN")
        };
        let attn = attn
            .compiled_weights()
            .context("missing M5 attention mixer")?;
        let mlp = mlp.compiled_weights().context("missing M5 expert mixer")?;
        let mut graphs = Vec::new();
        for rows in 2..=Self::MAX_ROWS {
            let (delta, experts, attn, mlp) = (
                Arc::clone(&delta.weights),
                Arc::clone(&experts.0.weights),
                Arc::clone(&attn),
                Arc::clone(&mlp),
            );
            graphs.push(compile(
                move |inputs| {
                    let execute = || -> Result<Vec<Array>> {
                        let target = StreamOrDevice::Default;
                        let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
                        let _linear = crate::nn::position_stable_linear::scope();
                        let _experts = moe_fast_path::scope();
                        let branch = attn
                            .lock()
                            .map_err(|_| anyhow::anyhow!("attention mixer poisoned"))?
                            .branch_on(inputs[0], target)?;
                        let (n, width) = (rows as i32, branch.input.shape().as_slice()[2]);
                        let stack = |offset: usize| {
                            mlx::ops::shape::concatenate_on(
                                &(0..rows)
                                    .map(|r| inputs[offset + 2 * r])
                                    .collect::<Vec<_>>(),
                                0,
                                target,
                            )
                        };
                        let [y, conv, recurrent] = Delta::trace_rows(
                            &*delta.lock().map_err(|_| anyhow::anyhow!("GDN poisoned"))?,
                            &branch.input.reshape_on([n, 1, width], target)?,
                            &stack(1)?,
                            &stack(2)?,
                        )?;
                        let y = y.reshape_on([1, n, y.shape().as_slice()[2]], target)?;
                        let split = |a: &Array| -> Result<Vec<Array>> {
                            let dims = a.shape().as_slice().to_vec();
                            (0..n)
                                .map(|r| {
                                    let (mut lo, mut hi) = (vec![0; dims.len()], dims.clone());
                                    (lo[0], hi[0]) = (r, r + 1);
                                    Ok(a.slice(&lo[..], &hi[..])?)
                                })
                                .collect()
                        };
                        let states: Vec<Array> = split(&conv)?
                            .into_iter()
                            .zip(split(&recurrent)?)
                            .flat_map(|(c, s)| [c, s])
                            .collect();
                        let branch = mlp
                            .lock()
                            .map_err(|_| anyhow::anyhow!("expert mixer poisoned"))?
                            .after_branch_on(&branch, &y, target)?;
                        let y = experts
                            .lock()
                            .map_err(|_| anyhow::anyhow!("experts poisoned"))?
                            .forward_qwen4_branch_on(&branch, target, 0)?;
                        Ok(std::iter::once(y).chain(states).collect())
                    };
                    execute().map_err(|e| mlx::Error::Mlx(e.to_string()))
                },
                ShapeMode::Fixed,
            )?);
        }
        Ok(Self { graphs })
    }

    /// `input` holds one token per row, `[1, rows, hc * hidden]`; each cache
    /// advances by that row's token.
    pub(super) fn forward(
        &self,
        input: &Array,
        caches: &mut [&mut GatedDeltaCache],
    ) -> Result<Array> {
        let rows = caches.len();
        anyhow::ensure!(
            (2..=Self::MAX_ROWS).contains(&rows) && input.shape().as_slice()[1] == rows as i32,
            "invalid Qwen4 batched linear block rows"
        );
        let mut inputs = vec![input];
        for cache in caches.iter() {
            inputs.extend([cache.conv_state(), cache.recurrent_state()]);
        }
        let outputs = self.graphs[rows - 2].invoke_metal_block(&inputs)?;
        anyhow::ensure!(
            outputs.len() == rows * 2 + 1,
            "invalid Qwen4 batched linear block outputs"
        );
        let mut outputs = outputs.into_iter();
        let y = outputs.next().unwrap();
        for cache in caches.iter_mut() {
            cache.advance(&[1])?;
            cache.update_conv(outputs.next().unwrap());
            cache.update_recurrent(outputs.next().unwrap());
        }
        Ok(y)
    }
}

/// A verification window of `SEQ` tokens from each of `ROWS` requests
/// through a linear-attention layer, at most four positions in all. The
/// mixers and experts take every position as one position-stable width, as
/// [`LinearBlock`] does for one request's window; each request's GDN runs
/// [`Delta::trace`] on its own tokens and state. Every position's arithmetic
/// is therefore that of the single-request window, which is that of decode.
pub(super) struct WindowRowsLinearBlock {
    graph: CompiledFn,
    rows: usize,
    seq: usize,
}

impl WindowRowsLinearBlock {
    pub(super) fn new(
        attn: &super::hyper::HyperConnection,
        delta: &Delta,
        mlp: &super::hyper::HyperConnection,
        experts: &Experts,
        rows: usize,
        seq: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            rows >= 2 && seq >= 2 && rows * seq <= 4,
            "invalid Qwen4 verify window rows"
        );
        let DeltaWeights::M5(delta) = &delta.weights else {
            bail!("expected Qwen4 M5 GDN")
        };
        let delta = Arc::clone(&delta.weights);
        let experts = Arc::clone(&experts.0.weights);
        let attn = attn
            .compiled_weights()
            .context("missing M5 attention mixer")?;
        let mlp = mlp.compiled_weights().context("missing M5 expert mixer")?;
        let graph = compile(
            move |inputs| {
                let execute = || -> Result<Vec<Array>> {
                    let target = StreamOrDevice::Default;
                    let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
                    let _linear = crate::nn::position_stable_linear::scope();
                    let _experts = moe_fast_path::scope();
                    let branch = attn
                        .lock()
                        .map_err(|_| anyhow::anyhow!("attention mixer poisoned"))?
                        .branch_on(inputs[0], target)?;
                    let width = branch.input.shape().as_slice()[2];
                    let gdn = delta.lock().map_err(|_| anyhow::anyhow!("GDN poisoned"))?;
                    let mut ys = Vec::with_capacity(rows);
                    let mut states = Vec::with_capacity(rows * seq * 2);
                    for r in 0..rows {
                        let (lo, hi) = ((r * seq) as i32, ((r + 1) * seq) as i32);
                        let x = branch.input.slice(&[0, lo, 0][..], &[1, hi, width][..])?;
                        let mut out =
                            Delta::trace(&gdn, &[&x, inputs[1 + 2 * r], inputs[2 + 2 * r]])?
                                .into_iter();
                        ys.push(out.next().context("missing GDN output")?);
                        states.extend(out);
                    }
                    drop(gdn);
                    let y =
                        mlx::ops::shape::concatenate_on(&ys.iter().collect::<Vec<_>>(), 1, target)?;
                    let branch = mlp
                        .lock()
                        .map_err(|_| anyhow::anyhow!("expert mixer poisoned"))?
                        .after_branch_on(&branch, &y, target)?;
                    let y = experts
                        .lock()
                        .map_err(|_| anyhow::anyhow!("experts poisoned"))?
                        .forward_qwen4_branch_on(&branch, target, 0)?;
                    Ok(std::iter::once(y).chain(states).collect())
                };
                execute().map_err(|e| mlx::Error::Mlx(e.to_string()))
            },
            ShapeMode::Fixed,
        )?;
        Ok(Self { graph, rows, seq })
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.rows, self.seq)
    }

    /// `input` holds each request's window in turn, `[1, rows * seq, hc *
    /// hidden]`. Each cache advances by its window and records one prefix
    /// snapshot per token in `captures[row]`.
    pub(super) fn forward(
        &self,
        input: &Array,
        caches: &mut [&mut GatedDeltaCache],
        captures: &mut [Vec<super::text_model::LayerSnapshot>],
    ) -> Result<Array> {
        let (rows, seq) = (self.rows, self.seq);
        anyhow::ensure!(
            caches.len() == rows
                && captures.len() == rows
                && input.shape().as_slice()[1] == (rows * seq) as i32,
            "invalid Qwen4 verify window rows"
        );
        let mut inputs = vec![input];
        for cache in caches.iter() {
            inputs.extend([cache.conv_state(), cache.recurrent_state()]);
        }
        let outputs = self.graph.invoke_metal_block(&inputs)?;
        anyhow::ensure!(
            outputs.len() == 1 + rows * seq * 2,
            "invalid Qwen4 verify window outputs"
        );
        let mut outputs = outputs.into_iter();
        let y = outputs.next().unwrap();
        for (cache, capture) in caches.iter_mut().zip(captures.iter_mut()) {
            for _ in 0..seq {
                cache.advance(&[1])?;
                cache.update_conv(outputs.next().unwrap());
                cache.update_recurrent(outputs.next().unwrap());
                capture.push(super::text_model::LayerSnapshot::Linear(
                    cache.snapshot(),
                    None,
                ));
            }
        }
        Ok(y)
    }
}

/// Parallelize the long hidden dimension of HC's skinny projection, then
/// combine lane partials in the single-token order.
pub(super) fn hc_projection_on(
    x: &Array,
    combined: &crate::nn::Linear,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let p = combined
        .quantized_parts()
        .context("expected quantized HC weights")?;
    let biases = p.biases.context("expected affine HC biases")?;
    anyhow::ensure!(x.dtype() == Dtype::Bfloat16, "expected BF16 HC activation");
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_hc_down")
            .inputs(&["x", "w", "sc", "bias"])
            .outputs(&["activated", "injection"])
            .source(include_str!("qwen4_m5_hc.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let (nr, sg) = if seq == 3 { (2, 16) } else { (1, 4) };
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, p.weight, p.scales, biases])
        .output_shapes(&[Shape::from([1, seq, 256]), Shape::from([1, seq, 4])])
        .output_dtypes(&[x.dtype(), x.dtype()])
        .template_int("M", seq)
        .template_int("NR", nr)
        .template_int("SG", sg)
        .template_int("K", 8192)
        .template_int("G", 64)
        .template_int("N", i32::try_from(combined.out_features())?)
        .grid(i32::try_from(combined.out_features())? / nr * 32 * sg, 1, 1)
        .threadgroup(32 * sg, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// All gate inputs are BF16, including the GDN gate whose sigmoid is FP32.
/// Evaluate both checkpoint operations once on the same MLX device.
pub(super) fn sigmoid_table(float_output: bool, t: StreamOrDevice) -> Result<Array> {
    activation_table(
        if float_output {
            ActivationTable::F32Sigmoid
        } else {
            ActivationTable::Bf16Sigmoid
        },
        t,
    )
}
use super::math::activation_table;

pub(super) fn hc_mix_on(
    x: &Array,
    up: &crate::nn::Linear,
    normed: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let p = up
        .quantized_parts()
        .context("expected quantized HC up weights")?;
    let biases = p.biases.context("expected affine HC up biases")?;
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_hc_mix")
            .inputs(&["x", "w", "sc", "bias", "norm", "sig"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_hc_mix.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            x,
            p.weight,
            p.scales,
            biases,
            normed,
            &sigmoid_table(false, target)?,
        ])
        .output_shapes(&[Shape::from([1, seq, 2048])])
        .output_dtypes(&[x.dtype()])
        .template_int("M", seq)
        .template_int("SG", 4)
        .template_int("NR", 4)
        .grid(2048 * 32 / 4, 1, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

pub(crate) fn gdn_prep_on(
    proj: &Array,
    state: &Array,
    weight: &Array,
    a_log: &Array,
    dt_bias: &Array,
    target: StreamOrDevice,
) -> Result<Option<crate::nn::gdn_prep::Prepared>> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    let shape = proj.shape();
    // Up to four positions of one request, or one position of up to four.
    let (batch, seq) = match *shape.as_slice() {
        [1, seq @ 1..=4, 12352] => (1, seq),
        [batch @ 2..=4, 1, 12352] => (batch, 1),
        _ => return Ok(None),
    };
    if [proj, state, weight, a_log, dt_bias]
        .iter()
        .any(|p| p.dtype() != Dtype::Bfloat16)
        || state.shape().as_slice() != [batch, 3, 8192]
        || weight.shape().as_slice() != [8192, 4, 1]
        || a_log.size() != 32
        || dt_bias.size() != 32
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_gdn_prep")
            .inputs(&["proj", "state", "w", "a_log", "dt_bias", "silu"])
            .outputs(&["conv_input", "q", "k", "v", "g", "beta"])
            .header(crate::nn::gdn_prep::HEADER)
            .source(include_str!("qwen4_m5_gdn.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            proj,
            state,
            weight,
            a_log,
            dt_bias,
            &activation_table(ActivationTable::Bf16Silu, target)?,
        ])
        .output_shapes(&[
            Shape::from([batch, 3 + seq, 8192]),
            Shape::from([batch, seq, 16, 128]),
            Shape::from([batch, seq, 16, 128]),
            Shape::from([batch, seq, 32, 128]),
            Shape::from([batch, seq, 32]),
            Shape::from([batch, seq, 32]),
        ])
        .output_dtypes(&[
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Bfloat16,
        ])
        .template_int("C", 8192)
        .template_int("NP", 12352)
        .template_int("KS", 4)
        .template_int("HK", 16)
        .template_int("HV", 32)
        .template_int("B_OFF", 12288)
        .template_int("A_OFF", 12320)
        .template_int("S", seq)
        .template_int("HEADS", 2)
        .grid(64, 32, batch)
        .threadgroup(64, 1, 1)
        .stream(target)
        .dispatch()?;
    let conv_input = out.take_at(0)?;
    Ok(Some(crate::nn::gdn_prep::Prepared {
        conv_input,
        q: out.take_at(0)?,
        k: out.take_at(0)?,
        v: out.take_at(0)?,
        g: out.take_at(0)?,
        beta: out.take_at(0)?,
    }))
}

/// [`gdn_prep_on`] for a prefill chunk of one request: the same arithmetic
/// from the separate projections, with only the convolution state's tail
/// (`[1, 3, 8192]`) in `conv_input`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_prefill_prep_on(
    qkv: &Array,
    a: &Array,
    b: &Array,
    state: &Array,
    weight: &Array,
    a_log: &Array,
    dt_bias: &Array,
    target: StreamOrDevice,
) -> Result<Option<crate::nn::gdn_prep::Prepared>> {
    use mlx::{Dtype, MetalKernel, Shape};
    use std::sync::OnceLock;
    const ROWS: i32 = 32;
    let seq = match *qkv.shape().as_slice() {
        [1, seq, 8192] if seq >= 3 => seq,
        _ => return Ok(None),
    };
    if [qkv, a, b, state, weight, a_log, dt_bias]
        .iter()
        .any(|p| p.dtype() != Dtype::Bfloat16)
        || a.shape().as_slice() != [1, seq, 32]
        || b.shape().as_slice() != [1, seq, 32]
        || state.shape().as_slice() != [1, 3, 8192]
        || weight.shape().as_slice() != [8192, 4, 1]
        || a_log.size() != 32
        || dt_bias.size() != 32
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_gdn_prefill_prep")
            .inputs(&["qkv", "a", "b", "state", "w", "a_log", "dt_bias", "silu"])
            .outputs(&["tail", "q", "k", "v", "g", "beta"])
            .header(crate::nn::gdn_prep::HEADER)
            .source(include_str!("qwen4_m5_gdn_prefill.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            qkv,
            a,
            b,
            state,
            weight,
            a_log,
            dt_bias,
            &activation_table(ActivationTable::Bf16Silu, target)?,
        ])
        .output_shapes(&[
            Shape::from([1, 3, 8192]),
            Shape::from([1, seq, 16, 128]),
            Shape::from([1, seq, 16, 128]),
            Shape::from([1, seq, 32, 128]),
            Shape::from([1, seq, 32]),
            Shape::from([1, seq, 32]),
        ])
        .output_dtypes(&[
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Bfloat16,
        ])
        .template_int("RB", ROWS)
        .grid(32 * 64, (seq + ROWS - 1) / ROWS, 1)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(crate::nn::gdn_prep::Prepared {
        conv_input: out.take_at(0)?,
        q: out.take_at(0)?,
        k: out.take_at(0)?,
        v: out.take_at(0)?,
        g: out.take_at(0)?,
        beta: out.take_at(0)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::Dtype;

    fn chunk_noise(shape: &[i32], seed: u64, scale: f32) -> Result<Array> {
        use crate::models::flash_core::math as fm;
        let t = StreamOrDevice::Default;
        let a = mlx::random::normal()
            .shape(shape)
            .key(&mlx::random::key(seed)?)
            .sample()?;
        Ok(
            mlx::ops::binary::multiply_on(&a, &fm::scalar(scale, &a, t)?, t)?
                .astype(Dtype::Bfloat16)?,
        )
    }

    fn differing(a: &Array, b: &Array) -> Result<usize> {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.dtype(), b.dtype());
        let x = a.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
        let y = b.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
        Ok(x.iter()
            .zip(&y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn gdn_chunk_preparation_matches_the_op_chain() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        use crate::models::flash_core::math as fm;
        let t = StreamOrDevice::Default;
        let weight = chunk_noise(&[8192, 4, 1], 1, 0.5)?;
        let conv = crate::nn::Conv1d::new(
            weight.clone(),
            None,
            crate::nn::Conv1dConfig {
                in_channels: 8192,
                out_channels: 8192,
                kernel_size: 4,
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: 8192,
            },
        );
        let a_log = chunk_noise(&[32], 2, 1.0)?;
        let dt_bias = chunk_noise(&[32], 3, 1.0)?;
        let qk = fm::DeltaQk::new(128, Dtype::Bfloat16)?;
        // Whole 32-row blocks, a ragged last block, and fewer rows than a block.
        for (seq, seed) in [(2048, 10), (37, 20), (5, 30), (3, 40)] {
            let qkv = chunk_noise(&[1, seq, 8192], seed, 2.0)?;
            let a = chunk_noise(&[1, seq, 32], seed + 1, 8.0)?;
            let b = chunk_noise(&[1, seq, 32], seed + 2, 3.0)?;
            let state = chunk_noise(&[1, 3, 8192], seed + 3, 2.0)?;
            let conv_input = mlx::ops::shape::concatenate_on(&[&state, &qkv], 1, t)?;
            let conv_out = conv.forward_on(&conv_input, t)?;
            let conv_out = &conv_out * &conv_out.sigmoid()?;
            let parts = mlx::ops::shape::split_at_on(&conv_out, &[2048, 4096], -1, t)?;
            let (q, k) = fm::normalize_delta_qk_on(
                &parts[0].reshape_on((1, seq, 16, 128), t)?,
                &parts[1].reshape_on((1, seq, 16, 128), t)?,
                &qk,
                t,
            )?;
            let v = parts[2].reshape_on((1, seq, 32, 128), t)?;
            let x_sp = &a + &dt_bias;
            let twenty: Array = (&[20.0_f32][..], ()).try_into()?;
            let sp = x_sp
                .greater(&twenty)?
                .where_(&x_sp, &a.zeros_like()?.logaddexp(&x_sp)?)?;
            let rate = mlx::ops::binary::negative(
                &mlx::ops::cast::astype(&a_log, Dtype::Float32)?.exp()?,
            )?;
            let g = (&rate * &sp).exp()?;
            let beta = b.sigmoid_on(t)?;
            let tail: Vec<u32> = (seq as u32..seq as u32 + 3).collect();
            let tail: Array = (&tail[..], &[3][..]).try_into()?;
            let tail = mlx::ops::indexing::take_on(&conv_input, &tail, 1, t)?;
            let p = gdn_prefill_prep_on(&qkv, &a, &b, &state, &weight, &a_log, &dt_bias, t)?
                .expect("supported shapes");
            for (name, chain, kernel) in [
                ("conv tail", &tail, &p.conv_input),
                ("q", &q, &p.q),
                ("k", &k, &p.k),
                ("v", &v, &p.v),
                ("g", &g, &p.g),
                ("beta", &beta, &p.beta),
            ] {
                assert_eq!(differing(chain, kernel)?, 0, "{name}, {seq} rows");
            }
        }
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn hc_chunk_mix_matches_the_op_chain() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        use crate::models::flash_core::math as fm;
        let t = StreamOrDevice::Default;
        for (seq, seed) in [(5, 10), (37, 20), (2048, 30)] {
            let gates = chunk_noise(&[1, seq, 8192], seed, 3.0)?;
            let normed = chunk_noise(&[1, seq, 8192], seed + 1, 2.0)?;
            let chain = fm::hc_mix_on(&gates, &normed, 4, 2048, t)?;
            let kernel = prefill_mix_on(&gates, &normed, t)?;
            assert_eq!(differing(&chain, &kernel)?, 0, "{seq} rows");
        }
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn hc_chunk_injection_matches_the_dequantized_projection() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let codes: Vec<u8> = (0..4 * 8192)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect();
        let words: Vec<u32> = codes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let packed = Array::try_from((words.as_slice(), [4, 2048]))?;
        let scales = chunk_noise(&[4, 128], 4, 2e-5)?;
        let biases = chunk_noise(&[4, 128], 5, 2e-3)?;
        let sc = scales
            .astype(Dtype::Float32)?
            .reshape([-1])?
            .to_vec::<f32>()?;
        let bi = biases
            .astype(Dtype::Float32)?
            .reshape([-1])?
            .to_vec::<f32>()?;
        for (seq, seed) in [(5_usize, 10), (37, 20), (300, 30)] {
            let x = chunk_noise(&[1, seq as i32, 8192], seed, 2.0)?;
            let y = prefill_injection_arrays_on(&x, &packed, &scales, &biases, t)?;
            assert_eq!(y.shape().as_slice(), [1, seq as i32, 4]);
            let got = y.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
            let x = x.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
            for token in 0..seq {
                for row in 0..4 {
                    let mut total = 0f64;
                    for k in 0..8192 {
                        let group = row * 128 + k / 64;
                        let weight = f64::from(sc[group]) * f64::from(codes[row * 8192 + k])
                            + f64::from(bi[group]);
                        total += weight * f64::from(x[token * 8192 + k]);
                    }
                    let want = 2.0 / (1.0 + (-0.25 * total).exp());
                    let have = f64::from(got[token * 4 + row]);
                    assert!(
                        (want - have).abs() < 0.03,
                        "token {token} row {row}: {have} against {want}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_head_sum_matches_mlx_ops_bitwise() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let target = StreamOrDevice::Default;
        // 37 x 1003 scores leave a partial last group of four.
        let products = mlx::random::normal()
            .shape(&[1, 4, 37, 1003])
            .key(&mlx::random::key(5)?)
            .sample()?;
        let expected = &products
            .maximum_on(&Array::try_from((&[0f32][..], ()))?, target)?
            .sum_on(1, false, target)?
            / &Array::try_from((&[128f32.sqrt()][..], ()))?;
        let actual = super::super::index_scores::reduce_heads(&products, 128, target)?.unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let bits = |a: &Array| -> Result<Vec<u32>> {
            Ok(a.reshape([-1])?
                .to_vec::<f32>()?
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(bits(&actual)?, bits(&expected)?);
        Ok(())
    }

    #[test]
    fn select_pages_keeps_tied_boundary_and_masks_future_pages() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        for (offset, seq) in [
            (2043, 9),
            (30720, 3),
            (32759, 9),
            (48_000, 9),
            (65_000, 9),
            (131_000, 70),
            (1_048_000, 5),
        ] {
            let blocks = (offset + seq) / 4;
            let vals = (0..seq * blocks)
                .map(|i| ((i * 13) % 53) as f32)
                .collect::<Vec<_>>();
            let scores = Array::try_from((vals.as_slice(), [1, seq, blocks]))?;
            let selected = select_blocks_on(&scores, offset, seq, 4, 512, StreamOrDevice::Default)?
                .0
                .reshape([-1])?
                .to_vec::<i32>()?;
            for pos in 0..seq {
                // Past the radix limit, partitioned selection returns the
                // same pages unordered; prefill rows keep logical order.
                let mut row = selected[pos as usize * 512..(pos + 1) as usize * 512].to_vec();
                if seq > 4 {
                    assert!(row.is_sorted(), "offset {offset} row {pos} order");
                }
                row.sort_unstable();
                let end = (offset + pos + 1) / 4;
                let mut pages = (0..end).collect::<Vec<_>>();
                pages.sort_by_key(|p| (vals[(pos * blocks + *p) as usize] as i32, *p));
                let mut expected = vec![-1; (512 - end).max(0) as usize];
                expected.extend_from_slice(&pages[pages.len().saturating_sub(512)..]);
                expected.sort_unstable();
                assert_eq!(row, expected, "offset {offset} row {pos}");
            }
        }
        Ok(())
    }

    #[test]
    fn ordinary_selection_at_64k_returns_pages_for_separate_packing() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let blocks = 16_384;
        let scores = mlx::ops::constructors::arange(0., f64::from(blocks), 1., Dtype::Float32)?
            .reshape([1, 1, blocks])?;
        let (pages, bitmap) =
            select_blocks_on(&scores, 65_535, 1, 4, 512, StreamOrDevice::Default)?;
        assert!(bitmap.is_none());
        let mut actual = pages.reshape([-1])?.to_vec::<i32>()?;
        actual.sort_unstable();
        assert_eq!(actual, (blocks - 512..blocks).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn rotary_matches_reference_on_strided_three_axis_positions() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let profile = Qwen4M5Profile {
            enabled: true,
            mtp_tables: true,
            status: Qwen4M5Status::Enabled,
        };
        let rope =
            crate::nn::Mrope::new_reference_power(256, 10_000_000., 0.25, &[11, 11, 10], true)
                .context("reference rope setup")?;
        for length in [1, 3, 512] {
            let ids = (0..3 * (length + 1))
                .map(|i| 30_717_i32 + 4 * i)
                .collect::<Vec<_>>();
            let positions = Array::try_from((ids.as_slice(), [3, 1, length + 1]))?.slice_on(
                [0, 0, 1],
                [3, 1, length + 1],
                (),
            )?;
            let (expected_cos, expected_sin) = rope
                .cos_sin(&positions)
                .with_context(|| format!("reference angles {length}"))?;
            let (cos, sin) = profile
                .cos_sin_on(&rope, &positions, StreamOrDevice::default())
                .with_context(|| format!("joint angles {length}"))?;
            for (a, b) in [(cos, expected_cos), (sin, expected_sin)] {
                let mismatches = a
                    .not_equal(&b)?
                    .astype(Dtype::Int32)?
                    .reshape([-1])?
                    .to_vec::<i32>()
                    .context("rotary comparison")?
                    .into_iter()
                    .sum::<i32>();
                assert_eq!(mismatches, 0, "rotary differences for length {length}");
            }
        }
        Ok(())
    }
}

pub(super) fn prefill_injection_on(
    x: &Array,
    inject: &crate::nn::Linear,
    target: StreamOrDevice,
) -> Result<Array> {
    let p = inject
        .quantized_parts()
        .context("expected quantized HC injection")?;
    let bias = p.biases.context("expected affine HC injection")?;
    prefill_injection_arrays_on(x, p.weight, p.scales, bias, target)
}

fn prefill_injection_arrays_on(
    x: &Array,
    weight: &Array,
    scales: &Array,
    bias: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_inject")
            .inputs(&["x", "w", "sc", "bias"])
            .outputs(&["y"])
            .source(include_str!("qwen4_m5_prefill_inject.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, weight, scales, bias])
        .output_shapes(&[Shape::from([1, seq, 4])])
        .output_dtypes(&[x.dtype()])
        .grid(32, seq, 1)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}
