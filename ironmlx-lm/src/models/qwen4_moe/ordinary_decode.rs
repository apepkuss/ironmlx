//! Fixed-shape single-token recurrence using the ordinary MLX operators.
use super::{hyper::HyperWeights, qwen4_m5::Delta};
use crate::{models::qwen3_5_moe::SparseMoeBlock, nn::GatedDeltaNet};
use anyhow::{anyhow, Result};
use mlx::{
    compile::{compile, CompiledFn, ShapeMode},
    Array, StreamOrDevice,
};
use std::sync::{Arc, Mutex};

pub(super) fn compile_layer(
    attn: Arc<Mutex<HyperWeights>>,
    gdn: Arc<Mutex<GatedDeltaNet>>,
    mlp: Arc<Mutex<HyperWeights>>,
    experts: Arc<Mutex<SparseMoeBlock>>,
    layer: i32,
) -> Result<CompiledFn> {
    Ok(compile(
        move |inputs| {
            let run = || -> Result<Vec<Array>> {
                let t = StreamOrDevice::Default;
                let _router = crate::nn::moe_fast_path::scope();
                let a = attn
                    .lock()
                    .map_err(|_| anyhow!("attention mixer poisoned"))?
                    .branch_on(inputs[0], t)?;
                let weights = gdn.lock().map_err(|_| anyhow!("GDN poisoned"))?;
                let mut outputs =
                    match weights.qwen4_single_token(&a.input, inputs[1], inputs[2], t)? {
                        Some(outputs) => outputs,
                        None => Delta::trace(&weights, &[&a.input, inputs[1], inputs[2]])?,
                    };
                let b = mlp
                    .lock()
                    .map_err(|_| anyhow!("MLP mixer poisoned"))?
                    .after_branch_on(&a, &outputs[0], t)?;
                outputs[0] = experts
                    .lock()
                    .map_err(|_| anyhow!("experts poisoned"))?
                    .forward_qwen4_token(&b, t, layer)?;
                Ok(outputs)
            };
            run().map_err(|e| mlx::Error::Mlx(e.to_string()))
        },
        ShapeMode::Fixed,
    )?)
}

pub(super) struct SparseBlock {
    pub before_attention: CompiledFn,
    pub after_attention: CompiledFn,
}

pub(super) fn compile_sparse(
    attn: Arc<Mutex<HyperWeights>>,
    mlp: Arc<Mutex<HyperWeights>>,
    experts: Arc<Mutex<SparseMoeBlock>>,
    layer: i32,
) -> Result<SparseBlock> {
    let before_attention = compile(
        move |inputs| {
            let run = || -> Result<Vec<Array>> {
                let a = attn
                    .lock()
                    .map_err(|_| anyhow!("attention mixer poisoned"))?
                    .branch_on(inputs[0], StreamOrDevice::Default)?;
                Ok(vec![a.input, a.injection])
            };
            run().map_err(|e| mlx::Error::Mlx(e.to_string()))
        },
        ShapeMode::Fixed,
    )?;
    let after_attention = compile_post(mlp, experts, layer)?;
    Ok(SparseBlock {
        before_attention,
        after_attention,
    })
}

fn compile_post(
    mlp: Arc<Mutex<HyperWeights>>,
    experts: Arc<Mutex<SparseMoeBlock>>,
    layer: i32,
) -> Result<CompiledFn> {
    Ok(compile(
        move |inputs| {
            let run = || -> Result<Vec<Array>> {
                let _router = crate::nn::moe_fast_path::scope();
                let t = StreamOrDevice::Default;
                let h = super::math::hc_inject_on(inputs[0], inputs[2], inputs[1], t)?;
                let b = mlp
                    .lock()
                    .map_err(|_| anyhow!("MLP mixer poisoned"))?
                    .branch_on(&h, t)?;
                let output = experts
                    .lock()
                    .map_err(|_| anyhow!("experts poisoned"))?
                    .forward_qwen4_token(&b, t, layer)?;
                Ok(vec![output])
            };
            run().map_err(|e| mlx::Error::Mlx(e.to_string()))
        },
        ShapeMode::Fixed,
    )?)
}
