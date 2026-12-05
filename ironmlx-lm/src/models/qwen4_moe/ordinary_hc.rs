//! Single-token hyper-connection mixing with SIMD reductions on ordinary Metal.
use crate::models::flash_core::math::ActivationTable;
use crate::nn::Linear;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

pub(super) fn mix(
    x: &Array,
    down: &Linear,
    up: &Linear,
    inject: &Linear,
    t: StreamOrDevice,
) -> Result<Option<(Array, Array)>> {
    if x.dtype() != Dtype::Bfloat16 || x.shape().as_slice() != [1, 1, 8192] {
        return Ok(None);
    }
    let Some(d) = down.quantized_parts() else {
        return Ok(None);
    };
    let Some(i) = inject.quantized_parts() else {
        return Ok(None);
    };
    let Some(u) = up.quantized_parts() else {
        return Ok(None);
    };
    if ![&d, &i, &u].iter().all(|p| {
        p.bits == 8
            && p.group_size == 64
            && p.mode == crate::core::weights::QuantMode::Affine
            && p.scales.dtype() == Dtype::Bfloat16
            && p.biases.is_some()
            && p.bias.is_none()
    }) || d.weight.shape().as_slice() != [256, 2048]
        || i.weight.shape().as_slice() != [4, 2048]
        || u.weight.shape().as_slice() != [8192, 64]
    {
        return Ok(None);
    }
    static DOWN: OnceLock<MetalKernel> = OnceLock::new();
    static UP: OnceLock<MetalKernel> = OnceLock::new();
    if DOWN.get().is_none() {
        let k = MetalKernel::builder("ironmlx_qwen4_hc_vector_down")
            .inputs(&["x", "wd", "sd", "bd", "wi", "si", "bi", "sig"])
            .outputs(&["activated", "injection"])
            .source(include_str!("ordinary_hc_down.metal"))
            .build()?;
        let _ = DOWN.set(k);
    }
    if UP.get().is_none() {
        let k = MetalKernel::builder("ironmlx_qwen4_hc_vector_up")
            .inputs(&["act", "w", "sc", "bias", "norm", "sig"])
            .outputs(&["out"])
            .source(include_str!("ordinary_hc_up.metal"))
            .build()?;
        let _ = UP.set(k);
    }
    let sig = super::math::activation_table(ActivationTable::Bf16Sigmoid, t)?;
    const THREADS: i32 = 256;
    let mut outputs = DOWN
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            x,
            d.weight,
            d.scales,
            d.biases.unwrap(),
            i.weight,
            i.scales,
            i.biases.unwrap(),
            &sig,
        ])
        .output_shapes(&[Shape::from([1, 1, 256]), Shape::from([1, 1, 4])])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .template_int("R", 256)
        .template_int("K", 8192)
        .template_int("SG", THREADS / 32)
        .grid(260 * THREADS, 1, 1)
        .threadgroup(THREADS, 1, 1)
        .stream(t)
        .dispatch()?;
    let act = outputs.take_at(0)?;
    let injection = outputs.take_at(0)?;
    let y = UP
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&act, u.weight, u.scales, u.biases.unwrap(), x, &sig])
        .output_shapes(&[Shape::from([1, 1, 2048])])
        .output_dtypes(&[Dtype::Bfloat16])
        .template_int("H", 2048)
        .grid(2048 * 32, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(t)
        .dispatch()?
        .take_at(0)?;
    Ok(Some((y, injection)))
}

pub(super) fn mix_projected(projected: &Array, norm: &Array, t: StreamOrDevice) -> Result<Array> {
    static MIX: OnceLock<MetalKernel> = OnceLock::new();
    if MIX.get().is_none() {
        let f = MetalKernel::builder("ironmlx_qwen4_mix_streams")
            .inputs(&["gates", "norm", "sig"])
            .outputs(&["out"])
            .source(
                r#"
           uint i=thread_position_in_grid.x, m=i/2048, d=i%2048;
           bfloat sum=0;
           for(uint h=0;h<4;h++){
             uint idx=(4*m+h)*2048+d;
             volatile bfloat value=sig[as_type<ushort>(gates[idx])]*norm[idx];
             sum=bfloat(sum+value);
           }
           out[i]=sum*bfloat(.25f);
        "#,
            )
            .build()?;
        let _ = MIX.set(f);
    }
    let seq = norm.shape().as_slice()[1];
    let sig = super::math::activation_table(ActivationTable::Bf16Sigmoid, t)?;
    Ok(MIX
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[projected, norm, &sig])
        .output_shapes(&[Shape::from([1, seq, 2048])])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(2048 * seq, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(t)
        .dispatch()?
        .take_at(0)?)
}
