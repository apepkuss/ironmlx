//! Single-token hyper-connection mixing with SIMD reductions on ordinary Metal.
use crate::models::flash_core::math::ActivationTable;
use crate::nn::Linear;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

// Fused mixes with 4-bit weights, which only the M1 path may run.
#[cfg(test)]
thread_local! {
    pub(super) static AFFINE4_MIXES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `None` when the fused kernels do not cover these weights. Without
/// `affine4`, 4-bit weights keep the general path: only the bound M1 pair
/// may pass it.
pub(super) fn mix(
    x: &Array,
    down: &Linear,
    up: &Linear,
    inject: &Linear,
    affine4: bool,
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
    let bits = d.bits;
    let columns = 8192 * bits / 32;
    if !(bits == 8 || (affine4 && bits == 4))
        || ![&d, &i, &u].iter().all(|p| {
            p.bits == bits
                && p.group_size == 64
                && p.mode == crate::core::weights::QuantMode::Affine
                && p.scales.dtype() == Dtype::Bfloat16
                && p.biases.is_some()
                && p.bias.is_none()
        })
        || d.weight.shape().as_slice() != [256, columns]
        || i.weight.shape().as_slice() != [4, columns]
        || u.weight.shape().as_slice() != [8192, columns / 32]
    {
        return Ok(None);
    }
    static DOWN: OnceLock<MetalKernel> = OnceLock::new();
    static UP: OnceLock<MetalKernel> = OnceLock::new();
    static DOWN_Q4: OnceLock<MetalKernel> = OnceLock::new();
    static UP_Q4: OnceLock<MetalKernel> = OnceLock::new();
    let (down_slot, down_name, down_source, up_slot, up_name, up_source) = if bits == 4 {
        (
            &DOWN_Q4,
            "ironmlx_qwen4_hc_vector_down_q4",
            include_str!("ordinary_hc_down_q4.metal"),
            &UP_Q4,
            "ironmlx_qwen4_hc_vector_up_q4",
            include_str!("ordinary_hc_up_q4.metal"),
        )
    } else {
        (
            &DOWN,
            "ironmlx_qwen4_hc_vector_down",
            include_str!("ordinary_hc_down.metal"),
            &UP,
            "ironmlx_qwen4_hc_vector_up",
            include_str!("ordinary_hc_up.metal"),
        )
    };
    if down_slot.get().is_none() {
        let k = MetalKernel::builder(down_name)
            .inputs(&["x", "wd", "sd", "bd", "wi", "si", "bi", "sig"])
            .outputs(&["activated", "injection"])
            .source(down_source)
            .build()?;
        let _ = down_slot.set(k);
    }
    if up_slot.get().is_none() {
        let k = MetalKernel::builder(up_name)
            .inputs(&["act", "w", "sc", "bias", "norm", "sig"])
            .outputs(&["out"])
            .source(up_source)
            .build()?;
        let _ = up_slot.set(k);
    }
    let sig = super::math::activation_table(ActivationTable::Bf16Sigmoid, t)?;
    const THREADS: i32 = 256;
    let mut outputs = down_slot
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
    let y = up_slot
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
    #[cfg(test)]
    if bits == 4 {
        AFFINE4_MIXES.set(AFFINE4_MIXES.get() + 1);
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::flash_core::math as fm;

    fn noise(shape: &[i32], seed: u64, scale: f32) -> Result<Array> {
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

    fn bits_of(a: &Array) -> Result<Vec<u32>> {
        Ok(a.astype(Dtype::Float32)?
            .reshape([-1])?
            .to_vec::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    /// The fused mix gives the bits of the operations it replaces, and 4-bit
    /// weights are left to those operations unless the caller asks.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn fused_mix_matches_the_op_chain() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let streams = fm::Scalar::new(4., Dtype::Bfloat16)?;
        let two = fm::Scalar::new(2., Dtype::Bfloat16)?;
        for bits in [4, 8] {
            let linear = |n, k, seed| -> Result<Linear> {
                let w = noise(&[n, k], seed, 0.04)?;
                let p = mlx::quantization::quantize(&w, Some(64), Some(bits), "affine", None)?;
                Ok(Linear::new_quant(
                    p[0].clone(),
                    p[1].clone(),
                    Some(p[2].clone()),
                    None,
                    64,
                    bits,
                ))
            };
            // The checkpoint stores both projections as one, so they are views.
            let joined = linear(260, 8192, 51)?;
            let parts = joined.split_quantized_outputs(&[256, 4], "HC test")?;
            let up = linear(8192, 256, 52)?;
            for seed in 0..24 {
                let x = noise(
                    &[1, 1, 8192],
                    100 + seed,
                    [0.05, 0.75, 6.0][seed as usize % 3],
                )?;
                assert_eq!(
                    mix(&x, &parts[0], &up, &parts[1], false, t)?.is_some(),
                    bits == 8
                );
                let (y, gate) = mix(&x, &parts[0], &up, &parts[1], true, t)?
                    .ok_or_else(|| anyhow::anyhow!("no fused {bits}-bit mix"))?;
                let act = fm::hc_activate_on(&parts[0].forward_on(&x, t)?, &streams, t)?;
                let expected = fm::hc_mix_on(&up.forward_on(&act, t)?, &x, 4, 2048, t)?;
                let injected = parts[1].forward_singleton_gather_on(&x, t)?;
                let expected_gate = fm::hc_injection_gate_on(&injected, &streams, &two, t)?;
                assert!(bits_of(&y)? == bits_of(&expected)?, "{bits}-bit mix {seed}");
                assert_eq!(bits_of(&gate)?, bits_of(&expected_gate)?, "{bits}-bit gate");
            }
        }
        Ok(())
    }
}
