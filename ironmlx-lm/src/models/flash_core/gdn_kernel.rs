//! Pinned MLX-VLM Dk=128 prefill kernel. Its explicit butterfly reduction
//! matters for long Flash trajectories; decode keeps the shared Q1 kernel.
//! [`chunk_on`] runs a whole chunk of the layer, the same recurrence 16 rows
//! at a time, on the M5 tensor units, for a target that takes its sums in
//! another order.
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;
fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(kernel) = KERNEL.get() {
        return Ok(kernel);
    }
    let reference = include_str!("../../../vendor/mlx-vlm/mlx_vlm/models/qwen3_5/gated_delta.py");
    let source = reference
        .split_once("def _make_gated_delta_packed_kernel():")
        .and_then(|(_, x)| x.split_once("source = r\"\"\""))
        .and_then(|(_, x)| x.split_once("\"\"\"").map(|(body, _)| body))
        .context("pinned GDN prefill source missing")?;
    let built = MetalKernel::builder("ironmlx_flash_gdn_packed_btree")
        .inputs(&["q", "k", "v", "g", "beta", "state_in", "T"])
        .outputs(&["y", "state_out"])
        .source(source)
        .build()?;
    let _ = KERNEL.set(built);
    Ok(KERNEL.get().unwrap())
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    let qs = q.shape();
    let qd = qs.as_slice();
    let vs = v.shape();
    let vd = vs.as_slice();
    ensure!(
        qd.len() == 4
            && vd.len() == 4
            && qd[0] == vd[0]
            && qd[1] == vd[1]
            && qd[1] > 1
            && qd[3] == 128
            && vd[3] % 8 == 0
            && state.dtype() == Dtype::Float32
            && g.dtype() == Dtype::Float32,
        "invalid Flash GDN packed geometry"
    );
    let (b, t, hk, dk, hv, dv) = (qd[0], qd[1], qd[2], qd[3], vd[2], vd[3]);
    let length = Array::try_from((&[t][..], ()))?;
    let mut outputs = kernel()?
        .dispatch_builder()
        .inputs(&[q, k, v, g, beta, state, &length])
        .output_shapes(&[Shape::from(&[b, t, hv, dv][..]), state.shape()])
        .output_dtypes(&[q.dtype(), state.dtype()])
        .template_int("Dk", dk)
        .template_int("Dv", dv)
        .template_int("Hk", hk)
        .template_int("Hv", hv)
        .template_dtype("InT", q.dtype())
        .template_dtype("StT", state.dtype())
        .grid(32, dv / 8, b * hv)
        .threadgroup(32, 2, 1)
        .stream(target)
        .dispatch()?;
    Ok((outputs.take_at(0)?, outputs.take_at(0)?))
}

/// SIMD groups that share 16 state rows in [`chunk_on`]'s scan, each with
/// half of the key columns: two make a block's chain of products shortest.
const PARTS: i32 = 2;

/// Rows of a block of [`chunk_on`].
const BLOCK: i32 = 16;

/// The tensor operations, and a power of two that brings magnitudes of at
/// most `most` just below 2^15 with its inverse, finite for zero too. A
/// value enters a product as a 16-bit float and what that leaves of it; the
/// compiler must not reassociate the difference away.
const BLOCKS_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#pragma clang fp reassociate(off)
inline float2 iron_half_scale(float2 most, thread float2 &inverse) {
  const uint2 exponent = clamp(as_type<uint2>(most) >> 23, uint2(15), uint2(254));
  inverse = as_type<float2>((exponent - 14) << 23);
  return as_type<float2>(min(uint2(254 + 14) - exponent, uint2(254)) << 23);
}
inline float iron_largest(float4 value) {
  const float4 size = abs(value);
  return max(max(size.x, size.y), max(size.z, size.w));
}
"#;

/// What [`chunk_on`] leaves of a chunk: the gated norm of the recurrence's
/// outputs, the state after its last row, and the convolution's last input
/// rows.
pub(crate) struct Chunk {
    pub(crate) normed: Array,
    pub(crate) state: Array,
    pub(crate) tail: Array,
}

/// A prefill chunk of one request's gated-delta layer on the M5 tensor
/// units, from the layer's input projections to its gated norm: the chunk
/// preparation's convolution, norms and gates, [`prefill_on`]'s recurrence a
/// block of rows at a time with its sums in another order and the state
/// carried in 32-bit floats, and the gated norm, without the keys, queries
/// and values between them. `None` for shapes the kernels do not take.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_on(
    qkv: &Array,
    z: &Array,
    a: &Array,
    b: &Array,
    conv: &Array,
    weight: &Array,
    a_log: &Array,
    dt_bias: &Array,
    norm_weight: &Array,
    eps: f32,
    state: &Array,
    target: StreamOrDevice,
) -> Result<Option<Chunk>> {
    let &[1, t, 8192] = qkv.shape().as_slice() else {
        return Ok(None);
    };
    if t < 2 * BLOCK
        || [qkv, z, a, b, conv, weight, a_log, dt_bias, norm_weight]
            .iter()
            .any(|p| p.dtype() != Dtype::Bfloat16)
        || z.shape().as_slice() != [1, t, 4096]
        || a.shape().as_slice() != [1, t, 32]
        || b.shape().as_slice() != [1, t, 32]
        || conv.shape().as_slice() != [1, 3, 8192]
        || weight.shape().as_slice() != [8192, 4, 1]
        || a_log.size() != 32
        || dt_bias.size() != 32
        || norm_weight.shape().as_slice() != [128]
        || state.shape().as_slice() != [1, 32, 128, 128]
        || state.dtype() != Dtype::Float32
        || !crate::nn::m5_affine4::tensor_unit_available()
    {
        return Ok(None);
    }
    static PREPARE: OnceLock<MetalKernel> = OnceLock::new();
    static SCAN: OnceLock<MetalKernel> = OnceLock::new();
    static GATE: OnceLock<MetalKernel> = OnceLock::new();
    if PREPARE.get().is_none() {
        let built = MetalKernel::builder("ironmlx_flash_gdn_chunk_prepare")
            .inputs(&["qkv", "a", "b", "conv", "w", "a_log", "dt_bias", "silu"])
            .outputs(&[
                "decay",
                "high_parts",
                "low_parts",
                "units",
                "kq",
                "key_most",
                "tail",
            ])
            .header([BLOCKS_HEADER, crate::nn::gdn_prep::HEADER].concat())
            .source(include_str!("gdn_chunk_prepare.metal"))
            .build()?;
        let _ = PREPARE.set(built);
    }
    if SCAN.get().is_none() {
        let built = MetalKernel::builder("ironmlx_flash_gdn_chunk_scan")
            .inputs(&[
                "kq",
                "qkv",
                "conv",
                "w",
                "silu",
                "decay",
                "high_parts",
                "low_parts",
                "units",
                "key_most",
                "state_in",
                "z",
            ])
            .outputs(&["out", "state_out"])
            .header(BLOCKS_HEADER)
            .source(include_str!("gdn_chunk_scan.metal"))
            .build()?;
        let _ = SCAN.set(built);
    }
    if GATE.get().is_none() {
        let built = MetalKernel::builder("ironmlx_flash_gdn_chunk_gate")
            .inputs(&["y", "z", "weight", "epsilon", "sig"])
            .outputs(&["out"])
            .source(include_str!("gdn_chunk_gate.metal"))
            .build()?;
        let _ = GATE.set(built);
    }
    let silu = super::math::activation_table(super::math::ActivationTable::Bf16Silu, target)?;
    let blocks = (t + BLOCK - 1) / BLOCK;
    let rows = blocks * BLOCK;
    let mut prepared = PREPARE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[qkv, a, b, conv, weight, a_log, dt_bias, &silu])
        .output_shapes(&[
            Shape::from([32, rows]),
            Shape::from([32 * blocks, BLOCK, 2 * BLOCK]),
            Shape::from([32 * blocks, BLOCK, 2 * BLOCK]),
            Shape::from([32 * blocks, 2 * BLOCK]),
            Shape::from([16 * blocks, 2 * BLOCK, 128]),
            Shape::from([32 * blocks]),
            Shape::from([1, 3, 8192]),
        ])
        .output_dtypes(&[
            Dtype::Float32,
            Dtype::Float16,
            Dtype::Float16,
            Dtype::Float32,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Bfloat16,
        ])
        .grid(64, blocks, 16)
        .threadgroup(64, 1, 1)
        .stream(target)
        .dispatch()?;
    let decay = prepared.take_at(0)?;
    let high = prepared.take_at(0)?;
    let low = prepared.take_at(0)?;
    let units = prepared.take_at(0)?;
    let kq = prepared.take_at(0)?;
    let key_most = prepared.take_at(0)?;
    let tail = prepared.take_at(0)?;
    // `z` only orders the scan after its projection (gdn_chunk_scan.metal).
    let mut outputs = SCAN
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            &kq, qkv, conv, weight, &silu, &decay, &high, &low, &units, &key_most, state, z,
        ])
        .output_shapes(&[Shape::from([32, blocks, 128, BLOCK]), state.shape()])
        .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
        .grid(32 * PARTS, 8, 32)
        .threadgroup(32 * PARTS, 1, 1)
        .stream(target)
        .dispatch()?;
    let y = outputs.take_at(0)?;
    let state = outputs.take_at(0)?;
    let epsilon = Array::try_from((&[eps][..], [1]))?;
    let sig = super::math::activation_table(super::math::ActivationTable::F32Sigmoid, target)?;
    let mut gated = GATE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&y, z, norm_weight, &epsilon, &sig])
        .output_shapes(&[Shape::from([1, t, 32, 128])])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(32, 32, blocks)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    let normed = gated.take_at(0)?;
    Ok(Some(Chunk {
        normed,
        state,
        tail,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    /// A chunk's kernels give the chunk preparation, the row-by-row kernel
    /// and the gated norm to within the rounding of their different sums:
    /// for whole and ragged last blocks, and for gates that keep nearly all
    /// of the state, as a long memory's do, or drop it to zero within a
    /// block, as a prompt's first rows do.
    #[test]
    #[serial(mlx_metal)]
    fn chunk_matches_the_row_by_row_recurrence() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        // (rows, the decay gates' inputs: mean and deviation)
        for (rows, gate) in [
            (32, (-3.0, 1.0)),
            (63, (0.0, 30.0)),
            (64, (-1.0, 3.0)),
            (100, (-3.0, 1.0)),
            (257, (0.0, 30.0)),
            (2048, (-3.0, 1.0)),
            (2049, (0.0, 60.0)),
            (4096, (-9.0, 1.0)),
        ] {
            let normal = |shape: &[i32], seed: u64, scale: f64, dtype: Dtype| -> Result<Array> {
                let key = mlx::random::key(seed)?;
                Ok(mlx::random::normal()
                    .shape(shape)
                    .scale(scale)
                    .key(&key)
                    .sample()?
                    .astype(dtype)?)
            };
            let bf = Dtype::Bfloat16;
            let qkv = normal(&[1, rows, 8192], 1, 2.0, bf)?;
            let z = normal(&[1, rows, 4096], 2, 3.0, bf)?;
            let mean = Array::try_from((&[gate.0 as f32][..], [1]))?;
            let a = (&normal(&[1, rows, 32], 3, gate.1, Dtype::Float32)? + &mean).astype(bf)?;
            let b = normal(&[1, rows, 32], 4, 3.0, bf)?;
            let conv = normal(&[1, 3, 8192], 5, 2.0, bf)?;
            let weight = normal(&[8192, 4, 1], 6, 0.5, bf)?;
            let a_log = normal(&[32], 7, 1.0, bf)?;
            let dt_bias = normal(&[32], 8, 1.0, bf)?;
            let norm_weight = normal(&[128], 9, 1.0, bf)?;
            let state = normal(&[1, 32, 128, 128], 10, 0.1, Dtype::Float32)?;
            let p = crate::models::qwen4_moe::qwen4_m5::gdn_prefill_prep_on(
                &qkv, &a, &b, &conv, &weight, &a_log, &dt_bias, t,
            )?
            .expect("preparation");
            let (y, after) = prefill_on(&p.q, &p.k, &p.v, &p.g, &p.beta, &state, t)?;
            let normed = super::super::math::sigmoid_gated_rms_impl(
                &y,
                &z.reshape_on((1, rows, 32, 128), t)?,
                &norm_weight,
                1e-6,
                t,
                true,
            )?;
            let chunk = chunk_on(
                &qkv,
                &z,
                &a,
                &b,
                &conv,
                &weight,
                &a_log,
                &dt_bias,
                &norm_weight,
                1e-6,
                &state,
                t,
            )?
            .expect("chunk");
            let worst = |a: &Array, b: &Array| -> Result<(f32, f32)> {
                ensure!(a.shape() == b.shape(), "shapes differ at {rows} rows");
                let a = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
                let b = b.astype(Dtype::Float32)?.to_vec::<f32>()?;
                ensure!(
                    a.iter().chain(&b).all(|x| x.is_finite()),
                    "{} of {} values are not finite at {rows} rows",
                    b.iter().filter(|x| !x.is_finite()).count(),
                    b.len()
                );
                let scale = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let diff = a
                    .iter()
                    .zip(&b)
                    .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                Ok((diff, scale))
            };
            let (dy, sy) = worst(&normed, &chunk.normed)?;
            let (ds, ss) = worst(&after, &chunk.state)?;
            let (dc, _) = worst(&p.conv_input, &chunk.tail)?;
            // An output differs by a rounding of BF16 at most; the state by
            // the rounding of 32-bit sums over the chunk; the convolution's
            // rows are copies.
            ensure!(
                dy <= 0.01 * sy && ds <= 5e-6 * ss && dc == 0.0,
                "the chunk diverges at {rows} rows: outputs by {dy} of {sy}, state by {ds} of {ss}, \
                 convolution rows by {dc}"
            );
        }
        Ok(())
    }
}
