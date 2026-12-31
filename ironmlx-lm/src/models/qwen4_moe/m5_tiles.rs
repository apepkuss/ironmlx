//! Routed and shared experts on the M5 tensor units, for a verification
//! window and for the chunks of a prefill.
//!
//! The routes are cut into tiles of up to 16 rows of one expert,
//! whose weights a tile reads once for all of them. A product always spans 16
//! rows and a row's sums do not depend on the others, so verification,
//! rollback and single-token steps agree whatever window they run in. A
//! window sums the gate's and the up's inputs in four quarters and a wider
//! pass in one run, so a row's bits are a window's or a prefill chunk's.
use super::math::{activation_table, ActivationTable};
use crate::nn::{linear::Linear, moe_m5_experts::Store};
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

const HEADER: &str = include_str!("qwen4_m5_tiles_header.metal");
/// Words of the kernels' `IronTile`.
const TILE_WORDS: i32 = 10;
/// Most rows of a window, whose tiles sit at their first routes.
const WINDOW_ROWS: i32 = 32;
/// Most rows of one pass: a route, one of nine a row, is a 16-bit index.
pub(crate) const MAX_ROWS: i32 = 4096;

fn kernel(
    slot: &'static OnceLock<MetalKernel>,
    name: &str,
    inputs: &[&str],
    output: &str,
    source: &str,
) -> Result<&'static MetalKernel> {
    if slot.get().is_none() {
        let built = MetalKernel::builder(name)
            .inputs(inputs)
            .outputs(&[output])
            .header(HEADER)
            .source(source)
            .build()?;
        let _ = slot.set(built);
    }
    Ok(slot.get().expect("kernel built"))
}

/// Whether [`experts_on`] takes a store of `shape` beside the shared expert's
/// gate `route`, for BF16 activations.
pub(crate) fn takes(shape: [i32; 3], route: &Linear) -> bool {
    route.quantized_parts().is_some_and(|gate| {
        shape == [256, 2048, 512]
            && matches!(gate.bits, 4 | 8)
            && gate.group_size == 64
            && gate.bias.is_none()
            && gate.mode == crate::core::weights::QuantMode::Affine
            && gate.weight.shape().as_slice() == [1, 64 * gate.bits]
            && gate.scales.dtype() == Dtype::Bfloat16
            && gate.biases.is_some_and(|b| b.dtype() == Dtype::Bfloat16)
    })
}

/// The experts' output `[rows, 2048]` for `x` `[rows, 2048]`, or with `hyper`
/// (residual streams and injection gates) the updated streams
/// `[rows, 4 * 2048]`. `None` for shapes the kernels do not take.
pub(crate) fn experts_on(
    store: &Store,
    x: &Array,
    ids: &Array,
    scores: &Array,
    route: &Linear,
    hyper: Option<[&Array; 2]>,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    let &[rows, 2048] = x.shape().as_slice() else {
        return Ok(None);
    };
    let Some(gate) = route.quantized_parts() else {
        return Ok(None);
    };
    let Some(gate_biases) = gate.biases else {
        return Ok(None);
    };
    if rows > MAX_ROWS && hyper.is_none() {
        // Rows do not depend on each other: a longer pass runs in parts.
        let mut parts = Vec::new();
        for first in (0..rows).step_by(MAX_ROWS as usize) {
            let last = (first + MAX_ROWS).min(rows);
            let cut = |a: &Array, width: i32| {
                mlx::ops::indexing::slice_on(a, [first, 0], [last, width], t)
            };
            let Some(part) = experts_on(
                store,
                &cut(x, 2048)?,
                &cut(ids, 8)?,
                &cut(scores, 8)?,
                route,
                None,
                t,
            )?
            else {
                return Ok(None);
            };
            parts.push(part);
        }
        let parts: Vec<&Array> = parts.iter().collect();
        return Ok(Some(mlx::ops::shape::concatenate_on(&parts, 0, t)?));
    }
    if !(1..=MAX_ROWS).contains(&rows)
        || !takes(store.shape(), route)
        || x.dtype() != Dtype::Bfloat16
        || ids.shape().as_slice() != [rows, 8]
        || ids.dtype() != Dtype::Uint32
        || scores.shape().as_slice() != [rows, 8]
        || scores.dtype() != Dtype::Bfloat16
    {
        return Ok(None);
    }
    let [[w, p], [dw, dp], [sw, sp], [sdw, sdp]] = store.tiles(t)?;
    let one = |mut out: mlx::ArrayVec| -> Result<Array> { Ok(out.take_at(0)?) };
    static PROB: OnceLock<MetalKernel> = OnceLock::new();
    let prob = one(kernel(
        &PROB,
        "ironmlx_qwen4_m5_tiles_prob",
        &["x", "w", "s", "b"],
        "prob",
        include_str!("qwen4_m5_tiles_prob.metal"),
    )?
    .dispatch_builder()
    .inputs(&[x, gate.weight, gate.scales, gate_biases])
    .output_shapes(&[Shape::from([rows])])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("BITS", gate.bits)
    .grid(32 * rows, 1, 1)
    .threadgroup(32, 1, 1)
    .stream(t)
    .dispatch()?)?;
    // A window's kernels find their tiles in its routes themselves; a wider
    // pass lists them first. The tile count is an input there: a template
    // value would compile the kernel again for every length of a chunk.
    static WIDE_PLAN: OnceLock<MetalKernel> = OnceLock::new();
    let window = rows <= WINDOW_ROWS;
    let (count, tiles) = if window {
        (rows * 8 + 2, ids.clone())
    } else {
        // Every expert may end in a tile that is not full.
        let count = rows * 9 / 16 + 257;
        let threads = 288;
        let bound = Array::try_from((&[count as u32; 8][..], [8]))?;
        let tiles = one(kernel(
            &WIDE_PLAN,
            "ironmlx_qwen4_m5_tiles_plan_wide",
            &["ids", "bound"],
            "tiles",
            include_str!("qwen4_m5_tiles_plan_wide.metal"),
        )?
        .dispatch_builder()
        .inputs(&[ids, &bound])
        .template_int("THREADS", threads)
        .grid(threads, 1, 1)
        .threadgroup(threads, 1, 1)
        .output_shapes(&[Shape::from([count, TILE_WORDS])])
        .output_dtypes(&[Dtype::Uint32])
        .stream(t)
        .dispatch()?)?;
        (count, tiles)
    };
    static GATE_UP: OnceLock<MetalKernel> = OnceLock::new();
    static WINDOW_GATE_UP: OnceLock<MetalKernel> = OnceLock::new();
    static WINDOW_DOWN: OnceLock<MetalKernel> = OnceLock::new();
    let gate_up = if window {
        kernel(
            &WINDOW_GATE_UP,
            "ironmlx_qwen4_m5_tiles_window_gate_up",
            &["x", "tiles", "w", "p", "sw", "sp", "silu"],
            "act",
            concat!(
                "#define IRON_WINDOW_TILES 1\n",
                include_str!("qwen4_m5_tiles_gateup.metal")
            ),
        )?
    } else {
        kernel(
            &GATE_UP,
            "ironmlx_qwen4_m5_tiles_gate_up",
            &["x", "tiles", "w", "p", "sw", "sp", "silu"],
            "act",
            include_str!("qwen4_m5_tiles_gateup.metal"),
        )?
    };
    // A window's threadgroup splits each projection's inputs among four SIMD groups.
    let gate_up_threads = if window { 256 } else { 64 };
    let act = one(gate_up
        .dispatch_builder()
        .inputs(&[
            x,
            &tiles,
            &w,
            &p,
            &sw,
            &sp,
            &activation_table(ActivationTable::Bf16Silu, t)?,
        ])
        .output_shapes(&[Shape::from([rows * 9, 512])])
        .output_dtypes(&[Dtype::Bfloat16])
        .template_int("SHARED_BITS", store.shared_bits())
        .grid(gate_up_threads * 16, count, 1)
        .threadgroup(gate_up_threads, 1, 1)
        .stream(t)
        .dispatch()?)?;
    static DOWN: OnceLock<MetalKernel> = OnceLock::new();
    let down = if window {
        kernel(
            &WINDOW_DOWN,
            "ironmlx_qwen4_m5_tiles_window_down",
            &["act", "tiles", "w", "p", "sw", "sp"],
            "part",
            concat!(
                "#define IRON_WINDOW_TILES 1\n",
                include_str!("qwen4_m5_tiles_down.metal")
            ),
        )?
    } else {
        kernel(
            &DOWN,
            "ironmlx_qwen4_m5_tiles_down",
            &["act", "tiles", "w", "p", "sw", "sp"],
            "part",
            include_str!("qwen4_m5_tiles_down.metal"),
        )?
    };
    let part = one(down
        .dispatch_builder()
        .inputs(&[&act, &tiles, &dw, &dp, &sdw, &sdp])
        .output_shapes(&[Shape::from([rows * 9, 2048])])
        .output_dtypes(&[Dtype::Bfloat16])
        .template_int("SHARED_BITS", store.shared_bits())
        .grid(64 * 32, count, 1)
        .threadgroup(64, 1, 1)
        .stream(t)
        .dispatch()?)?;
    static COMBINE: OnceLock<MetalKernel> = OnceLock::new();
    let streams = if hyper.is_some() { 4 } else { 1 };
    let [residual, injection] = hyper.unwrap_or([x, x]);
    Ok(Some(one(kernel(
        &COMBINE,
        "ironmlx_qwen4_m5_tiles_combine",
        &["part", "scores", "prob", "residual", "gate"],
        "y",
        include_str!("qwen4_m5_tiles_combine.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&part, scores, &prob, residual, injection])
    .output_shapes(&[Shape::from([rows, streams * 2048])])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("STREAMS", streams)
    .grid(512, rows, 1)
    .threadgroup(64, 1, 1)
    .stream(t)
    .dispatch()?)?))
}
