//! Hyper-connection kernels of a DFlash2 verification window, on the tiled
//! products of [`crate::nn::m5_window`].
use crate::nn::m5_window::{kernel, rows_of, WindowTiles};
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// The hyper-connection's low-rank activation `[1, M, 256]` and injection
/// gates `[1, M, 4]` from its stream norms `[1, M, 8192]`.
pub(super) fn hyper_down_on(
    x: &Array,
    tiles: &WindowTiles,
    t: StreamOrDevice,
) -> Result<Option<(Array, Array)>> {
    static SUMS: OnceLock<MetalKernel> = OnceLock::new();
    static FINISH: OnceLock<MetalKernel> = OnceLock::new();
    let Some(rows) = rows_of(x, 8192) else {
        return Ok(None);
    };
    if tiles.inputs != 8192 || !matches!(tiles.outputs, 256 | 260) {
        return Ok(None);
    }
    const PARTS: i32 = 4;
    const SLICES: i32 = 16;
    let (product, products) = tiles.products(rows);
    let sums = kernel(
        &SUMS,
        "ironmlx_qwen4_m5_window_hyper_down",
        &["x", "w", "sb"],
        &["sums"],
        include_str!("qwen4_m5_tensor_down.metal"),
    )?
    .dispatch_builder()
    .inputs(&[x, &tiles.weight, &tiles.pairs])
    .output_shapes(&[Shape::from([PARTS, rows, tiles.padded])])
    .output_dtypes(&[Dtype::Float32])
    .template_int("R", product)
    .template_int("BITS", tiles.bits)
    .template_int("NPAD", tiles.padded)
    .template_int("PARTS", PARTS)
    .template_int("SK", SLICES)
    .grid(tiles.padded * PARTS * SLICES, products, 1)
    .threadgroup(32 * SLICES, 1, 1)
    .stream(t)
    .dispatch()?
    .take_at(0)?;
    let mut out = kernel(
        &FINISH,
        "ironmlx_qwen4_m5_window_hyper_finish",
        &["sums"],
        &["activated", "injection"],
        include_str!("qwen4_m5_tensor_down_finish.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&sums])
    .output_shapes(&[Shape::from([1, rows, 256]), Shape::from([1, rows, 4])])
    .output_dtypes(&[Dtype::Bfloat16; 2])
    .template_int("NPAD", tiles.padded)
    .template_int("PARTS", PARTS)
    .grid(tiles.padded / 4, rows, 1)
    .threadgroup(tiles.padded / 8, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(Some((out.take_at(0)?, out.take_at(0)?)))
}

/// The branch input `[1, M, 2048]`: the sigmoid-gated mean of the four
/// normalized streams.
pub(super) fn hyper_mix_on(
    activated: &Array,
    tiles: &WindowTiles,
    normed: &Array,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let Some(rows) = rows_of(activated, 256) else {
        return Ok(None);
    };
    if (tiles.inputs, tiles.outputs) != (256, 8192) || rows_of(normed, 8192) != Some(rows) {
        return Ok(None);
    }
    const SLICES: i32 = 4;
    let (product, products) = tiles.products(rows);
    let mut out = kernel(
        &SLOT,
        "ironmlx_qwen4_m5_window_hyper_mix",
        &["x", "w", "sb", "norm", "sig"],
        &["y"],
        include_str!("qwen4_m5_tensor_mix.metal"),
    )?
    .dispatch_builder()
    .inputs(&[
        activated,
        &tiles.weight,
        &tiles.pairs,
        normed,
        &super::qwen4_m5::sigmoid_table(false, t)?,
    ])
    .output_shapes(&[Shape::from([1, rows, 2048])])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("R", product)
    .template_int("BITS", tiles.bits)
    .template_int("SK", SLICES)
    .grid(64 * 128 * SLICES, products, 1)
    .threadgroup(128 * SLICES, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(Some(out.take_at(0)?))
}
