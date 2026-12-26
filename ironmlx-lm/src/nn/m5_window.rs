//! One-pass affine4 projections of a speculative verification window on the M5 tensor
//! units. Windows of one to eight rows share these kernels, whose product
//! always spans eight rows: a row's bits do not depend on the window's width,
//! so verification, rollback and single-token steps agree. A pass over
//! several requests' windows takes up to two such products.
use crate::nn::linear::QuantizedLinearParts;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

pub(crate) const ROWS: i32 = 8;
/// Shared by every window kernel: the tiled affine4 product.
const HEADER: &str = include_str!("m5_window_header.metal");

/// An affine4 group-64 weight in 32-output tiles, with its scale and bias
/// pairs grouped by input block. Output rows are padded to whole tiles.
#[derive(Clone)]
pub(crate) struct WindowTiles {
    pub(crate) weight: Array,
    pub(crate) pairs: Array,
    pub(crate) outputs: i32,
    pub(crate) padded: i32,
    pub(crate) inputs: i32,
}

impl WindowTiles {
    /// Bytes of the tiled copy of a checkpoint tensor set of `bytes`,
    /// allowing for tile padding.
    pub(crate) fn bytes_for(bytes: u64) -> u64 {
        bytes + bytes / 8
    }

    pub(crate) fn prepare(p: &QuantizedLinearParts<'_>, t: StreamOrDevice) -> Result<Option<Self>> {
        use mlx::ops::shape::*;
        let [outputs, packed] = *p.weight.shape().as_slice() else {
            return Ok(None);
        };
        let Some(biases) = p.biases else {
            return Ok(None);
        };
        let inputs = packed * 8;
        if p.bits != 4
            || p.group_size != 64
            || p.bias.is_some()
            || p.mode != crate::core::weights::QuantMode::Affine
            || inputs % 64 != 0
            || p.weight.dtype() != Dtype::Uint32
            || p.scales.dtype() != Dtype::Bfloat16
            || biases.dtype() != Dtype::Bfloat16
            || p.scales.shape().as_slice() != [outputs, inputs / 64]
            || biases.shape() != p.scales.shape()
        {
            return Ok(None);
        }
        let padded = (outputs + 31) / 32 * 32;
        let pad = |a: &Array| -> Result<Array> {
            if padded == outputs {
                return Ok(a.clone());
            }
            let zeros = Array::zeros([padded - outputs, a.shape().as_slice()[1]], a.dtype())?;
            Ok(concatenate_on(&[a, &zeros], 0, t)?)
        };
        let weight = reshape_on(&pad(p.weight)?, &[padded / 32, 32, packed / 8, 8][..], t)?;
        let weight = contiguous_on(&transpose_axes_on(&weight, &[0, 2, 1, 3][..], t)?, false, t)?;
        let weight = reshape_on(&weight, &[padded, packed][..], t)?;
        let pairs = contiguous_on(
            &stack_on(
                &[
                    &transpose_on(&pad(p.scales)?, t)?,
                    &transpose_on(&pad(biases)?, t)?,
                ],
                -1,
                t,
            )?,
            false,
            t,
        )?;
        mlx::transforms::eval(&[&weight, &pairs])?;
        Ok(Some(Self {
            weight,
            pairs,
            outputs,
            padded,
            inputs,
        }))
    }

    pub(crate) fn arrays(&self) -> [Array; 2] {
        [self.weight.clone(), self.pairs.clone()]
    }
}

pub(crate) fn kernel<'a>(
    slot: &'a OnceLock<MetalKernel>,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    source: &str,
) -> Result<&'a MetalKernel> {
    if slot.get().is_none() {
        let built = MetalKernel::builder(name)
            .inputs(inputs)
            .outputs(outputs)
            .header(HEADER)
            .source(source)
            .build()?;
        let _ = slot.set(built);
    }
    Ok(slot.get().unwrap())
}

/// Eight-row products of a pass over `rows`.
pub(crate) fn blocks(rows: i32) -> i32 {
    (rows + ROWS - 1) / ROWS
}

/// Rows of a BF16 activation the window kernels take, if they do.
pub(crate) fn rows_of(x: &Array, inputs: i32) -> Option<i32> {
    let shape = x.shape();
    let (&k, leading) = shape.as_slice().split_last()?;
    let rows: i32 = leading.iter().product();
    let most = super::product_stable_qmm::stable_rows().max(ROWS);
    (k == inputs && x.dtype() == Dtype::Bfloat16 && (1..=most).contains(&rows)).then_some(rows)
}

pub(crate) fn project_on(
    x: &Array,
    tiles: &WindowTiles,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    project_first_on(x, tiles, tiles.outputs, t)
}

/// [`project_on`] for the first `outputs` outputs alone, with their bits.
pub(crate) fn project_first_on(
    x: &Array,
    tiles: &WindowTiles,
    outputs: i32,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    anyhow::ensure!(
        outputs == tiles.outputs || (outputs > 0 && outputs < tiles.outputs && outputs % 32 == 0),
        "a window projection takes whole tiles"
    );
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let Some(rows) = rows_of(x, tiles.inputs) else {
        return Ok(None);
    };
    // Narrow outputs need more K slices to keep the GPU's cores streaming.
    let slices = match tiles.outputs {
        ..=4096 => 8.min(tiles.inputs / 64),
        _ => 2,
    };
    let mut shape = x.shape().as_slice().to_vec();
    *shape.last_mut().unwrap() = outputs;
    let mut out = kernel(
        &SLOT,
        "ironmlx_m5_window_project",
        &["x", "w", "sb"],
        &["y"],
        include_str!("m5_window_project.metal"),
    )?
    .dispatch_builder()
    .inputs(&[x, &tiles.weight, &tiles.pairs])
    .output_shapes(&[Shape::from(shape.as_slice())])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("M", rows)
    .template_int("N", tiles.padded)
    .template_int("NOUT", outputs)
    .template_int("K", tiles.inputs)
    .template_int("SK", slices)
    .grid((outputs + 31) / 32 * 32 * slices, blocks(rows), 1)
    .threadgroup(32 * slices, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(Some(out.take_at(0)?))
}
