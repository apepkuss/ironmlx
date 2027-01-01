//! Array helpers of the Muse Glimmer graph.
use anyhow::Result;
use mlx::ops::{indexing, shape};
use mlx::{Array, Dtype, StreamOrDevice};

pub(super) fn scalar(x: f32) -> Result<Array> {
    Ok((&[x][..], ()).try_into()?)
}

pub(super) fn slice(
    x: &Array,
    axis: usize,
    start: i32,
    end: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let mut lo = vec![0; x.ndim()];
    let mut hi = x.shape().as_slice().to_vec();
    lo[axis] = start;
    hi[axis] = end;
    Ok(indexing::slice_strided_on(
        x,
        lo.as_slice(),
        hi.as_slice(),
        vec![1; x.ndim()].as_slice(),
        target,
    )?)
}

pub(super) fn cat(xs: &[&Array], axis: i32, target: StreamOrDevice) -> Result<Array> {
    Ok(shape::concatenate_on(xs, axis, target)?)
}

pub(super) fn scale(x: &Array, factor: f32, target: StreamOrDevice) -> Result<Array> {
    Ok(x.try_mul_on(&scalar(factor)?, target)?)
}

/// Exact GELU, evaluated in fp32.
pub(super) fn gelu(x: &Array, target: StreamOrDevice) -> Result<Array> {
    let y = x.astype_on(Dtype::Float32, target)?;
    let factor = scale(&y, std::f32::consts::FRAC_1_SQRT_2, target)?
        .erf_on(target)?
        .try_add_on(&scalar(1.0)?, target)?;
    Ok(scale(&y.try_mul_on(&factor, target)?, 0.5, target)?.astype_on(x.dtype(), target)?)
}
