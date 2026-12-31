//! Scoped routing for product-stable affine quantized projections.
//!
//! Qwen MTP uses this for its complete draft head and draft-logit projection.
//! The upstream-MLX compatibility bridge preserves the single-row product
//! shape by dispatching rows separately; qualified native kernels may fuse
//! them after proving equivalent arithmetic.

use std::cell::Cell;

use mlx::{Array, StreamOrDevice};

use crate::Result;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static AFFINE8_WIDE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

pub(crate) struct Scope;

impl Drop for Scope {
    fn drop(&mut self) {
        DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

pub(crate) fn scope() -> Scope {
    DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    Scope
}

pub(crate) fn is_armed() -> bool {
    DEPTH.with(|depth| depth.get() > 0)
}

pub(crate) struct Affine8WideScope {
    _product_stable: Scope,
}

impl Drop for Affine8WideScope {
    fn drop(&mut self) {
        AFFINE8_WIDE_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

pub(crate) fn affine8_wide_scope() -> Affine8WideScope {
    AFFINE8_WIDE_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    Affine8WideScope {
        _product_stable: scope(),
    }
}

pub(crate) fn affine8_wide_is_armed() -> bool {
    AFFINE8_WIDE_DEPTH.with(|depth| depth.get() > 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_on(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: Option<&Array>,
    transpose: bool,
    group_size: i32,
    bits: i32,
    mode: &str,
    target: StreamOrDevice,
) -> Result<Array> {
    if bits == 8 && affine8_wide_is_armed() {
        Ok(
            mlx::quantization::quantized_matmul_product_stable_affine8_wide_on(
                x,
                weight,
                scales,
                biases,
                transpose,
                Some(group_size),
                Some(bits),
                mode,
                target,
            )?,
        )
    } else if let Some(max_nv) = wide_rows(x, weight, biases, transpose, group_size, bits, mode) {
        Ok(mlx::quantization::qmv_fast_wide_on(
            x,
            weight,
            scales,
            biases.expect("checked"),
            max_nv,
            target,
        )?)
    } else {
        Ok(mlx::quantization::quantized_matmul_product_stable_on(
            x,
            weight,
            scales,
            biases,
            transpose,
            Some(group_size),
            Some(bits),
            mode,
            target,
        )?)
    }
}

/// Most rows per threadgroup of MLX's product-stable `qmv_fast_wide` kernel
/// for the operands MLX would send to it, under `moe_fast_path` (MLX itself
/// uses two).
fn wide_rows(
    x: &Array,
    weight: &Array,
    biases: Option<&Array>,
    transpose: bool,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Option<i32> {
    if !super::moe_fast_path::is_armed() {
        return None;
    }
    let k = *x.shape().as_slice().last()?;
    if k <= 0 {
        return None;
    }
    let w = weight.shape();
    let rows = x.size() / usize::try_from(k).ok()?;
    (bits == 4
        && group_size == 64
        && mode == "affine"
        && transpose
        && rows > 2
        && x.dtype() == mlx::Dtype::Bfloat16
        && biases.is_some_and(|b| b.dtype() == mlx::Dtype::Bfloat16)
        && w.as_slice().len() == 2
        && w.as_slice()[1] * 8 == k
        && k % 512 == 0
        && w.as_slice()[0] % 8 == 0)
        .then_some(5)
}

thread_local! {
    static Q1_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) struct Q1BatchScope(bool);
impl Drop for Q1BatchScope {
    fn drop(&mut self) {
        Q1_BATCH.set(self.0);
    }
}

pub(crate) fn q1_batch_scope() -> Q1BatchScope {
    Q1BatchScope(Q1_BATCH.replace(true))
}
pub(crate) fn q1_batch_armed() -> bool {
    Q1_BATCH.get()
}

thread_local! {
    static WINDOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// An eight-row verification window: projections with window tiles run
/// on the tensor units, and the position-stable kernels take eight rows.
pub(crate) struct WindowScope(bool);
impl Drop for WindowScope {
    fn drop(&mut self) {
        WINDOW.set(self.0);
    }
}
pub(crate) fn window_scope() -> WindowScope {
    WindowScope(WINDOW.replace(true))
}
pub(crate) fn window_armed() -> bool {
    WINDOW.get()
}

thread_local! {
    static SHARED: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// A window scope's pass over several requests' rows: the kernels whose rows
/// are independent take that many, each with its own bits.
pub(crate) struct SharedScope(i32);
impl Drop for SharedScope {
    fn drop(&mut self) {
        SHARED.set(self.0);
    }
}
pub(crate) fn shared_scope() -> SharedScope {
    SharedScope(SHARED.replace(4 * super::m5_window::ROWS))
}
/// Four requests' proposal blocks.
pub(crate) fn proposals_scope() -> SharedScope {
    SharedScope(SHARED.replace(4 * super::m5_window::ROWS))
}
thread_local! {
    static CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A prefill chunk of a window profile: the decode-sized fused kernels
/// whose rows are independent take it whole.
pub(crate) struct ChunkScope(bool);
impl Drop for ChunkScope {
    fn drop(&mut self) {
        CHUNK.set(self.0);
    }
}
pub(crate) fn chunk_scope() -> ChunkScope {
    ChunkScope(CHUNK.replace(true))
}
pub(crate) fn chunk_armed() -> bool {
    CHUNK.get()
}

/// Most rows a position-stable pass takes in the current scope.
pub(crate) fn stable_rows() -> i32 {
    if window_armed() {
        SHARED.get().max(super::m5_window::ROWS)
    } else {
        4
    }
}

/// Use the upstream batched QMV with M=1 for every logical position.
/// Its weight batch strides are zero. This keeps the single-token reduction
/// and encodes the whole verification window in one GPU dispatch.
pub(crate) fn q1_batch_on(
    x: &Array,
    p: super::linear::QuantizedLinearParts<'_>,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    if p.mode != crate::core::weights::QuantMode::Affine || p.weight.ndim() != 2 {
        return Ok(None);
    }
    if let Some(y) = crate::models::qwen4_moe::qwen4_m5::wide_qmv_on(x, &p, target)? {
        return Ok(Some(y));
    }
    let shape = x.shape();
    let dims = shape.as_slice();
    let Some((&k, batch)) = dims.split_last() else {
        return Ok(None);
    };
    let rows: i32 = batch.iter().product();
    if !(2..=stable_rows()).contains(&rows) {
        return Ok(None);
    }
    let x = x.reshape_on([rows, 1, k], target)?;
    let expand = |a: &Array| mlx::ops::shape::expand_dims_on(a, 0, target);
    let y = mlx::quantization::quantized_matmul_on(
        &x,
        &expand(p.weight)?,
        &expand(p.scales)?,
        p.biases.map(expand).transpose()?.as_ref(),
        true,
        Some(p.group_size),
        Some(p.bits),
        "affine",
        target,
    )?;
    let mut out_shape = dims.to_vec();
    *out_shape.last_mut().unwrap() = p.weight.shape().as_slice()[0];
    let y = y.reshape_on(out_shape.as_slice(), target)?;
    Ok(Some(if let Some(bias) = p.bias {
        mlx::ops::binary::add_on(&y, bias, target)?
    } else {
        y
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn wide_rows_declines_zero_width_inputs() {
        let _armed = super::super::moe_fast_path::scope();
        let x = Array::zeros(&[3, 0][..], mlx::Dtype::Bfloat16).unwrap();
        let w = Array::zeros(&[32, 0][..], mlx::Dtype::Uint32).unwrap();
        let b = Array::zeros(&[32, 8][..], mlx::Dtype::Bfloat16).unwrap();
        assert_eq!(wide_rows(&x, &w, Some(&b), true, 64, 4, "affine"), None);
        let x = Array::zeros(&[3, 512][..], mlx::Dtype::Bfloat16).unwrap();
        let w = Array::zeros(&[32, 64][..], mlx::Dtype::Uint32).unwrap();
        assert_eq!(wide_rows(&x, &w, Some(&b), true, 64, 4, "affine"), Some(5));
    }

    #[test]
    fn scope_restores_nested_thread_local_state() {
        assert!(!is_armed());
        {
            let _outer = scope();
            let _inner = scope();
            assert!(is_armed());
        }
        assert!(!is_armed());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn wider_row_groups_keep_every_product_stable_affine4_bit() {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib")).unwrap();
        }
        let key = mlx::random::key(5).unwrap();
        let normal = |shape: &[i32], scale: f64| {
            let a = mlx::random::normal()
                .shape(shape)
                .dtype(mlx::Dtype::Float32)
                .scale(scale)
                .key(&key)
                .sample()
                .unwrap();
            mlx::ops::cast::astype(&a, mlx::Dtype::Bfloat16).unwrap()
        };
        let bits = |a: &Array| -> Vec<u32> {
            mlx::ops::cast::astype(a, mlx::Dtype::Float32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        for (n, k) in [(1024, 2048), (520, 512)] {
            let q = mlx::quantization::quantize(
                &normal(&[n, k], 0.05),
                Some(64),
                Some(4),
                "affine",
                None,
            )
            .unwrap();
            for rows in 1..=8 {
                let x = normal(&[1, rows, k], 2.0);
                let run = || {
                    forward_on(
                        &x,
                        &q[0],
                        &q[1],
                        Some(&q[2]),
                        true,
                        64,
                        4,
                        "affine",
                        StreamOrDevice::default(),
                    )
                    .unwrap()
                };
                let mlx_bits = bits(&run());
                let _fast = super::super::moe_fast_path::scope();
                assert_eq!(bits(&run()), mlx_bits, "N={n} K={k} rows={rows}");
            }
        }
    }

    #[test]
    fn affine8_wide_scope_arms_product_stable_and_restores_state() {
        assert!(!is_armed());
        assert!(!affine8_wide_is_armed());
        {
            let _wide = affine8_wide_scope();
            assert!(is_armed());
            assert!(affine8_wide_is_armed());
        }
        assert!(!is_armed());
        assert!(!affine8_wide_is_armed());
    }
}
