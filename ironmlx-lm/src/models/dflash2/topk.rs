//! Experimental exact BF16 top-k; no vocabulary restriction or logit rounding.
use crate::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

pub(super) fn candidates(logits: &Array, k: i32, target: StreamOrDevice) -> Result<Option<Array>> {
    if !ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DFLASH2_RADIX_TOPK)
        || logits.dtype() != Dtype::Bfloat16
        || !(1..=64).contains(&k)
    {
        return Ok(None);
    }
    let shape = logits.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(dims.len() == 3 && dims[2] >= k, "invalid top-k shape");
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        MetalKernel::builder("ironmlx_dflash2_radix_topk_v1")
            .inputs(&["X", "dims"])
            .outputs(&["IDX"])
            .header("\n[[max_total_threads_per_threadgroup(1024)]]\n")
            .source(include_str!("topk.metal"))
            .build()
            .expect("build radix topk")
    });
    let x = mlx::ops::shape::contiguous_on(logits, false, target)?;
    let meta: Array = (&[dims[2], k][..], &[2][..]).try_into()?;
    Ok(Some(
        kernel
            .dispatch_builder()
            .inputs(&[&x, &meta])
            .output_shapes(&[Shape::from(&[dims[0], dims[1], k][..])])
            .output_dtypes(&[Dtype::Uint32])
            .grid(dims[0] * dims[1] * 1024, 1, 1)
            .threadgroup(1024, 1, 1)
            .stream(target)
            .dispatch()?
            .take_at(0)?,
    ))
}

/// The `k` largest BF16 or fp32 logits of each row by block maxima, in two small
/// passes instead of sorting the vocabulary. Largest first; the lower index
/// of equal logits first. `None` for layouts it does not take. The kernels read
/// the width at run time: a draft vocabulary grows with the request's tokens,
/// and a variant per width would compile in the middle of its windows.
pub(super) fn block_candidates(
    logits: &Array,
    k: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    const BLOCK: i32 = 64;
    let [batch, length, width] = *logits.shape().as_slice() else {
        return Ok(None);
    };
    let blocks = (width + BLOCK - 1) / BLOCK;
    let dtype = logits.dtype();
    if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float32) || !(1..=96).contains(&k) || blocks < k {
        return Ok(None);
    }
    let rows = batch * length;
    static MAXIMA: OnceLock<MetalKernel> = OnceLock::new();
    static SELECT: OnceLock<MetalKernel> = OnceLock::new();
    if MAXIMA.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_block_maxima")
            .inputs(&["x"])
            .outputs(&["maxima"])
            .source(
                r#"
                const uint N = x_shape[2], BLOCKS = (N + B - 1) / B;
                const uint block = thread_position_in_grid.x / 32, row = thread_position_in_grid.y;
                const uint lane = thread_index_in_simdgroup;
                float best = -INFINITY;
                for (uint i = block * B + lane; i < min(N, (block + 1) * B); i += 32)
                  best = max(best, float(x[row * N + i]));
                best = simd_max(best);
                if (lane == 0)
                  maxima[row * BLOCKS + block] = T(best);
                "#,
            )
            .build()?;
        let _ = MAXIMA.set(built);
    }
    if SELECT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_block_topk")
            .inputs(&["x", "maxima"])
            .outputs(&["ids"])
            .source(include_str!("block_topk.metal"))
            .build()?;
        let _ = SELECT.set(built);
    }
    let maxima = MAXIMA
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[logits])
        .output_shapes(&[Shape::from([rows, blocks])])
        .output_dtypes(&[dtype])
        .template_dtype("T", dtype)
        .template_int("B", BLOCK)
        .grid(32 * blocks, rows, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?
        .take_at(0)?;
    Ok(Some(
        SELECT
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[logits, &maxima])
            .output_shapes(&[Shape::from([batch, length, k])])
            .output_dtypes(&[Dtype::Uint32])
            .template_dtype("T", dtype)
            .template_int("B", BLOCK)
            .template_int("K", k)
            .grid(256 * rows, 1, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?
            .take_at(0)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn radix_topk_handles_rows_ties_and_full_vocab() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        std::env::set_var("IRONMLX_EXPERIMENTAL_DFLASH2_RADIX_TOPK", "1");
        for n in [257, 8193, 248320] {
            let mut values = Vec::new();
            for row in 0..3 {
                for i in 0..n {
                    values.push(match row {
                        0 => 1.0,
                        1 => (i % 113) as f32 * 0.03 - 1.5,
                        _ => ((i * 7919) % 65521) as f32 * 0.0001 - 2.0,
                    });
                }
            }
            let x: Array = (values.as_slice(), &[1, 3, n][..]).try_into()?;
            let x = mlx::ops::cast::astype(&x, Dtype::Bfloat16)?;
            let reference = mlx::ops::cast::astype(&x, Dtype::Float32)?.to_vec::<f32>()?;
            for k in [1, 16, 64, 96] {
                let blocks = block_candidates(&x, k, ().into())?;
                // The radix pass takes at most 64.
                let actual = match (candidates(&x, k, ().into())?, &blocks) {
                    (Some(ids), _) => ids.to_vec::<u32>()?,
                    (None, Some(ids)) if k > 64 => ids.to_vec::<u32>()?,
                    (None, None) if k > 64 && n < k * 64 => continue,
                    _ => panic!("no top-k N={n} K={k}"),
                };
                if let Some(blocks) = blocks {
                    assert_eq!(blocks.to_vec::<u32>()?, actual, "block top-k N={n} K={k}");
                    let wide = mlx::ops::cast::astype(&x, Dtype::Float32)?;
                    let wide = block_candidates(&wide, k, ().into())?.expect("fp32 layout");
                    assert_eq!(wide.to_vec::<u32>()?, actual, "fp32 top-k N={n} K={k}");
                }
                for row in 0..3_usize {
                    let values = &reference[row * n as usize..(row + 1) * n as usize];
                    let mut order = (0..n as u32).collect::<Vec<_>>();
                    order.sort_by(|&a, &b| {
                        values[b as usize]
                            .total_cmp(&values[a as usize])
                            .then(a.cmp(&b))
                    });
                    assert_eq!(
                        &actual[row * k as usize..(row + 1) * k as usize],
                        &order[..k as usize],
                        "N={n} K={k} row={row}"
                    );
                }
            }
        }
        std::env::remove_var("IRONMLX_EXPERIMENTAL_DFLASH2_RADIX_TOPK");
        Ok(())
    }
}
