//! Fused vector norm, injection and rotary kernels on top of the shared
//! hybrid QSA math. Keep explicit stream targets and dtype transitions.
pub use crate::models::flash_core::math::*;
use crate::Result;
use mlx::{Array, Dtype, StreamOrDevice};

/// Qwen4's small resident windows use the same fp32 reduction tree in
/// one dispatch, including the fp32 gamma multiplication before rounding.
pub(super) fn vector_grouped_rms_on(
    x: &Array,
    norm: &GroupedRms,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let h = norm.group;
    let dims = x.shape();
    let groups = norm.width / h;
    if !matches!(h, 128 | 256 | 2048 | 8192)
        || x.dtype() != Dtype::Bfloat16
        || dims.as_slice().last() != Some(&norm.width)
        || (x.size() / norm.width as usize > 64 && !matches!(dims.as_slice(), [1, _, 8192]))
    {
        return grouped_residual_rms_on(x, norm, target);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_grouped_rms")
            .inputs(&["x", "gamma", "eps"])
            .outputs(&["y"])
            .ensure_row_contiguous(false)
            .source(include_str!("grouped_rms.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let epsilon = norm.eps.cast.reshape_on([1], target)?;
    let rows = i32::try_from(x.size() / h as usize)?;
    let threads = if h <= 512 { 32 } else { (h / 4).min(1024) };
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, &norm.gamma, &epsilon])
        .output_shapes(&[Shape::from(dims.as_slice())])
        .output_dtypes(&[x.dtype()])
        .template_int("H", h)
        .template_int("G", groups)
        .template_int("THREADS", threads)
        .grid(threads, rows, 1)
        .threadgroup(threads, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

pub(super) fn vector_inject_norm_on(
    x: &Array,
    branch: &Array,
    gate: &Array,
    norm: &GroupedRms,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_residual_norm")
            .inputs(&["residual", "branch", "gate", "gamma", "eps"])
            .outputs(&["written", "normalized"])
            .source(include_str!("residual_norm.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let eps = norm.eps.cast.reshape_on([1], target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, branch, gate, &norm.gamma, &eps])
        .output_shapes(&[Shape::from([1, seq, 8192]), Shape::from([1, seq, 8192])])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .grid(512, seq * 4, 1)
        .threadgroup(512, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// The residual update of [`vector_inject_norm_on`] alone, for any row count.
pub(super) fn vector_inject_on(
    x: &Array,
    branch: &Array,
    gate: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_residual_update")
            .inputs(&["residual", "branch", "gate"])
            .outputs(&["written"])
            .source(
                r#"
                uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4;
                auto x = *reinterpret_cast<const device bfloat4 *>(residual + row * 2048 + col);
                auto delta =
                    *reinterpret_cast<const device bfloat4 *>(branch + (row / 4) * 2048 + col);
                *reinterpret_cast<device bfloat4 *>(written + row * 2048 + col) =
                    bfloat4(x + bfloat4(delta * gate[row]));
            "#,
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, branch, gate])
        .output_shapes(&[Shape::from([1, seq, 8192])])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(512, seq * 4, 1)
        .threadgroup(512, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// Normalize a projected head, rotate its first 64 channels and transpose to BHSD.
pub(super) fn norm_rope_on(
    x: &Array,
    norm: &GroupedRms,
    rope: &crate::nn::Mrope,
    positions: &Array,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    pool_norm_rope_on(x, norm, rope, positions, 1, target)
}
pub(super) fn pool_norm_rope_on(
    x: &Array,
    norm: &GroupedRms,
    rope: &crate::nn::Mrope,
    positions: &Array,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let shape = x.shape();
    let &[1, raw_seq, heads, h @ (128 | 256)] = shape.as_slice() else {
        return Ok(None);
    };
    if !matches!(ratio, 1 | 4)
        || raw_seq % ratio != 0
        || !(1..=crate::nn::product_stable_qmm::stable_rows()).contains(&(raw_seq / ratio))
            && !crate::nn::product_stable_qmm::chunk_armed()
    {
        return Ok(None);
    }
    let seq = raw_seq / ratio;
    let Some((freq, [_, height, width])) = rope.interleaved_frequencies() else {
        return Ok(None);
    };
    if h != norm.width
        || norm.group != h
        || freq.shape().as_slice() != [32]
        || rope.head_dim() != h
        || *height > 11
        || *width > 10
        || x.dtype() != Dtype::Bfloat16
        || positions.shape().as_slice() != [3, 1, seq]
        || !matches!(
            positions.dtype(),
            Dtype::Uint32 | Dtype::Int32 | Dtype::Int64
        )
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_norm_rope")
            .inputs(&["x", "gamma", "eps", "pos", "freq"])
            .outputs(&["y"])
            .ensure_row_contiguous(false)
            .source(include_str!("qwen4_m5_norm_rope.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let eps = norm.eps.cast.reshape_on([1], target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, &norm.gamma, &eps, positions, freq])
        .output_shapes(&[Shape::from([1, heads, seq, h])])
        .output_dtypes(&[x.dtype()])
        .template_int("RATIO", ratio)
        .template_int("H", h)
        .template_int("HEIGHT", *height)
        .template_int("WIDTH", *width)
        .grid(32, heads, seq)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// Normalize all QSA query and key heads produced by the same short projection.
pub(super) fn qsa_rotary_on(
    inputs: [&Array; 3],
    norms: [&GroupedRms; 3],
    ropes: [&crate::nn::Mrope; 2],
    pos: &Array,
    t: StreamOrDevice,
) -> Result<Option<[Array; 3]>> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let [q, k, index] = inputs;
    let dims = q.shape();
    let &[1, seq, 16, 256] = dims.as_slice() else {
        return Ok(None);
    };
    if !(1..=crate::nn::product_stable_qmm::stable_rows()).contains(&seq)
        && !crate::nn::product_stable_qmm::chunk_armed()
    {
        return Ok(None);
    }
    if k.shape().as_slice() != [1, seq, 2, 256]
        || index.shape().as_slice() != [1, seq, 640]
        || pos.shape().as_slice() != [3, 1, seq]
        || inputs.iter().any(|a| a.dtype() != Dtype::Bfloat16)
        || !matches!(pos.dtype(), Dtype::Uint32 | Dtype::Int32 | Dtype::Int64)
    {
        return Ok(None);
    }
    let Some((f, [_, 11, 10])) = ropes[0].interleaved_frequencies() else {
        return Ok(None);
    };
    let Some((fi, [_, 11, 10])) = ropes[1].interleaved_frequencies() else {
        return Ok(None);
    };
    if f.size() != 32
        || fi.size() != 32
        || norms
            .iter()
            .zip([256, 256, 128])
            .any(|(n, d)| n.width != d || n.group != d)
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_rotary_qki")
            .inputs(&["q", "k", "ix", "gq", "gk", "gi", "eps", "pos", "fq", "fi"])
            .outputs(&["oq", "okey", "oi"])
            .ensure_row_contiguous(false)
            .source(include_str!("rotary_qki.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let eps = norms[0].eps.cast.reshape_on([1], t)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            q,
            k,
            index,
            &norms[0].gamma,
            &norms[1].gamma,
            &norms[2].gamma,
            &eps,
            pos,
            f,
            fi,
        ])
        .output_shapes(&[
            Shape::from([1, 16, seq, 256]),
            Shape::from([1, 2, seq, 256]),
            Shape::from([1, 4, seq, 128]),
        ])
        .output_dtypes(&[q.dtype(); 3])
        .grid(32, 22, seq)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some([out.take_at(0)?, out.take_at(0)?, out.take_at(0)?]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn m5_fused_rotary_preserves_grouped_norm_and_axis_positions() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        for (width, heads) in [(128, 4), (256, 16), (256, 2)] {
            let rope = crate::nn::Mrope::new_reference_power(
                width,
                10_000_000.,
                64. / width as f32,
                &[11, 11, 10],
                true,
            )?;
            let w = mlx::random::normal()
                .shape(&[width])
                .key(&mlx::random::key(155)?)
                .sample()?
                .astype(Dtype::Bfloat16)?;
            let norm = GroupedRms::new(&w, width, 1e-6)?;
            for seq in 1..=4 {
                let ids = (0..3 * (seq + 1))
                    .map(|v| 30720 + v * 17)
                    .collect::<Vec<_>>();
                let pos = Array::try_from((ids.as_slice(), [3, 1, seq + 1]))?.slice_on(
                    [0, 0, 1],
                    [3, 1, seq + 1],
                    t,
                )?;
                let x = mlx::random::normal()
                    .shape(&[1, seq, heads, width * 2])
                    .key(&mlx::random::key(seq as u64)?)
                    .sample()?
                    .astype(Dtype::Bfloat16)?
                    .slice_on([0, 0, 0, width], [1, seq, heads, 2 * width], t)?;
                let normalized =
                    grouped_residual_rms_on(&x, &norm, t)?.transpose_axes_on([0, 2, 1, 3], t)?;
                let (c, s) = rope.cos_sin(&pos)?;
                let (expected, _) = rope.apply(&normalized, &normalized, &c, &s)?;
                let actual = norm_rope_on(&x, &norm, &rope, &pos, t)?.unwrap();
                assert!(
                    actual
                        .not_equal(&expected)?
                        .astype(Dtype::Int32)?
                        .reshape([-1])?
                        .to_vec::<i32>()?
                        .into_iter()
                        .all(|v| v == 0),
                    "width {width} heads {heads} sequence {seq}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn m5_gated_recurrent_norm_matches_mlx() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let target = StreamOrDevice::Default;
        let rand = |shape: &[i32], seed| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?
                .astype(Dtype::Bfloat16)?)
        };
        for seq in 1..=4 {
            for seed in 0..8 {
                let x = rand(&[1, seq, 32, 128], seed)?;
                let gate = rand(&[1, seq, 32, 256], seed + 1)?.slice_on(
                    [0, 0, 0, 128],
                    [1, seq, 32, 256],
                    target,
                )?;
                let w = rand(&[128], 125)?;
                let expected = sigmoid_gated_rms_on(&x, &gate, &w, 1e-6, target)?;
                let _scope = crate::nn::product_stable_qmm::q1_batch_scope();
                let actual = sigmoid_gated_rms_on(&x, &gate, &w, 1e-6, target)?;
                let diff = actual
                    .not_equal(&expected)?
                    .astype(Dtype::Int32)?
                    .reshape([-1])?
                    .to_vec::<i32>()?
                    .into_iter()
                    .sum::<i32>();
                assert_eq!(diff, 0, "length={seq} seed={seed}");
            }
        }
        Ok(())
    }

    #[test]
    fn m5_grouped_norm_matches_strided_query_and_pooled_index() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let target = StreamOrDevice::Default;
        for (width, heads, groups) in [
            (128, 4, 1),
            (256, 16, 1),
            (256, 2, 1),
            (128, 1, 1),
            (2048, 1, 4),
        ] {
            let weight = mlx::random::normal()
                .shape(&[width * groups])
                .key(&mlx::random::key(123)?)
                .sample()?
                .astype(Dtype::Bfloat16)?;
            let norm = GroupedRms::new(&weight, width, 1e-6)?;
            for seq in [1, 2, 3, 4] {
                for seed in 0..16 {
                    let end = width * groups;
                    let x = mlx::random::normal()
                        .shape(&[1, seq, heads, end * 2])
                        .key(&mlx::random::key(seed)?)
                        .sample()?
                        .astype(Dtype::Bfloat16)?
                        .slice_on([0, 0, 0, 0], [1, seq, heads, end], target)?;
                    let y = vector_grouped_rms_on(&x, &norm, target)?;
                    let expected = grouped_residual_rms_on(&x, &norm, target)?;
                    let diffs = y
                        .not_equal(&expected)?
                        .reshape([-1])?
                        .astype(Dtype::Int32)?
                        .to_vec::<i32>()?
                        .into_iter()
                        .sum::<i32>();
                    assert_eq!(
                        diffs, 0,
                        "width={width} heads={heads} seq={seq} seed={seed}"
                    );
                }
            }
        }
        Ok(())
    }

    fn noise(shape: &[i32], seed: u64, scale: f32) -> Result<Array> {
        let t = StreamOrDevice::Default;
        let a = mlx::random::normal()
            .shape(shape)
            .key(&mlx::random::key(seed)?)
            .sample()?;
        Ok(
            mlx::ops::binary::multiply_on(&a, &scalar(scale, &a, t)?, t)?
                .astype(Dtype::Bfloat16)?,
        )
    }

    fn differing(a: &Array, b: &Array) -> Result<usize> {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.dtype(), b.dtype());
        let x = a.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
        let y = b.astype(Dtype::Float32)?.reshape([-1])?.to_vec::<f32>()?;
        Ok(x.iter()
            .zip(&y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn chunk_residual_kernels_match_the_op_chain() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let norm = GroupedRms::new(&noise(&[8192], 1, 0.05)?, 2048, 1e-6)?;
        for (seq, seed) in [(5, 10), (37, 20), (2048, 30)] {
            let residual = noise(&[1, seq, 8192], seed, 3.0)?;
            let branch = noise(&[1, seq, 2048], seed + 1, 1.0)?;
            let gate = noise(&[1, seq, 4], seed + 2, 1.0)?;
            let updated = hc_inject_on(&residual, &branch, &gate, t)?;
            let normed = vector_grouped_rms_on(&updated, &norm, t)?;
            let alone = vector_inject_on(&residual, &branch, &gate, t)?;
            let (written, fused) = vector_inject_norm_on(&residual, &branch, &gate, &norm, t)?;
            assert_eq!(differing(&updated, &alone)?, 0, "update, {seq} rows");
            assert_eq!(
                differing(&updated, &written)?,
                0,
                "fused update, {seq} rows"
            );
            assert_eq!(differing(&normed, &fused)?, 0, "fused norm, {seq} rows");
        }
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn chunk_gated_norm_matches_the_op_chain() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let weight = noise(&[128], 1, 1.0)?;
        for (seq, seed) in [(5, 10), (37, 20), (2048, 30)] {
            let y = noise(&[1, seq, 32, 128], seed, 2.0)?;
            let z = noise(&[1, seq, 32, 128], seed + 1, 2.0)?;
            let chain = sigmoid_gated_rms_impl(&y, &z, &weight, 1e-6, t, false)?;
            let kernel = sigmoid_gated_rms_impl(&y, &z, &weight, 1e-6, t, true)?;
            assert_eq!(differing(&chain, &kernel)?, 0, "{seq} rows");
        }
        Ok(())
    }
}
