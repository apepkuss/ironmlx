//! Attention of one proposal block on the M5 tensor units: keys and values
//! are read in place over spans of 64 keys, where MLX's masked route forms
//! the whole score matrix first. Only draft proposals depend on it.
use crate::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

const SPAN: i32 = 64;

/// `softmax(q k^T scale + mask) v` for `q` `[1, 16, L <= 8, 128]`, `k` and `v`
/// `[1, 2, T, 128]` and an additive `mask` `[1, 1, L, T]`, all BF16. `None`
/// for other layouts.
pub(super) fn attend_on(
    q: &Array,
    k: &Array,
    v: &Array,
    mask: &Array,
    scale: f32,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    static SPANS: OnceLock<MetalKernel> = OnceLock::new();
    static JOIN: OnceLock<MetalKernel> = OnceLock::new();
    let &[1, 16, rows @ 1..=8, 128] = q.shape().as_slice() else {
        return Ok(None);
    };
    let &[1, 2, keys, 128] = k.shape().as_slice() else {
        return Ok(None);
    };
    if keys < 1
        || v.shape() != k.shape()
        || mask.shape().as_slice() != [1, 1, rows, keys]
        || [q, k, v, mask].iter().any(|a| a.dtype() != Dtype::Bfloat16)
    {
        return Ok(None);
    }
    if SPANS.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_block_attention")
            .inputs(&["q", "k", "v", "mask", "scale"])
            .outputs(&["partials", "sums", "tops"])
            .ensure_row_contiguous(false)
            .header(
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                 using namespace mpp::tensor_ops;\n",
            )
            .source(include_str!("block_attention.metal"))
            .build()?;
        let _ = SPANS.set(built);
    }
    if JOIN.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_block_attention_join")
            .inputs(&["partials", "sums", "tops"])
            .outputs(&["out"])
            .source(include_str!("block_attention_join.metal"))
            .build()?;
        let _ = JOIN.set(built);
    }
    let spans = (keys + SPAN - 1) / SPAN;
    let cells = 4 * spans * 32;
    let mut out = SPANS
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            &mlx::ops::shape::contiguous_on(q, false, t)?,
            k,
            v,
            &mlx::ops::shape::contiguous_on(mask, false, t)?,
            &Array::try_from((&[scale][..], [1]))?,
        ])
        .output_shapes(&[
            Shape::from([cells, 128]),
            Shape::from([cells]),
            Shape::from([cells]),
        ])
        .output_dtypes(&[Dtype::Float32; 3])
        .template_int("L", rows)
        .grid(32, 4, spans)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?;
    let (partials, sums, tops) = (out.take_at(0)?, out.take_at(0)?, out.take_at(0)?);
    let mut out = JOIN
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&partials, &sums, &tops])
        .output_shapes(&[Shape::from([1, 16, rows, 128])])
        .output_dtypes(&[Dtype::Bfloat16])
        .template_int("L", rows)
        .grid(32, 16 * rows, 1)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn spans_match_mlx_attention_under_causal_and_hidden_keys() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        let noise = |shape: &[i32], seed| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?
                .astype(Dtype::Bfloat16)?)
        };
        for (rows, keys) in [(8, 2055), (8, 100), (5, 700), (2, 37)] {
            let q = noise(&[1, 16, rows, 128], 1)?;
            // A window inside a larger buffer, as the draft cache hands over.
            let cut = |seed| -> Result<Array> {
                Ok(noise(&[1, 2, keys + 20, 128], seed)?
                    .slice(&[0, 0, 7, 0][..], &[1, 2, keys + 7, 128][..])?)
            };
            let (k, v) = (cut(2)?, cut(3)?);
            let mask: Vec<f32> = (0..rows)
                .flat_map(|r| {
                    (0..keys).map(move |key| {
                        if key > keys - rows + r || (9..12).contains(&key) {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let mask =
                Array::try_from((mask.as_slice(), [1, 1, rows, keys]))?.astype(Dtype::Bfloat16)?;
            let scale = 128f32.sqrt().recip();
            let expected = mlx::fast::scaled_dot_product_attention_on(
                &q,
                &k,
                &v,
                scale,
                "",
                Some(&mask),
                None,
                t,
            )?;
            let actual = attend_on(&q, &k, &v, &mask, scale, t)?.unwrap();
            let gap = (&actual.astype(Dtype::Float32)? - &expected.astype(Dtype::Float32)?)
                .abs()?
                .max(&[0, 1, 2, 3][..], false)?
                .item::<f32>()?;
            assert!(gap < 0.01, "rows {rows} keys {keys}: {gap}");
        }
        Ok(())
    }
}
