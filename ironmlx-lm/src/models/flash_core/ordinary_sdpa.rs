//! Single-query sparse attention over an immutable KV prefix and its growing
//! tail, reading only the selected pages and gated by the output gate. Its
//! arithmetic is MLX's two-pass vector decode under the page mask, so the
//! result equals the masked native attention bit for bit.
use crate::models::flash_core::math::ActivationTable;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    q: &Array,
    gate: &Array,
    prefix: &(Array, Array),
    tail: (&Array, &Array),
    selected: &Array,
    flags: Option<&Array>,
    logical: i32,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let blocks = super::indexed_sdpa::blocks(logical as usize)? as i32;
    let map = match flags {
        Some(flags) => flags.clone(),
        None => pack_pages(selected, logical, ratio, blocks, target)?,
    };
    let heads = q.shape().as_slice()[1];
    let kv = prefix.0.shape().as_slice()[1];
    let d = q.shape().as_slice()[3];

    let n = Array::try_from((&[logical][..], [1]))?;
    let (k, v) = prefix;
    let (tk, tv) = tail;
    let packed = Array::try_from((
        &[k.shape().as_slice()[2], tk.shape().as_slice()[2]][..],
        [2],
    ))?;
    let scale = Array::try_from((&[(d as f32).powf(-0.5)][..], [1]))?;
    static FIRST: OnceLock<MetalKernel> = OnceLock::new();
    if FIRST.get().is_none() {
        let f = MetalKernel::builder("ironmlx_qsa_sparse_partials")
            .inputs(&[
                "queries",
                "keys",
                "values",
                "tail_keys",
                "tail_values",
                "page_map",
                "n_keys",
                "packed_size",
                "scale",
            ])
            .outputs(&["partials", "sums", "maxs"])
            .source(include_str!("ordinary_attention.metal"))
            .build()?;
        let _ = FIRST.set(f);
    }
    let q = q.contiguous_on(false, target)?;
    let mut partials = FIRST
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&q, k, v, tk, tv, &map, &n, &packed, &scale])
        .output_shapes(&[
            Shape::from([heads, blocks, d]),
            Shape::from([heads, blocks]),
            Shape::from([heads, blocks]),
        ])
        .output_dtypes(&[q.dtype(), Dtype::Float32, Dtype::Float32])
        .template_dtype("T", q.dtype())
        .template_int("D", d)
        .template_int("GQA", heads / kv)
        .template_int("BLOCKS", blocks)
        .template_int("RATIO", ratio)
        .grid(128 * heads, 1, blocks / 4)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    let part = partials.take_at(0)?;
    let sums = partials.take_at(0)?;
    let maxs = partials.take_at(0)?;
    static REDUCE: OnceLock<MetalKernel> = OnceLock::new();
    if REDUCE.get().is_none() {
        let f = MetalKernel::builder("ironmlx_qsa_sparse_reduce_gate")
            .inputs(&["partials", "sums", "maxs", "gate", "sig"])
            .outputs(&["out"])
            .ensure_row_contiguous(false)
            .source(include_str!("ordinary_attention_reduce.metal"))
            .build()?;
        let _ = REDUCE.set(f);
    }
    let sig = super::math::activation_table(ActivationTable::Bf16Sigmoid, target)?;
    Ok(REDUCE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&part, &sums, &maxs, gate, &sig])
        .output_shapes(&[Shape::from([1, heads, 1, d])])
        .output_dtypes(&[q.dtype()])
        .template_int("B", blocks)
        .grid(1024, heads, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?
        .take_at(0)?)
}

fn pack_pages(
    selected: &Array,
    logical: i32,
    ratio: i32,
    blocks: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let classes = blocks / ratio;
    let words = (logical - 1) / (blocks * 32) + 1;
    static PACK: OnceLock<MetalKernel> = OnceLock::new();
    if PACK.get().is_none() {
        let f = MetalKernel::builder("ironmlx_qsa_page_bits")
            .inputs(&["ids", "sizes"])
            .outputs(&["bits"])
            .source(include_str!("ordinary_page_bits.metal"))
            .build()?;
        let _ = PACK.set(f);
    }
    let sizes = Array::try_from((&[logical, words, classes][..], [3]))?;
    Ok(PACK
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[selected, &sizes])
        .output_shapes(&[Shape::from([words * classes])])
        .output_dtypes(&[Dtype::Uint32])
        .template_int("CAP", ((words * classes + 255) / 256) * 256)
        .template_int("RATIO", ratio)
        .grid(256, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?
        .take_at(0)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Apple GPU"]
    fn sparse_decode_gate_matches_native_across_a_split_page() -> Result<()> {
        // Qwen4 MoE (16) and Qwen3.8 Flash-Next (24) query heads.
        for heads in [16, 24] {
            sparse_decode_case(heads)?;
        }
        Ok(())
    }

    fn sparse_decode_case(heads: i32) -> Result<()> {
        let t = StreamOrDevice::Default;
        let logical = 8195;
        let boundary = 8179;
        let series =
            mlx::ops::constructors::arange(0., (2 * logical * 256) as f64, 1., Dtype::Float32)?
                .reshape([1, 2, logical, 256])?;
        let k = series.sin()?.astype(Dtype::Bfloat16)?;
        let v = series.cos()?.astype(Dtype::Bfloat16)?;
        let seq = mlx::ops::constructors::arange(0., f64::from(heads * 256), 1., Dtype::Float32)?
            .reshape([1, heads, 1, 256])?;
        let q = seq.cos()?.astype(Dtype::Bfloat16)?;
        let g = seq.sin()?.astype(Dtype::Bfloat16)?;
        let pages: Vec<i32> = (0..logical / 4).filter(|&p| p % 4 == 2).take(512).collect();
        let mask: Vec<bool> = (0..logical)
            .map(|p| p / 4 == logical / 4 || pages.binary_search(&(p / 4)).is_ok())
            .collect();
        let mask = Array::try_from((mask.as_slice(), [1, 1, 1, logical]))?;
        let native =
            mlx::fast::scaled_dot_product_attention(&q, &k, &v, 1. / 16., "", Some(&mask), None)?;
        let expected = &native * &g.sigmoid()?;
        let split = |x: &Array| -> Result<(Array, Array)> {
            Ok((
                x.slice([0, 0, 0, 0], [1, 2, boundary, 256])?
                    .contiguous_on(false, t)?,
                x.slice([0, 0, boundary, 0], [1, 2, logical, 256])?
                    .contiguous_on(false, t)?,
            ))
        };
        let (pk, tk) = split(&k)?;
        let (pv, tv) = split(&v)?;
        let ids = Array::try_from((pages.as_slice(), [1, 1, pages.len() as i32]))?;
        let got = decode(
            &q,
            &g.reshape([1, 1, heads, 256])?,
            &(pk, pv),
            (&tk, &tv),
            &ids,
            None,
            logical,
            4,
            t,
        )?;
        assert_eq!(
            got.to_vec::<half::bf16>()?,
            expected.to_vec::<half::bf16>()?,
            "{heads} heads"
        );
        Ok(())
    }
}
