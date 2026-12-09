//! Index block scores and page selection of the QSA indexer: four 128-wide
//! heads over pooled keys, shared by the models that use it.
use anyhow::Result;

pub(crate) fn compute(
    query: &mlx::Array,
    keys: &mlx::Array,
    tail: Option<&mlx::Array>,
    target: mlx::StreamOrDevice,
) -> Result<Option<mlx::Array>> {
    use std::sync::OnceLock;
    let shape = query.shape();
    let &[1, 4, seq @ 1..=4, 128] = shape.as_slice() else {
        return Ok(None);
    };
    let shape = keys.shape();
    let &[1, 1, blocks, 128] = shape.as_slice() else {
        return Ok(None);
    };
    let prefix_blocks = blocks;
    let (tail, extra) = match tail {
        Some(a) if matches!(a.shape().as_slice(), [1, 1, _, 128]) && a.dtype() == keys.dtype() => {
            (a, a.shape().as_slice()[2])
        }
        Some(_) => return Ok(None),
        None => (keys, 0),
    };
    let blocks = prefix_blocks + extra;
    if mlx::metal::tf32_enabled()
        || query.dtype() != mlx::Dtype::Bfloat16
        || keys.dtype() != mlx::Dtype::Bfloat16
    {
        return Ok(None);
    }
    static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_index_scores")
            .inputs(&["query", "keys", "tail", "scale"])
            .outputs(&["scores"])
            .ensure_row_contiguous(false)
            .header("#include <metal_simdgroup_matrix>\n")
            .source(include_str!("index_scores.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let scale = mlx::Array::try_from((&[128f32.sqrt()][..], [1]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[query, keys, tail, &scale])
        .output_shapes(&[mlx::Shape::from([1, seq, blocks])])
        .output_dtypes(&[mlx::Dtype::Float32])
        .template_int("HAS_TAIL", i32::from(extra > 0))
        .grid(32 * ((blocks + 7) / 8), (seq + 1) / 2, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// Whether M5 prefill scores index blocks on the tensor units;
/// `IRONMLX_QSA_INDEX_PREFILL=matmul` keeps MLX's FP32 matmul.
pub(crate) fn tensor_prefill() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("IRONMLX_QSA_INDEX_PREFILL").map_or(true, |m| m != "matmul"))
}

/// Prefill block scores `[1, seq, blocks]` of an index query `[1, 4, seq,
/// 128]` against pooled keys `[1, 1, blocks, 128]` on the M5 tensor units,
/// the ReLU and head sum fused. Its dot products round in another order than
/// MLX's FP32 matmul.
pub(crate) fn prefill_on(
    query: &mlx::Array,
    keys: &mlx::Array,
    target: mlx::StreamOrDevice,
) -> Result<Option<mlx::Array>> {
    use std::sync::OnceLock;
    const TILES: i32 = 8;
    let shape = query.shape();
    let &[1, 4, seq, 128] = shape.as_slice() else {
        return Ok(None);
    };
    let shape = keys.shape();
    let &[1, 1, blocks, 128] = shape.as_slice() else {
        return Ok(None);
    };
    if seq <= 4 || query.dtype() != mlx::Dtype::Bfloat16 || keys.dtype() != mlx::Dtype::Bfloat16 {
        return Ok(None);
    }
    static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_index_scores_prefill")
            .inputs(&["query", "keys", "scale", "dims"])
            .outputs(&["scores"])
            .header(
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                 using namespace mpp::tensor_ops;\n",
            )
            .source(include_str!("index_scores_prefill.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let padded = (seq + 63) / 64 * 64;
    let query = if padded > seq {
        let zeros = mlx::Array::zeros_on([1, 4, padded - seq, 128], query.dtype(), target)?;
        mlx::ops::shape::concatenate_on(&[query, &zeros], 2, target)?
    } else {
        mlx::ops::shape::contiguous_on(query, false, target)?
    };
    let keys = mlx::ops::shape::contiguous_on(keys, false, target)?;
    let scale = mlx::Array::try_from((&[128f32.sqrt()][..], [1]))?;
    let dims = mlx::Array::try_from((&[seq, blocks, padded][..], [3]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&query, &keys, &scale, &dims])
        .output_shapes(&[mlx::Shape::from([1, seq, blocks])])
        .output_dtypes(&[mlx::Dtype::Float32])
        .template_int("TILES", TILES)
        .grid(
            128 * ((blocks + 32 * TILES - 1) / (32 * TILES)),
            padded / 64,
            1,
        )
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// Prefill head reduction of MLX's FP32 index products `[1, 4, seq, blocks]`
/// in one pass: the same ReLU, head sum and scale division as the unfused
/// `maximum`, `sum` and `divide`, without their three intermediate arrays.
pub(crate) fn reduce_heads(
    products: &mlx::Array,
    head_dim: i32,
    target: mlx::StreamOrDevice,
) -> Result<Option<mlx::Array>> {
    use std::sync::OnceLock;
    let shape = products.shape();
    let &[1, 4, seq, blocks] = shape.as_slice() else {
        return Ok(None);
    };
    if products.dtype() != mlx::Dtype::Float32 {
        return Ok(None);
    }
    static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_index_head_sum")
            .inputs(&["products", "scale"])
            .outputs(&["scores"])
            .source(include_str!("index_head_sum.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let scale = mlx::Array::try_from((&[(head_dim as f32).sqrt()][..], [1]))?;
    let count = seq as usize * blocks as usize;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[products, &scale])
        .output_shapes(&[mlx::Shape::from([1, seq, blocks])])
        .output_dtypes(&[mlx::Dtype::Float32])
        .grid(count.div_ceil(4) as i32, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// Most pages the radix selection reads per row. Each of its 256 lanes holds
/// `blocks / 256` keys rounded up to a power of two; at 64 keys per lane
/// (contexts past 32K) it returned garbage page IDs on M5 Max, so larger
/// windows use partitioned selection, which also keeps the ordinary 64K
/// decode from receiving an empty fused bitmap.
pub(crate) const RADIX_BLOCK_LIMIT: i32 = 8192;

pub(crate) fn select_blocks_on(
    scores: &mlx::Array,
    offset: i32,
    seq: i32,
    ratio: i32,
    picks: i32,
    target: mlx::StreamOrDevice,
) -> Result<(mlx::Array, Option<mlx::Array>)> {
    use mlx::{Array, Dtype};
    let blocks = scores.shape_at(-1);
    if picks == 512
        && (513..=RADIX_BLOCK_LIMIT).contains(&blocks)
        && scores.dtype() == Dtype::Float32
    {
        static RADIX: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
        if RADIX.get().is_none() {
            let kernel = mlx::MetalKernel::builder("ironmlx_qsa_select_pages")
                .inputs(&["scores", "start"])
                .outputs(&["selected", "flags"])
                .ensure_row_contiguous(false)
                .source(include_str!("select_pages.metal"))
                .build()?;
            let _ = RADIX.set(kernel);
        }
        let start = Array::try_from((&[offset][..], [1]))?;
        let items = (((blocks + 255) / 256) as u32).next_power_of_two() as i32;
        let n = if seq <= 4 && offset >= 2048 {
            super::indexed_sdpa::blocks((offset + seq) as usize)? as i32
        } else {
            0
        };
        let classes = if n > 0 && ratio > 0 && n % ratio == 0 {
            n / ratio
        } else {
            0
        };
        let words = if classes > 0 {
            (offset + seq - 1) / (n * 32) + 1
        } else {
            1
        };
        let mut output = RADIX
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[scores, &start])
            .output_shapes(&[
                mlx::Shape::from([1, seq, picks]),
                mlx::Shape::from([seq, words, classes.max(1)]),
            ])
            .output_dtypes(&[Dtype::Int32, Dtype::Uint32])
            .template_int("CLASSES", classes)
            .template_int("ITEMS", items)
            .template_int("RATIO", ratio)
            .grid(256, seq, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok((
            output.take_at(0)?,
            if classes > 0 {
                Some(output.take_at(0)?)
            } else {
                None
            },
        ));
    }
    // Prefill rows past the radix window: the same cutoff with keys reread
    // from memory, in place of a partition and sort over every page. Decode
    // rows keep the partitioned path, which also yields their flags.
    if picks == 512 && blocks > RADIX_BLOCK_LIMIT && seq > 4 && scores.dtype() == Dtype::Float32 {
        static WIDE: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
        if WIDE.get().is_none() {
            let kernel = mlx::MetalKernel::builder("ironmlx_qsa_select_pages_wide")
                .inputs(&["scores", "start"])
                .outputs(&["selected"])
                .ensure_row_contiguous(false)
                .source(include_str!("select_pages_wide.metal"))
                .build()?;
            let _ = WIDE.set(kernel);
        }
        let start = Array::try_from((&[offset][..], [1]))?;
        let mut output = WIDE
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[scores, &start])
            .output_shapes(&[mlx::Shape::from([1, seq, picks])])
            .output_dtypes(&[Dtype::Int32])
            .template_int("RATIO", ratio)
            .grid(256, seq, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok((output.take_at(0)?, None));
    }
    let counts = if seq == 1 {
        None
    } else {
        let counts: Vec<i32> = (1..=seq).map(|i| (offset + i) / ratio).collect();
        Some(Array::try_from((counts.as_slice(), [1, seq, 1]))?)
    };
    let masked = match &counts {
        Some(counts) => {
            let ids =
                mlx::ops::constructors::arange_on(0., f64::from(blocks), 1., Dtype::Int32, target)?;
            let valid = ids.less_on(counts, target)?;
            mlx::ops::indexing::where_on(
                &valid,
                scores,
                &Array::try_from((&[f32::NEG_INFINITY][..], ()))?,
                target,
            )?
        }
        None => scores.clone(),
    };
    let selected = mlx::ops::sort::argpartition_on(&masked, -picks, -1, target)?
        .slice(&[0, 0, blocks - picks][..], &[1, seq, blocks][..])?
        .astype_on(Dtype::Int32, target)?;
    Ok((
        match counts {
            Some(counts) => mlx::ops::indexing::where_on(
                &selected.less_on(&counts, target)?,
                &selected,
                &Array::try_from((&[-1_i32][..], ()))?,
                target,
            )?,
            None => selected,
        },
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::{Array, Dtype, StreamOrDevice};

    fn bf16(count: usize, seed: u64, shape: &[i32]) -> Array {
        let mut state = seed;
        let values: Vec<f32> = (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect();
        Array::try_from((values.as_slice(), shape))
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap()
    }

    /// The tensor-unit prefill scores match MLX's FP32 matmul with the fused
    /// head reduction within the rounding of the dot-product order, including
    /// query and key counts that do not fill the last tile.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn tensor_prefill_matches_matmul_scores() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        for (seq, blocks) in [(5, 33), (100, 1000), (2047, 8191)] {
            let q = bf16(4 * seq * 128, 1, &[1, 4, seq as i32, 128]);
            let k = bf16(blocks * 128, 2, &[1, 1, blocks as i32, 128]);
            let keys_t = mlx::ops::shape::transpose_axes_on(
                &k.astype(Dtype::Float32)?,
                [0, 1, 3, 2],
                target,
            )?;
            let products =
                mlx::ops::matmul::matmul_on(&q.astype(Dtype::Float32)?, &keys_t, target)?;
            let reference = reduce_heads(&products, 128, target)?
                .unwrap()
                .to_vec::<f32>()?;
            let fused = prefill_on(&q, &k, target)?.unwrap();
            assert_eq!(fused.shape().as_slice(), [1, seq as i32, blocks as i32]);
            let fused = fused.to_vec::<f32>()?;
            let worst = reference
                .iter()
                .zip(&fused)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= 1e-5, "seq {seq}, blocks {blocks}: max {worst}");
        }
        Ok(())
    }
}
