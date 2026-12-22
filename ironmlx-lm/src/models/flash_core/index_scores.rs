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
    let &[1, 4, seq, 128] = shape.as_slice() else {
        return Ok(None);
    };
    if !(1..=crate::nn::product_stable_qmm::stable_rows()).contains(&seq) {
        return Ok(None);
    }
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
/// MLX's FP32 matmul. Returns the scores and, for [`select_blocks_on`], the
/// best of every 32 `[seq, blocks / 32]`.
pub(crate) fn prefill_on(
    query: &mlx::Array,
    keys: &mlx::Array,
    target: mlx::StreamOrDevice,
) -> Result<Option<(mlx::Array, mlx::Array)>> {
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
            .outputs(&["scores", "peaks"])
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
    let tiles = (blocks + 31) / 32;
    let dims = mlx::Array::try_from((&[seq, blocks, padded, tiles][..], [4]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&query, &keys, &scale, &dims])
        .output_shapes(&[
            mlx::Shape::from([1, seq, blocks]),
            mlx::Shape::from([seq, tiles]),
        ])
        .output_dtypes(&[mlx::Dtype::Float32, mlx::Dtype::Uint32])
        .template_int("TILES", TILES)
        .grid(
            128 * ((blocks + 32 * TILES - 1) / (32 * TILES)),
            padded / 64,
            1,
        )
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some((out.take_at(0)?, out.take_at(0)?)))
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

/// [`compute`] for a window over a long history: up to eight rows share one
/// read of the pooled keys on the M5 tensor units. A row has the same bits in
/// every window; [`compute`] rounds its dot products in another order.
/// Returns the scores and, for [`window_pages_on`], the best of every 32.
pub(crate) fn window_scores_on(
    query: &mlx::Array,
    keys: &mlx::Array,
    tail: Option<&mlx::Array>,
    target: mlx::StreamOrDevice,
) -> Result<(mlx::Array, mlx::Array)> {
    const GROUPS: i32 = 2;
    static KERNEL: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
    let &[1, 4, rows @ 1..=8, 128] = query.shape().as_slice() else {
        anyhow::bail!("window index query layout");
    };
    anyhow::ensure!(
        std::iter::once(keys).chain(tail).all(|a| {
            a.dtype() == mlx::Dtype::Bfloat16
                && matches!(a.shape().as_slice(), [1, 1, n, 128] if *n > 0)
        }) && query.dtype() == mlx::Dtype::Bfloat16,
        "window pooled key layout"
    );
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_window_scores")
            .inputs(&["query", "keys", "tail", "scale", "blocks"])
            .outputs(&["scores", "peaks"])
            .header(
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                 using namespace mpp::tensor_ops;\n",
            )
            .source(include_str!("window_scores.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let count = |a: &mlx::Array| a.shape_at(2);
    let extra = tail.map_or(0, count);
    let blocks = count(keys) + extra;
    let per_group = 32 * GROUPS;
    let groups = (count(keys) + per_group - 1) / per_group + (extra + per_group - 1) / per_group;
    let scale = mlx::Array::try_from((&[128f32.sqrt()][..], [1]))?;
    let total = mlx::Array::try_from((&[blocks, groups * GROUPS][..], [2]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[query, keys, tail.unwrap_or(keys), &scale, &total])
        .output_shapes(&[
            mlx::Shape::from([1, rows, blocks]),
            mlx::Shape::from([rows, groups * GROUPS]),
        ])
        .output_dtypes(&[mlx::Dtype::Float32, mlx::Dtype::Uint32])
        .template_int("GROUPS", GROUPS)
        .grid(groups * 32 * GROUPS, 1, 1)
        .threadgroup(32 * GROUPS, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// The pages each row of a window attends, as [`select_blocks_on`]'s flags
/// `[rows, words, 32]`, for histories past its register window. Row `r`
/// ends at position `ends[r]` and reads `map` as in [`remap_on`]. `peaks`
/// are [`window_scores_on`]'s with the number of leading blocks they cover:
/// its `keys`.
pub(crate) fn window_pages_on(
    scores: &mlx::Array,
    peaks: Option<(&mlx::Array, i32)>,
    ends: &[i32],
    map: &mlx::Array,
    common: i32,
    target: mlx::StreamOrDevice,
) -> Result<mlx::Array> {
    static KERNEL: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_window_pages")
            .inputs(&["scores", "peaks", "ends", "remap", "extent"])
            .outputs(&["flags"])
            .source(include_str!("window_pages.metal"))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let rows = i32::try_from(ends.len())?;
    let words = (ends.iter().copied().max().unwrap_or(1) - 1) / 4096 + 1;
    let none = mlx::Array::zeros([1, 1], mlx::Dtype::Uint32)?;
    let (peaks, covered) = peaks.unwrap_or((&none, 0));
    let extent = mlx::Array::try_from((
        &[common, words, map.shape_at(1), covered, peaks.shape_at(1)][..],
        [5],
    ))?;
    let ends = mlx::Array::try_from((ends, [rows]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[scores, peaks, &ends, map, &extent])
        .output_shapes(&[mlx::Shape::from([rows, words, 32])])
        .output_dtypes(&[mlx::Dtype::Uint32])
        .grid(1024, rows, 1)
        .threadgroup(1024, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// The scores of a window whose rows read different pooled keys for the
/// blocks past the first `common`: row `r` takes column `common + map[r][j]`
/// for block `common + j` (-1: a block past the row's own position).
pub(crate) fn remap_on(
    scores: &mlx::Array,
    map: &mlx::Array,
    common: i32,
    target: mlx::StreamOrDevice,
) -> Result<mlx::Array> {
    static KERNEL: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
    if KERNEL.get().is_none() {
        let kernel = mlx::MetalKernel::builder("ironmlx_qsa_remap_scores")
            .inputs(&["scores", "map", "common"])
            .outputs(&["out"])
            .source(
                "const uint b = thread_position_in_grid.x, row = thread_position_in_grid.y;
                 const uint extra = map_shape[1], n = common[0] + extra;
                 const int from = b < uint(common[0]) ? int(b)
                     : common[0] + map[row * extra + b - common[0]];
                 out[row * n + b] = from < common[0] && b >= uint(common[0])
                     ? 0.f : scores[row * scores_shape[2] + from];",
            )
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let &[rows, extra] = map.shape().as_slice() else {
        anyhow::bail!("block map must be a matrix");
    };
    let first = mlx::Array::try_from((&[common][..], [1]))?;
    let mut out = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[scores, map, &first])
        .output_shapes(&[mlx::Shape::from([1, rows, common + extra])])
        .output_dtypes(&[mlx::Dtype::Float32])
        .grid(common + extra, rows, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// The `picks` best blocks of each row. `start` holds the position of every
/// row, or the first row's alone when the rows follow one another from
/// `offset` on. `peaks` are [`prefill_on`]'s for these scores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_blocks_on(
    scores: &mlx::Array,
    peaks: Option<&mlx::Array>,
    offset: i32,
    seq: i32,
    ratio: i32,
    picks: i32,
    start: &mlx::Array,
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
        // A quarter of a 256-lane group's items for each of 1024 lanes: few
        // enough to stay in registers.
        let items = (((blocks + 255) / 256) as u32).next_power_of_two() as i32 / 4;
        let n = if seq <= crate::nn::product_stable_qmm::stable_rows() && offset >= 2048 {
            super::indexed_sdpa::partials((offset + seq) as usize)? as i32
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
            .inputs(&[scores, start])
            .output_shapes(&[
                mlx::Shape::from([1, seq, picks]),
                mlx::Shape::from([seq, words, classes.max(1)]),
            ])
            .output_dtypes(&[Dtype::Int32, Dtype::Uint32])
            .template_int("CLASSES", classes)
            .template_int("ITEMS", items)
            .template_int("RATIO", ratio)
            .grid(1024, seq, 1)
            .threadgroup(1024, 1, 1)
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
    // rows keep the partitioned path, which also yields their flags; Qwen4's
    // verification windows take the cutoff too, whatever their width.
    if picks == 512
        && blocks > RADIX_BLOCK_LIMIT
        && (seq > 4 || crate::nn::product_stable_qmm::window_armed())
        && scores.dtype() == Dtype::Float32
    {
        static WIDE: std::sync::OnceLock<mlx::MetalKernel> = std::sync::OnceLock::new();
        if WIDE.get().is_none() {
            let kernel = mlx::MetalKernel::builder("ironmlx_qsa_select_pages_wide")
                .inputs(&["scores", "start", "peaks", "extent"])
                .outputs(&["selected"])
                .ensure_row_contiguous(false)
                .source(include_str!("select_pages_wide.metal"))
                .build()?;
            let _ = WIDE.set(kernel);
        }
        let none = Array::zeros([1, 1], Dtype::Uint32)?;
        let covered = if peaks.is_some() { blocks } else { 0 };
        let peaks = peaks.unwrap_or(&none);
        let extent = Array::try_from((&[covered, peaks.shape_at(1)][..], [2]))?;
        let mut output = WIDE
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[scores, start, peaks, &extent])
            .output_shapes(&[mlx::Shape::from([1, seq, picks])])
            .output_dtypes(&[Dtype::Int32])
            .template_int("RATIO", ratio)
            .grid(256, seq, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok((output.take_at(0)?, None));
    }
    anyhow::ensure!(
        start.size() == 1,
        "partitioned page selection takes consecutive rows"
    );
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

    /// The long-history selection returns the 512 best blocks before each
    /// row, the later of equal scores first, with scores that tie at the
    /// cutoff, rows of their own columns and histories of every tile count.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn window_pages_match_a_sorted_reference() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        let key = |v: f32| {
            if v.is_nan() {
                u32::MAX
            } else {
                v.max(0.0).to_bits()
            }
        };
        // (common blocks, rows, levels of the scores: 0 keeps them as drawn)
        for (case, (common, rows, levels)) in [
            (8200usize, 2usize, 0u32),
            (16_390, 8, 0),
            (40_000, 8, 0),
            (262_144, 3, 0),
            (40_000, 4, 3),
            (262_100, 8, 700),
            (20_000, 2, 1),
            (9000, 2, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let extra = 2usize;
            let width = common + rows * extra;
            let mut state = case as u64 + 7;
            let scores: Vec<f32> = (0..rows * width)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (state >> 40) as f32 / (1u64 << 24) as f32;
                    // A few high blocks in a low field, like index scores.
                    let v = if v > 0.98 { v * 40.0 } else { v };
                    if levels == 0 {
                        v
                    } else {
                        (v * levels as f32).floor()
                    }
                })
                .collect();
            // The peaks cover all the common blocks, part of them or none.
            let covered = [common, common - 4099, 0][case % 3];
            let tiles = covered.div_ceil(64) * 2 + 2;
            let mut peaks = vec![0u32; rows * tiles];
            for row in 0..rows {
                for t in 0..covered / 32 {
                    peaks[row * tiles + t] = (0..32)
                        .map(|b| key(scores[row * width + t * 32 + b]))
                        .max()
                        .unwrap();
                }
            }
            // Row r ends r positions on and reads its own columns past the
            // common blocks.
            let ends: Vec<i32> = (0..rows)
                .map(|r| (common * 4 + 1 + r * 9 / rows.max(2)) as i32)
                .collect();
            let map: Vec<i32> = (0..rows)
                .flat_map(|r| {
                    let end = ends[r] as usize / 4;
                    (0..extra).map(move |j| {
                        if common + j < end {
                            (r * extra + j) as i32
                        } else {
                            -1
                        }
                    })
                })
                .collect();
            let flags = window_pages_on(
                &Array::try_from((scores.as_slice(), [1, rows as i32, width as i32]))?,
                Some((
                    &Array::try_from((peaks.as_slice(), [rows as i32, tiles as i32]))?,
                    covered as i32,
                )),
                &ends,
                &Array::try_from((map.as_slice(), [rows as i32, extra as i32]))?,
                common as i32,
                target,
            )?;
            let words = flags.shape_at(1) as usize;
            let flags = flags.to_vec::<u32>()?;
            for row in 0..rows {
                let valid = ends[row] as usize / 4;
                let at = |p: usize| {
                    let column = if p < common {
                        p
                    } else {
                        common + map[row * extra + p - common].max(0) as usize
                    };
                    key(scores[row * width + column])
                };
                let mut order: Vec<usize> = (0..valid).collect();
                order.sort_by_key(|&p| (at(p), p));
                let mut expected: Vec<usize> = order[valid.saturating_sub(512)..].to_vec();
                if ends[row] % 4 != 0 {
                    expected.push(valid);
                }
                expected.sort_unstable();
                let mut got = Vec::new();
                for i in 0..words * 32 {
                    for b in 0..32 {
                        if flags[row * words * 32 + i] >> b & 1 != 0 {
                            got.push(((i / 32) * 32 + b) * 32 + i % 32);
                        }
                    }
                }
                got.sort_unstable();
                assert_eq!(got, expected, "case {case} row {row}");
            }
        }
        Ok(())
    }

    /// Prefill selection past the radix window keeps the same pages in the
    /// same order with the tile peaks as without them, for scored queries
    /// and for scores that tie at the cutoff.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn wide_selection_with_peaks_matches_without() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        for (seq, blocks) in [(70i32, 8300i32), (130, 20_001), (64, 70_000)] {
            let q = bf16(4 * seq as usize * 128, 11, &[1, 4, seq, 128]);
            let k = bf16(blocks as usize * 128, 12, &[1, 1, blocks, 128]);
            let (scores, peaks) = prefill_on(&q, &k, target)?.unwrap();
            let values = scores.to_vec::<f32>()?;
            let tiles = peaks.shape_at(1) as usize;
            let got = peaks.to_vec::<u32>()?;
            for row in 0..seq as usize {
                for t in 0..blocks as usize / 32 {
                    let best = (0..32)
                        .map(|b| {
                            values[row * blocks as usize + t * 32 + b]
                                .max(0.0)
                                .to_bits()
                        })
                        .max()
                        .unwrap();
                    assert_eq!(
                        got[row * tiles + t],
                        best,
                        "blocks {blocks} row {row} tile {t}"
                    );
                }
            }
            // Rows that end inside the history and at its end.
            for offset in [blocks * 4 - seq, blocks * 3, 2100] {
                let start = Array::try_from((&[offset][..], [1]))?;
                let plain = select_blocks_on(&scores, None, offset, seq, 4, 512, &start, target)?;
                let fast =
                    select_blocks_on(&scores, Some(&peaks), offset, seq, 4, 512, &start, target)?;
                assert_eq!(
                    plain.0.to_vec::<i32>()?,
                    fast.0.to_vec::<i32>()?,
                    "blocks {blocks} offset {offset}"
                );
            }
        }
        // Few levels: many scores tie at the cutoff.
        let (seq, blocks) = (66usize, 30_000usize);
        let mut state = 5u64;
        let values: Vec<f32> = (0..seq * blocks)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) % 300) as f32
            })
            .collect();
        let tiles = blocks.div_ceil(32);
        let mut peaks = vec![0u32; seq * tiles];
        for row in 0..seq {
            for t in 0..blocks / 32 {
                peaks[row * tiles + t] = (0..32)
                    .map(|b| values[row * blocks + t * 32 + b].to_bits())
                    .max()
                    .unwrap();
            }
        }
        let scores = Array::try_from((values.as_slice(), [1, seq as i32, blocks as i32]))?;
        let peaks = Array::try_from((peaks.as_slice(), [seq as i32, tiles as i32]))?;
        let offset = blocks as i32 * 4 - 40;
        let start = Array::try_from((&[offset][..], [1]))?;
        let plain = select_blocks_on(&scores, None, offset, seq as i32, 4, 512, &start, target)?;
        let fast = select_blocks_on(
            &scores,
            Some(&peaks),
            offset,
            seq as i32,
            4,
            512,
            &start,
            target,
        )?;
        assert_eq!(plain.0.to_vec::<i32>()?, fast.0.to_vec::<i32>()?);
        Ok(())
    }

    /// A window's peaks are the best score of each tile of 32 blocks.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn window_score_peaks_are_tile_maxima() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        let (rows, blocks, extra) = (5usize, 4999usize, 3usize);
        let q = bf16(4 * rows * 128, 3, &[1, 4, rows as i32, 128]);
        let k = bf16(blocks * 128, 4, &[1, 1, blocks as i32, 128]);
        let tail = bf16(extra * 128, 5, &[1, 1, extra as i32, 128]);
        let (scores, peaks) = window_scores_on(&q, &k, Some(&tail), target)?;
        let width = peaks.shape_at(1) as usize;
        let (scores, peaks) = (scores.to_vec::<f32>()?, peaks.to_vec::<u32>()?);
        for row in 0..rows {
            for t in 0..blocks / 32 {
                let best = (0..32)
                    .map(|b| {
                        scores[row * (blocks + extra) + t * 32 + b]
                            .max(0.0)
                            .to_bits()
                    })
                    .max()
                    .unwrap();
                assert_eq!(peaks[row * width + t], best, "row {row} tile {t}");
            }
        }
        Ok(())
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
            let fused = prefill_on(&q, &k, target)?.unwrap().0;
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
