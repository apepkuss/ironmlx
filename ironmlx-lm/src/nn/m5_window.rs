//! One-pass affine4 and affine8 projections of a speculative verification window on the M5 tensor
//! units. A product spans eight rows, or 16 or 32 when a pass over several
//! requests' windows holds more, and a row's bits are the same in each: they do
//! not depend on the window's width, so verification, rollback and single-token
//! steps agree.
use crate::nn::linear::QuantizedLinearParts;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

pub(crate) const ROWS: i32 = 8;
/// Shared by every window kernel: the tiled product.
const HEADER: &str = include_str!("m5_window_header.metal");

/// An affine4 or affine8 group-64 weight in 32-output tiles, with its scale and bias
/// pairs grouped by input block. Output rows are padded to whole tiles.
///
/// An affine4 weight of FP32 parameters over groups of 128 is one too, its
/// codes tiled the same way and a pair for every two blocks of 64 inputs.
#[derive(Clone)]
pub(crate) struct WindowTiles {
    pub(crate) weight: Array,
    pub(crate) pairs: Array,
    /// Blocks of 64 inputs that share a pair, as a power of two.
    pub(crate) shift: i32,
    pub(crate) outputs: i32,
    pub(crate) padded: i32,
    pub(crate) inputs: i32,
    pub(crate) bits: i32,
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
        if !matches!(p.bits, 4 | 8) {
            return Ok(None);
        }
        let inputs = packed * 32 / p.bits;
        let shift = match (p.group_size, p.scales.dtype()) {
            (64, Dtype::Bfloat16) => 0,
            (128, Dtype::Float32) if p.bits == 4 => 1,
            _ => return Ok(None),
        };
        if p.bias.is_some()
            || p.mode != crate::core::weights::QuantMode::Affine
            || inputs % p.group_size != 0
            || p.weight.dtype() != Dtype::Uint32
            || biases.dtype() != p.scales.dtype()
            || p.scales.shape().as_slice() != [outputs, inputs / p.group_size]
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
        let group = 2 * p.bits; // words of 64 codes
        let weight = reshape_on(
            &pad(p.weight)?,
            &[padded / 32, 32, packed / group, group][..],
            t,
        )?;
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
            shift,
            outputs,
            padded,
            inputs,
            bits: p.bits,
        }))
    }

    /// Rows of one product of a pass over `rows`, at most 32, and the products.
    /// The kernels read `rows` at run time: they come in these three widths,
    /// the widest for affine4 alone.
    pub(crate) fn products(&self, rows: i32) -> (i32, i32) {
        let product = match rows {
            ..=8 => 8,
            9..=16 => 16,
            _ if self.bits == 8 => 16,
            _ => 32,
        };
        (product, (rows + product - 1) / product)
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

/// [`project_on`] with each tile's inputs split over `slices` SIMD groups,
/// or the kernel's own choice for 0. The partial sums of more groups add in
/// another order: a projection keeps one count wherever it runs.
pub(crate) fn project_sliced_on(
    x: &Array,
    tiles: &WindowTiles,
    slices: i32,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    if slices == 0 {
        return project_on(x, tiles, t);
    }
    project_rows_on(
        x,
        tiles,
        tiles.outputs,
        slices.min(tiles.inputs / 64),
        true,
        t,
    )
}

/// The most projections one pass takes.
const MOST: usize = 4;

/// The kernel of a pass over `count` projections: [`project_on`]'s body for
/// the tile's own weight, pairs and output.
fn many_source(count: usize) -> String {
    let mut pick = String::new();
    for i in 0..count {
        let first = if i == 0 { "" } else { "else " };
        let tiles: String = (0..i).map(|j| format!(" - N{j} / 32")).collect();
        let test = if i + 1 == count {
            String::new()
        } else {
            format!(
                "if (tile < {}) ",
                (0..=i)
                    .map(|j| format!("N{j} / 32"))
                    .collect::<Vec<_>>()
                    .join(" + ")
            )
        };
        pick.push_str(&format!(
            "{first}{test}{{ w = w{i}; sb = sb{i}; y = y{i}; N = N{i}; NOUT = O{i}; tile = tile{tiles}; }}\n"
        ));
    }
    format!(
        "// Several projections of the same rows, y_i = x W_i: a tile of any of them a\n\
         // threadgroup, with the bits of each alone.\n\
         const uint lane = thread_index_in_simdgroup;\n\
         const int sg = simdgroup_index_in_threadgroup;\n\
         int tile = threadgroup_position_in_grid.x;\n\
         constexpr int KG = K / 64;\n\
         const int M = x_ndim > 2 ? x_shape[0] * x_shape[1] : x_shape[0];\n\
         const int top = int(threadgroup_position_in_grid.y) * R;\n\
         const int g0 = sg * KG / SK, g1 = (sg + 1) * KG / SK;\n\
         const device uint *w;\n\
         const device PAIR *sb;\n\
         device bfloat *y;\n\
         int N, NOUT;\n\
         {pick}\
         IronTile<R> acc = iron_tile<R, BITS>(x + top * K, K, M - top, w, sb, N, tile, g0, g1, lane, SHIFT);\n\
         threadgroup float4 part[SK * 64];\n\
         const int col = iron_tile_col(lane);\n\
         for (int e = 0; e < R / 8; ++e) {{\n\
           if (SK > 1) {{\n\
             if (e > 0)\n\
               threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (int f = 0; f < 2; ++f)\n\
               part[(sg * 2 + f) * 32 + lane] = acc.v[e][f];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0)\n\
               for (int s = 1; s < SK; ++s)\n\
                 for (int f = 0; f < 2; ++f)\n\
                   acc.v[e][f] += part[(s * 2 + f) * 32 + lane];\n\
           }}\n\
           const int row = top + 8 * e + iron_tile_row(lane);\n\
           if (sg == 0 && row < M)\n\
             for (int f = 0; f < 2; ++f) {{\n\
               const int n = tile * 32 + f * 16 + col;\n\
               if (n < NOUT)\n\
                 *reinterpret_cast<device bfloat4 *>(y + row * NOUT + n) = bfloat4(acc.v[e][f]);\n\
             }}\n\
         }}\n"
    )
}

/// [`project_on`] of the same rows through each of `tiles`, two to four
/// weights of the same inputs, in one pass: a dispatch each does not share
/// the GPU with the next, so the narrow ones idle most of its cores. Each
/// result has the bits of its own pass. `None` where the weights differ in
/// layout or split, or `x` is no window's rows.
pub(crate) fn project_many_on(
    x: &Array,
    tiles: &[&WindowTiles],
    t: StreamOrDevice,
) -> Result<Option<Vec<Array>>> {
    static SLOTS: [OnceLock<MetalKernel>; MOST - 1] = [const { OnceLock::new() }; MOST - 1];
    let (Some(first), true) = (tiles.first(), (2..=MOST).contains(&tiles.len())) else {
        return Ok(None);
    };
    let (slices, lanes) = split(first, first.outputs);
    let same = tiles.iter().all(|tile| {
        tile.inputs == first.inputs
            && tile.bits == first.bits
            && tile.shift == first.shift
            && tile.pairs.dtype() == first.pairs.dtype()
            && split(tile, tile.outputs) == (slices, true)
    });
    let Some(rows) = rows_of(x, first.inputs).filter(|_| same && lanes) else {
        return Ok(None);
    };
    let (product, products) = first.products(rows);
    let slot = &SLOTS[tiles.len() - 2];
    if slot.get().is_none() {
        let mut inputs = vec!["x".to_string()];
        let mut outputs = Vec::new();
        for i in 0..tiles.len() {
            inputs.extend([format!("w{i}"), format!("sb{i}")]);
            outputs.push(format!("y{i}"));
        }
        let built = MetalKernel::builder(format!("ironmlx_m5_window_project_{}", tiles.len()))
            .inputs(&inputs.iter().map(String::as_str).collect::<Vec<_>>())
            .outputs(&outputs.iter().map(String::as_str).collect::<Vec<_>>())
            .header(HEADER)
            .source(many_source(tiles.len()))
            .build()?;
        let _ = slot.set(built);
    }
    let mut inputs = vec![x];
    let mut shapes = Vec::new();
    for tile in tiles {
        inputs.extend([&tile.weight, &tile.pairs]);
        let mut shape = x.shape().as_slice().to_vec();
        *shape.last_mut().unwrap() = tile.outputs;
        shapes.push(Shape::from(shape.as_slice()));
    }
    let mut dispatch = slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&inputs)
        .output_shapes(&shapes)
        .output_dtypes(&vec![Dtype::Bfloat16; tiles.len()])
        .template_int("R", product)
        .template_int("BITS", first.bits)
        .template_int("K", first.inputs)
        .template_int("SK", slices)
        .template_int("SHIFT", first.shift)
        .template_dtype("PAIR", first.pairs.dtype());
    for (i, tile) in tiles.iter().enumerate() {
        dispatch = dispatch
            .template_int(format!("N{i}"), tile.padded)
            .template_int(format!("O{i}"), tile.outputs);
    }
    let all: i32 = tiles.iter().map(|tile| tile.padded / 32).sum();
    let mut out = dispatch
        .grid(all * 32 * slices, products, 1)
        .threadgroup(32 * slices, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some(
        (0..tiles.len())
            .map(|_| out.take_at(0))
            .collect::<mlx::Result<_>>()?,
    ))
}

/// [`project_on`] for the first `outputs` outputs alone, with their bits.
pub(crate) fn project_first_on(
    x: &Array,
    tiles: &WindowTiles,
    outputs: i32,
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    let (slices, lanes) = split(tiles, outputs);
    project_rows_on(x, tiles, outputs, slices, lanes, t)
}

/// SIMD groups a tile of a projection's first `outputs` outputs, and whether
/// the lanes read the codes.
fn split(tiles: &WindowTiles, outputs: i32) -> (i32, bool) {
    // Narrow outputs need more K slices to keep the GPU's cores streaming.
    let slices = match tiles.outputs {
        ..=4096 => 8.min(tiles.inputs / 64),
        _ => 2,
    };
    // The lanes read the codes themselves wherever that is not slower: on an
    // M5 Max it is only for a pass of some 770 SIMD groups, the gated-delta
    // input projection's (32 against 29 microseconds; 704 groups take the
    // same either way, and 896 are faster through the lanes again).
    let lanes = tiles.bits == 8 || !(705..=800).contains(&((outputs + 31) / 32 * slices));
    (slices, lanes)
}

/// [`project_first_on`] with `slices` SIMD groups a tile and the codes read
/// by the lanes or by the units: the same bits either way.
fn project_rows_on(
    x: &Array,
    tiles: &WindowTiles,
    outputs: i32,
    slices: i32,
    lanes: bool,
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
    let (product, products) = tiles.products(rows);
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
    .template_int("R", product)
    .template_int("BITS", tiles.bits)
    .template_int("N", tiles.padded)
    .template_int("NOUT", outputs)
    .template_int("K", tiles.inputs)
    .template_int("SK", slices)
    .template_int("LANES", i32::from(lanes))
    .template_int("SHIFT", tiles.shift)
    .grid((outputs + 31) / 32 * 32 * slices, products, 1)
    .threadgroup(32 * slices, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    /// A row's projection is the same bits whichever rows share its pass
    /// (eight, 16 and 32 take different products) and whether the lanes or
    /// the units read the codes.
    #[test]
    #[serial(mlx_metal)]
    fn a_rows_bits_do_not_depend_on_its_pass() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let _window = crate::nn::product_stable_qmm::window_scope();
        let _shared = crate::nn::product_stable_qmm::shared_scope();
        let normal = |shape: &[i32], seed: u64, scale: f64| -> Result<Array> {
            let key = mlx::random::key(seed)?;
            Ok(mlx::random::normal()
                .shape(shape)
                .scale(scale)
                .key(&key)
                .sample()?
                .astype(Dtype::Bfloat16)?)
        };
        let bits = |a: &Array| -> Result<Vec<u32>> {
            let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
            anyhow::ensure!(
                values.iter().all(|v| v.is_finite()),
                "projection is not finite"
            );
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        // Outputs that end within a tile, and inputs of one and of many groups.
        for (n, k, slices) in [
            (100, 64, 1),
            (2048, 256, 4),
            (4128, 2048, 2),
            (300, 8192, 16),
        ] {
            let q = mlx::quantization::quantize(
                &normal(&[n, k], 1, 0.05)?,
                Some(64),
                Some(4),
                "affine",
                None,
            )?;
            let parts = QuantizedLinearParts {
                weight: &q[0],
                scales: &q[1],
                biases: Some(&q[2]),
                bias: None,
                group_size: 64,
                bits: 4,
                mode: crate::core::weights::QuantMode::Affine,
            };
            let tiles = WindowTiles::prepare(&parts, t)?.expect("window tiles");
            // Rows of very different sizes, so that sums round.
            let x = &normal(&[1, 32, k], 2, 1.0)? * &normal(&[1, 32, 1], 3, 30.0)?;
            let whole = bits(&project_rows_on(&x, &tiles, n, slices, true, t)?.expect("rows"))?;
            for rows in [1, 5, 8, 13, 16, 27, 32] {
                let part = mlx::ops::indexing::slice_on(&x, &[0, 0, 0][..], &[1, rows, k][..], t)?;
                for lanes in [true, false] {
                    let got =
                        bits(&project_rows_on(&part, &tiles, n, slices, lanes, t)?.expect("rows"))?;
                    assert!(
                        got == whole[..(rows * n) as usize],
                        "{n} by {k}: {rows} rows, lanes {lanes}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Projections that share a pass have the bits of their own passes,
    /// whichever rows it holds.
    #[test]
    #[serial(mlx_metal)]
    fn projections_of_one_pass_have_their_own_bits() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let _window = crate::nn::product_stable_qmm::window_scope();
        let _shared = crate::nn::product_stable_qmm::shared_scope();
        let normal = |shape: &[i32], seed: u64, scale: f64| -> Result<Array> {
            let key = mlx::random::key(seed)?;
            Ok(mlx::random::normal()
                .shape(shape)
                .scale(scale)
                .key(&key)
                .sample()?
                .astype(Dtype::Bfloat16)?)
        };
        let bits = |a: &Array| -> Result<Vec<u32>> {
            let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
            anyhow::ensure!(values.iter().all(|v| v.is_finite()), "not finite");
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        // Narrow outputs of eight slices a tile, some ending within a tile,
        // and wide ones of two.
        for (widths, k) in [
            (&[2048, 2048, 256, 100][..], 640),
            (&[4128, 4160][..], 2048),
        ] {
            let tiles = widths
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    let q = mlx::quantization::quantize(
                        &normal(&[n, k], 1 + i as u64, 0.05)?,
                        Some(64),
                        Some(4),
                        "affine",
                        None,
                    )?;
                    let parts = QuantizedLinearParts {
                        weight: &q[0],
                        scales: &q[1],
                        biases: Some(&q[2]),
                        bias: None,
                        group_size: 64,
                        bits: 4,
                        mode: crate::core::weights::QuantMode::Affine,
                    };
                    Ok(WindowTiles::prepare(&parts, t)?.expect("window tiles"))
                })
                .collect::<Result<Vec<_>>>()?;
            let tiles: Vec<&WindowTiles> = tiles.iter().collect();
            let x = &normal(&[1, 32, k], 9, 1.0)? * &normal(&[1, 32, 1], 10, 30.0)?;
            for rows in [1, 5, 8, 13, 16, 27, 32] {
                let part = mlx::ops::indexing::slice_on(&x, &[0, 0, 0][..], &[1, rows, k][..], t)?;
                let together = project_many_on(&part, &tiles, t)?.expect("rows");
                assert_eq!(together.len(), tiles.len());
                for (i, (got, tile)) in together.iter().zip(&tiles).enumerate() {
                    let alone = project_on(&part, tile, t)?.expect("rows");
                    assert_eq!(got.shape(), alone.shape());
                    assert!(
                        bits(got)? == bits(&alone)?,
                        "projection {i} of {widths:?}: {rows} rows"
                    );
                }
            }
        }
        Ok(())
    }

    /// FP32 parameters over groups of 128: the products of the weight's FP32
    /// values, whichever rows share a pass.
    #[test]
    #[serial(mlx_metal)]
    fn pairs_over_two_blocks_give_the_fp32_weights_products() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let _window = crate::nn::product_stable_qmm::window_scope();
        let _shared = crate::nn::product_stable_qmm::shared_scope();
        let normal = |shape: &[i32], seed: u64, scale: f64| -> Result<Array> {
            let key = mlx::random::key(seed)?;
            Ok(mlx::random::normal()
                .shape(shape)
                .scale(scale)
                .key(&key)
                .sample()?)
        };
        for (n, k) in [(100, 256), (4128, 2048), (300, 6656)] {
            let q = mlx::quantization::quantize(
                &normal(&[n, k], 1, 0.05)?,
                Some(128),
                Some(4),
                "affine",
                None,
            )?;
            let (scales, biases) = (q[1].astype(Dtype::Float32)?, q[2].astype(Dtype::Float32)?);
            let parts = QuantizedLinearParts {
                weight: &q[0],
                scales: &scales,
                biases: Some(&biases),
                bias: None,
                group_size: 128,
                bits: 4,
                mode: crate::core::weights::QuantMode::Affine,
            };
            let tiles = WindowTiles::prepare(&parts, t)?.expect("window tiles");
            assert_eq!(tiles.shift, 1);
            let dense = mlx::quantization::dequantize(
                &q[0],
                &scales,
                Some(&biases),
                Some(128),
                Some(4),
                "affine",
                None,
                Some(Dtype::Float32),
            )?;
            let x = normal(&[1, 32, k], 2, 1.0)?.astype(Dtype::Bfloat16)?;
            let reference = mlx::ops::matmul::matmul_on(
                &x.astype(Dtype::Float32)?,
                &mlx::ops::shape::transpose_on(&dense, t)?,
                t,
            )?
            .astype(Dtype::Bfloat16)?
            .astype(Dtype::Float32)?
            .to_vec::<f32>()?;
            let values = |a: &Array| -> Result<Vec<f32>> {
                let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
                anyhow::ensure!(values.iter().all(|v| v.is_finite()), "not finite");
                Ok(values)
            };
            let whole = values(&project_on(&x, &tiles, t)?.expect("rows"))?;
            let error: f64 = whole
                .iter()
                .zip(&reference)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let norm: f64 = reference.iter().map(|v| f64::from(*v).powi(2)).sum();
            assert!(
                (error / norm).sqrt() < 5e-4,
                "{n} by {k}: {}",
                (error / norm).sqrt()
            );
            for rows in [1, 5, 8, 13, 16, 27] {
                let part = mlx::ops::indexing::slice_on(&x, &[0, 0, 0][..], &[1, rows, k][..], t)?;
                let got = values(&project_on(&part, &tiles, t)?.expect("rows"))?;
                let same = got
                    .iter()
                    .zip(&whole)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{n} by {k}: {rows} rows");
            }
        }
        Ok(())
    }
}
