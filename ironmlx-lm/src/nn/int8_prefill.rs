//! Prefill projections over activations rounded to int8, on the M5 tensor
//! units.
//!
//! A row's inputs are rounded 64 at a time, each run to its own step (its
//! largest magnitude is 127), which are the 64 inputs an affine4 / group-64
//! weight shares a scale over. The product of a run is then an exact integer
//! dot product of int8 codes and 4-bit codes, which the tensor units
//! multiply faster than bf16 (an MLP of 6656 -> 19968 -> 6656 at about 38 T
//! multiply-adds a second on an M5 Max, against about 25 T), and the rounding
//! is the only change to the result: a row's output does not depend on the
//! other rows or on how many there are.
//!
//! The weights are the single resident tiled copy (`m5_affine4::prepare`)
//! that the bf16 prefill and the decode kernels read.
use super::dense_prefill_kernels::IRON_SIGMOID;
use super::m5_affine4::Prepared;
use super::Linear;
use crate::Result;
use anyhow::ensure;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// Rows a simdgroup of the projection multiplies.
const ROW_TILE: i32 = 32;

/// M5 profile setting `DENSE_PREFILL_INT8_FFN`.
pub(crate) fn requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DENSE_PREFILL_INT8_FFN)
    })
}

/// Whether `x [.., K]` is an activation these kernels take: BF16 under the M5
/// route scope. For a model that arms that scope around prefill only, which
/// is what this is for, every prefill row then takes them whatever the chunk
/// it arrives in, and no decode step does.
pub(crate) fn routes(x: &Array) -> bool {
    if !requested() || !super::m5_affine4::armed() || x.ndim() < 2 || x.dtype() != Dtype::Bfloat16 {
        return false;
    }
    let k = x.shape().as_slice()[x.ndim() - 1];
    k > 0 && k % 64 == 0 && x.size() > 0
}

/// Rows rounded to int8.
struct Rounded {
    /// `[padded, K]` int8; rows past `rows` are not written.
    codes: Array,
    /// `[padded, K / 64, 2]` fp32: each run's step, and its step times the
    /// sum of its codes (the factor of a weight's bias).
    steps: Array,
    padded: i32,
    k: i32,
}

/// The leading `rows` rows of `x [>= rows, K]`, rounded.
fn round_on(x: &Array, rows: i32, k: i32, target: StreamOrDevice) -> Result<Rounded> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let built = MetalKernel::builder("ironmlx_int8_prefill_round_v1")
            .inputs(&["X"])
            .outputs(&["Q", "AS"])
            .source(include_str!("int8_prefill_round.metal"))
            .build()?;
        let _ = KERNEL.set(built);
    }
    let padded = (rows + ROW_TILE - 1) / ROW_TILE * ROW_TILE;
    let mut outputs = KERNEL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x])
        .output_shapes(&[
            Shape::from(&[padded, k][..]),
            Shape::from(&[padded, k / 64, 2][..]),
        ])
        .output_dtypes(&[Dtype::Int8, Dtype::Float32])
        .grid(rows * (k / 2), 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    let codes = outputs.take_at(0)?;
    let steps = outputs.take_at(0)?;
    Ok(Rounded {
        codes,
        steps,
        padded,
        k,
    })
}

/// `rounded @ W^T`, `[padded, N]` BF16; with `gate` `[padded, N]`, MLX's
/// SwiGLU of `gate` and the product.
fn project_on(
    rounded: &Rounded,
    weight: &Prepared,
    gate: Option<&Array>,
    target: StreamOrDevice,
) -> Result<Array> {
    static KERNELS: [OnceLock<MetalKernel>; 2] = [const { OnceLock::new() }; 2];
    let [n, words] = weight.weight.shape().as_slice()[..] else {
        anyhow::bail!("tiled weight is not a matrix");
    };
    ensure!(
        words * 8 == rounded.k && n % 64 == 0,
        "int8 prefill projection of {} inputs -> {n} over {} inputs",
        rounded.k,
        words * 8
    );
    let slot = &KERNELS[usize::from(gate.is_some())];
    let names: &[&str] = if gate.is_some() {
        &["Q", "AS", "W", "SB", "Gate"]
    } else {
        &["Q", "AS", "W", "SB"]
    };
    if slot.get().is_none() {
        let glu = u8::from(gate.is_some());
        let built = MetalKernel::builder(format!("ironmlx_int8_prefill_project_v1_{glu}"))
            .inputs(names)
            .outputs(&["Y"])
            .header(format!(
                "#define GLU {glu}\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n{IRON_SIGMOID}"
            ))
            .source(include_str!("int8_prefill_project.metal"))
            .build()?;
        let _ = slot.set(built);
    }
    let mut arrays = vec![&rounded.codes, &rounded.steps, &weight.weight, &weight.sb];
    arrays.extend(gate);
    Ok(slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&arrays)
        .template_int("K", rounded.k)
        .template_int("NW", n)
        .template_int("NT", super::m5_affine4::tile_width(n))
        .output_shapes(&[Shape::from(&[rounded.padded, n][..])])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(rounded.padded * 2, n / 64, 1)
        .threadgroup(64, 1, 1)
        .stream(target)
        .dispatch()?
        .take_at(0)?)
}

/// `down(swiglu(gate(x), up(x)))` for `x [.., K]` with the inputs of all
/// three projections rounded to int8. `None` where a projection has no
/// tiled layout or carries a bias.
pub(crate) fn swiglu_mlp_on(
    x: &Array,
    gate: &Linear,
    up: &Linear,
    down: &Linear,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    let shape = x.shape();
    let k = *shape.as_slice().last().unwrap_or(&0);
    ensure!(k > 0 && k % 64 == 0, "int8 prefill MLP over {k} inputs");
    let rows = i32::try_from(x.size() / k as usize)?;
    let flat = mlx::ops::shape::reshape_on(x, &[rows, k][..], target)?;
    let input = round_on(&flat, rows, k, target)?;
    let Some(gated) = gate.with_tiled_prepared(target, |w| project_on(&input, w, None, target))?
    else {
        return Ok(None);
    };
    let Some(mixed) =
        up.with_tiled_prepared(target, |w| project_on(&input, w, Some(&gated), target))?
    else {
        return Ok(None);
    };
    let inner = mixed.shape().as_slice()[1];
    let mixed = round_on(&mixed, rows, inner, target)?;
    let Some(y) = down.with_tiled_prepared(target, |w| project_on(&mixed, w, None, target))? else {
        return Ok(None);
    };
    let n = y.shape().as_slice()[1];
    let y = if input.padded == rows {
        y
    } else {
        mlx::ops::indexing::slice_on(&y, &[0, 0][..], &[rows, n][..], target)?
    };
    let mut out_shape = shape.as_slice().to_vec();
    *out_shape.last_mut().unwrap() = n;
    Ok(Some(mlx::ops::shape::reshape_on(
        &y,
        out_shape.as_slice(),
        target,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::ops::cast::astype;
    use serial_test::serial;

    /// The int8 MLP against the same MLP in fp32 over the weights' dequantized
    /// values, with the inputs rounded the same way (the kernels' arithmetic)
    /// and not rounded (the size of the rounding), at row counts that do and
    /// do not fill the kernels' row tiles.
    #[test]
    #[serial(mlx_metal)]
    fn int8_mlp_matches_a_rounded_fp32_reference() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        if !super::super::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let (k, inner) = (192, 320);
        let normal = |shape: &[i32], scale: f64, seed| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .scale(scale)
                .key(&mlx::random::key(seed)?)
                .dtype(Dtype::Float32)
                .sample()?)
        };
        let mut gate_parts = Vec::new();
        let mut quantized = |n, k, seed| -> Result<(Linear, Array)> {
            let w = astype(&normal(&[n, k], 0.05, seed)?, Dtype::Bfloat16)?;
            let q = mlx::quantization::quantize(&w, Some(64), Some(4), "affine", None)?;
            if gate_parts.is_empty() {
                gate_parts = vec![q[0].clone(), q[1].clone(), q[2].clone()];
            }
            let dense = mlx::quantization::dequantize(
                &q[0],
                &q[1],
                Some(&q[2]),
                Some(64),
                Some(4),
                "affine",
                None,
                Some(Dtype::Float32),
            )?;
            let mut linear =
                Linear::new_quant(q[0].clone(), q[1].clone(), Some(q[2].clone()), None, 64, 4);
            ensure!(linear.share_whole()?.is_some(), "no shared layout");
            Ok((linear, dense))
        };
        let (gate, gate_w) = quantized(inner, k, 1)?;
        let (up, up_w) = quantized(inner, k, 2)?;
        let (down, down_w) = quantized(k, inner, 3)?;
        let f32 = |a: &Array| -> Result<Vec<f32>> { Ok(astype(a, Dtype::Float32)?.to_vec()?) };
        // What the round kernel does to `x`, in fp32.
        let rounded = |x: &Array| -> Result<Array> {
            let [rows, width] = x.shape().as_slice()[..] else {
                anyhow::bail!("matrix")
            };
            let runs = x.reshape_on((rows, width / 64, 64), t)?;
            let step = runs.abs_on(t)?.max_on(&[-1][..], true, t)?;
            let step = step.try_div_on(&Array::try_from((&[127.0f32][..], ()))?, t)?;
            let safe = step.maximum_on(&Array::try_from((&[1e-30f32][..], ()))?, t)?;
            Ok(runs
                .try_div_on(&safe, t)?
                .round_on(0, t)?
                .try_mul_on(&step, t)?
                .reshape_on((rows, width), t)?)
        };
        let bf16 = |a: Array| -> Result<Array> {
            Ok(astype(&astype(&a, Dtype::Bfloat16)?, Dtype::Float32)?)
        };
        let project = |x: &Array, w: &Array| -> Result<Array> {
            Ok(mlx::ops::matmul::matmul_on(
                x,
                &mlx::ops::shape::transpose_on(w, t)?,
                t,
            )?)
        };
        let swiglu = |g: &Array, u: &Array| -> Result<Array> {
            bf16(bf16(g.try_mul_on(&g.sigmoid_on(t)?, t)?)?.try_mul_on(u, t)?)
        };
        let relative = |a: &[f32], b: &[f32]| {
            let error: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            let norm: f64 = b.iter().map(|v| f64::from(*v).powi(2)).sum();
            (error / norm).sqrt()
        };
        let tiled = |linear: &Linear, input: &Rounded, gate: Option<&Array>| -> Result<Array> {
            Ok(linear
                .with_tiled_prepared(t, |w| project_on(input, w, gate, t))?
                .expect("tiled projection"))
        };
        for rows in [160, 129, 300] {
            let x = astype(&normal(&[rows, k], 1.0, 10 + rows as u64)?, Dtype::Bfloat16)?;
            let x32 = astype(&x, Dtype::Float32)?;
            let head = |a: &Array| -> Result<Array> {
                let width = a.shape().as_slice()[1];
                Ok(mlx::ops::indexing::slice_on(
                    a,
                    &[0, 0][..],
                    &[rows, width][..],
                    t,
                )?)
            };
            // Each kernel against fp32 arithmetic over the same rounded input.
            let input = round_on(&x, rows, k, t)?;
            let gated = tiled(&gate, &input, None)?;
            let mixed = tiled(&up, &input, Some(&gated))?;
            let x8 = rounded(&x32)?;
            let gated32 = bf16(project(&x8, &gate_w)?)?;
            let product = relative(&f32(&head(&gated)?)?, &f32(&gated32)?);
            // The gate product against the same sums in f64: the codes times
            // the weight's codes are exact, so only the fp32 folds differ.
            let codes = input.codes.to_vec::<i8>()?;
            let steps = input.steps.to_vec::<f32>()?;
            let words = gate_parts[0].to_vec::<u32>()?;
            let scales = f32(&gate_parts[1])?;
            let biases = f32(&gate_parts[2])?;
            let (ku, groups) = (k as usize, k as usize / 64);
            let mut exact = Vec::with_capacity(rows as usize * inner as usize);
            for row in 0..rows as usize {
                for n in 0..inner as usize {
                    let mut sum = 0.0f64;
                    for g in 0..groups {
                        let (mut dot, mut total) = (0i64, 0i64);
                        for i in g * 64..g * 64 + 64 {
                            let code = i64::from(codes[row * ku + i]);
                            let weight = (words[n * (ku / 8) + i / 8] >> (4 * (i % 8))) & 15;
                            dot += code * i64::from(weight);
                            total += code;
                        }
                        let step = f64::from(steps[(row * groups + g) * 2]);
                        sum += step * f64::from(scales[n * groups + g]) * dot as f64
                            + step * total as f64 * f64::from(biases[n * groups + g]);
                    }
                    exact.push(sum as f32);
                }
            }
            let exact = Array::try_from((exact.as_slice(), &[rows, inner][..]))?;
            let folds = relative(&f32(&head(&gated)?)?, &f32(&bf16(exact)?)?);
            assert!(folds < 2e-4, "{rows} rows: {folds}");
            let mixed32 = swiglu(&gated32, &bf16(project(&x8, &up_w)?)?)?;
            let glu = relative(&f32(&head(&mixed)?)?, &f32(&mixed32)?);
            let mixed = astype(&head(&mixed)?, Dtype::Float32)?;
            let down32 = bf16(project(&rounded(&mixed)?, &down_w)?)?;
            let y = swiglu_mlp_on(&x, &gate, &up, &down, t)?.expect("tiled projections");
            assert_eq!(y.shape().as_slice(), &[rows, k]);
            let y = f32(&y)?;
            assert!(y.iter().all(|v| v.is_finite()));
            let last = relative(&y, &f32(&down32)?);
            // The whole MLP against the one without any rounding of inputs.
            let exact = project(
                &swiglu(
                    &bf16(project(&x32, &gate_w)?)?,
                    &bf16(project(&x32, &up_w)?)?,
                )?,
                &down_w,
            )?;
            let exact = relative(&y, &f32(&exact)?);
            eprintln!(
                "{rows} rows: gate {product:.2e}, swiglu {glu:.2e}, down {last:.2e} from fp32 over the same codes; MLP {exact:.2e} from unrounded inputs"
            );
            assert!(product < 3e-3 && glu < 6e-3 && last < 3e-3, "{rows} rows");
            assert!(exact < 3e-2, "{rows} rows: {exact}");
        }
        // A row's result does not depend on the rows around it.
        let x = astype(&normal(&[300, k], 1.0, 7)?, Dtype::Bfloat16)?;
        let whole = f32(&swiglu_mlp_on(&x, &gate, &up, &down, t)?.expect("tiled"))?;
        let part = mlx::ops::indexing::slice_on(&x, &[100, 0][..], &[260, k][..], t)?;
        let part = f32(&swiglu_mlp_on(&part, &gate, &up, &down, t)?.expect("tiled"))?;
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&whole[100 * k as usize..260 * k as usize]),
            bits(&part)
        );
        // An input that is not finite shows in its row.
        let mut values = f32(&x)?;
        values[5 * k as usize + 70] = f32::NAN;
        let x = astype(
            &Array::try_from((values.as_slice(), &[300, k][..]))?,
            Dtype::Bfloat16,
        )?;
        let y = f32(&swiglu_mlp_on(&x, &gate, &up, &down, t)?.expect("tiled"))?;
        assert!(y[5 * k as usize..6 * k as usize].iter().all(|v| v.is_nan()));
        assert!(y[..5 * k as usize].iter().all(|v| v.is_finite()));
        Ok(())
    }
}
