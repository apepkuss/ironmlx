//! Greedy target projection. Bound each six-bit logit using a four-bit
//! projection and the row's L2 quantization error, then recompute every
//! possible winner as a lone row's projection sums it: MLX's product, or
//! [`super::qwen4_m5::head_rows_on`] where windows verify in one pass.
use crate::nn::Linear;
use anyhow::{Context, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

pub(super) struct GreedyHead {
    coarse: Linear,
    radius: Array,
    /// Whether [`super::qwen4_m5::head_rows_on`] projects lone rows.
    window: bool,
}
const DOT: &str = include_str!("qwen4_m5_head_dot.metal");
const N: i32 = 248320;

impl GreedyHead {
    pub(super) fn new(head: &Linear, window: bool) -> Result<Option<Self>> {
        Self::for_vocabulary(head, N, window)
    }

    fn for_vocabulary(head: &Linear, rows: i32, window: bool) -> Result<Option<Self>> {
        let Some(p) = head.quantized_parts() else {
            return Ok(None);
        };
        let Some(b) = p.biases else { return Ok(None) };
        if p.bits != 6
            || p.group_size != 64
            || p.bias.is_some()
            || p.mode != crate::core::weights::QuantMode::Affine
            || p.weight.shape().as_slice() != [rows, 384]
            || p.scales.shape().as_slice() != [rows, 32]
            || b.shape() != p.scales.shape()
            || p.weight.dtype() != Dtype::Uint32
            || p.scales.dtype() != Dtype::Bfloat16
            || b.dtype() != Dtype::Bfloat16
        {
            return Ok(None);
        }
        let mut packed: [Vec<Array>; 4] = Default::default();
        let scalar = |v: f32| Array::try_from((&[v][..], ()));
        for lo in (0..rows).step_by(4096) {
            let hi = (lo + 4096).min(rows);
            let slice = |x: &Array| x.slice_on([lo, 0], [hi, x.shape().as_slice()[1]], ());
            let s = slice(p.scales)?.astype(Dtype::Float32)?;
            let b = slice(b)?.astype(Dtype::Float32)?;
            let dequant = |w: &Array, s: &Array, b: &Array, bits| {
                mlx::quantization::dequantize(
                    w,
                    s,
                    Some(b),
                    Some(64),
                    Some(bits),
                    "affine",
                    None,
                    Some(Dtype::Float32),
                )
            };
            let exact = dequant(&slice(p.weight)?, &s, &b, 6)?;
            let [w4, s4, b4]: [Array; 3] = mlx::quantization::quantize(
                &exact.astype(Dtype::Bfloat16)?,
                Some(64),
                Some(4),
                "affine",
                None,
            )?
            .try_into()
            .map_err(|_| anyhow::anyhow!("affine4 head arity"))?;
            let cs = s4.astype(Dtype::Float32)?;
            let cb = b4.astype(Dtype::Float32)?;
            let coarse = dequant(&w4, &cs, &cb, 4)?;
            let error = (&exact - &coarse)
                .square_on(())?
                .sum_on(-1, false, ())?
                .sqrt_on(())?;
            let magnitude = |s: &Array, b: &Array, max_code: f32| -> Result<Array> {
                let bound = &(&s.abs_on(())? * &scalar(max_code)?) + &b.abs_on(())?;
                Ok((&bound.square_on(())?.sum_on(-1, false, ())? * &scalar(64.)?).sqrt_on(())?)
            };
            // Each QMV lane accumulates at most 16 stripes and the SIMD sum
            // has five levels; the window kernel adds 64 products of a group,
            // then at most 12 partial sums. 2e-5 exceeds gamma(128) for
            // float32. Inflate
            // the norm for the float32 reduction used to build it as well.
            let magnitude = &magnitude(&s, &b, 63.)? + &magnitude(&cs, &cb, 15.)?;
            let radius = &(&error * &scalar(1.0001)?) + &(&magnitude * &scalar(2e-5)?);
            mlx::transforms::eval(&[&w4, &s4, &b4, &radius])?;
            for (dst, v) in packed.iter_mut().zip([w4, s4, b4, radius]) {
                dst.push(v);
            }
        }
        let mut merged = Vec::new();
        for v in packed {
            let part = mlx::ops::shape::concatenate_on(&v.iter().collect::<Vec<_>>(), 0, ())?;
            part.eval()?;
            merged.push(part);
        }
        let [w, s, b, radius] = merged
            .try_into()
            .map_err(|_| anyhow::anyhow!("affine4 head arity"))?;
        Ok(Some(Self {
            coarse: Linear::new_quant(w, s, Some(b), None, 64, 4),
            radius,
            window,
        }))
    }

    /// What a lone row's projection gives `x[m]` for the token `id[m]`.
    fn dots_on(&self, head: &Linear, x: &Array, id: &Array, t: StreamOrDevice) -> Result<Array> {
        static SEED: OnceLock<MetalKernel> = OnceLock::new();
        if SEED.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_head_lower")
                .inputs(&["x", "w", "sc", "bias", "id"])
                .outputs(&["val"])
                .header(DOT)
                .source(
                    "const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;\n\
                     const float z = head_dot<WINDOW>(x + m * 2048, w, sc, bias, id[m], lane);\n\
                     if (!lane)\n  val[m] = float(bfloat(z));",
                )
                .build()?;
            let _ = SEED.set(kernel);
        }
        let p = head.quantized_parts().context("missing checkpoint head")?;
        let m = x.shape().as_slice()[0];
        Ok(SEED
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                x,
                p.weight,
                p.scales,
                p.biases.context("missing head bias")?,
                id,
            ])
            .output_shapes(&[Shape::from([m])])
            .output_dtypes(&[Dtype::Float32])
            .template_int("WINDOW", i32::from(self.window))
            .grid(32 * m, 1, 1)
            .threadgroup(32, 1, 1)
            .stream(t)
            .dispatch()?
            .take_at(0)?)
    }

    pub(super) fn argmax_on(&self, head: &Linear, x: &Array, t: StreamOrDevice) -> Result<Array> {
        let n = i32::try_from(self.radius.size())?;
        let m = x.shape().as_slice()[1];
        let x = x.reshape_on([m, 2048], t)?;
        let p = head.quantized_parts().context("missing checkpoint head")?;
        let b = p.biases.context("missing head bias")?;
        let cp = self.coarse.quantized_parts().unwrap();
        // The bound holds whatever the order of the coarse sums.
        let wide = if m >= 4 {
            super::qwen4_m5::head_rows_on(&x, &cp, t)?
        } else {
            None
        };
        let c = match wide {
            Some(c) => c,
            None => mlx::quantization::quantized_matmul_on(
                &x,
                cp.weight,
                cp.scales,
                cp.biases,
                true,
                Some(64),
                Some(4),
                "affine",
                t,
            )?,
        };
        let id = c.argmax_on(-1, false, t)?;
        let norm = x
            .astype_on(Dtype::Float32, t)?
            .square_on(t)?
            .sum_on(-1, false, t)?
            .sqrt_on(t)?;
        static TILES: OnceLock<MetalKernel> = OnceLock::new();
        if TILES.get().is_none() {
            let f = MetalKernel::builder("ironmlx_qwen4_m5_head_select")
                .inputs(&["x", "w", "sc", "bias", "c", "err", "lower", "length"])
                .outputs(&["vals", "ids"])
                .header(DOT)
                .source(include_str!("qwen4_m5_head_select.metal"))
                .build()?;
            let _ = TILES.set(f);
        }
        let lower = self.dots_on(head, &x, &id, t)?;
        let tiles = Shape::from([m, n / 256]);
        let mut out = TILES
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[&x, p.weight, p.scales, b, &c, &self.radius, &lower, &norm])
            .output_shapes(&[tiles.clone(), tiles])
            .output_dtypes(&[Dtype::Float32, Dtype::Uint32])
            .template_int("N", n)
            .template_int("WINDOW", i32::from(self.window))
            .grid(128 * (n / 256), m, 1)
            .threadgroup(128, 1, 1)
            .stream(t)
            .dispatch()?;
        let vals = out.take_at(0)?;
        let ids = out.take_at(0)?;
        Ok(ids
            .take_along_axis_on(&vals.argmax_on(-1, true, t)?, 1, t)?
            .reshape_on([1, m], t)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn certified_greedy_ids_match_full_q1_for_ties_and_rejections() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::default();
        let random = |shape: &[i32], seed: u64| -> Result<Array> {
            let key = mlx::random::key(seed)?;
            Ok(mlx::random::normal()
                .shape(shape)
                .dtype(Dtype::Bfloat16)
                .key(&key)
                .sample()?)
        };
        // Identical rows in different tiles force an exact tie for every input.
        let w = random(&[1024, 2048], 27)?;
        let w = mlx::ops::shape::concatenate_on(&[&w, &w], 0, t)?;
        let [w, s, b] = mlx::quantization::quantize(&w, Some(64), Some(6), "affine", None)?
            .try_into()
            .unwrap();
        let head = Linear::new_quant(w, s, Some(b), None, 64, 6);
        let project = |x: &Array, window: bool| -> Result<Array> {
            if window {
                let parts = head.quantized_parts().unwrap();
                return super::super::qwen4_m5::head_rows_on(&x.reshape([1, 2048])?, &parts, t)?
                    .context("window head");
            }
            head.forward_on(&x.reshape([1, 2048])?, t)
        };
        // Windows, and passes of four rows or more, run on the GPU tensor units.
        let tensor_units =
            crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?;
        for (window, m) in [false, true]
            .into_iter()
            .flat_map(|w| (1..=6).map(move |m| (w, m)))
            .filter(|&(window, m)| tensor_units || (!window && m < 4))
        {
            let screened = GreedyHead::for_vocabulary(&head, 2048, window)?.unwrap();
            for seed in 0..8 {
                let x = if seed == 0 {
                    Array::zeros([1, m, 2048], Dtype::Bfloat16)?
                } else {
                    random(&[1, m, 2048], seed)?
                };
                let full = (0..m)
                    .map(|i| {
                        project(&x.slice_on([0, i, 0], [1, i + 1, 2048], t)?, window)?
                            .argmax_on(-1, false, t)
                            .map_err(Into::into)
                    })
                    .collect::<Result<Vec<Array>>>()?;
                let gold = mlx::ops::shape::concatenate_on(&full.iter().collect::<Vec<_>>(), 0, t)?
                    .to_vec::<u32>()?;
                assert_eq!(screened.argmax_on(&head, &x, t)?.to_vec::<u32>()?, gold);
                if m == 1 {
                    // Every token's own dot has the bits of the projection.
                    let ids: Vec<u32> = (0..2048).collect();
                    let ids = Array::try_from((ids.as_slice(), [2048]))?;
                    let rows = x.reshape([1, 2048])?.broadcast_to([2048, 2048])?;
                    let rows = mlx::ops::shape::contiguous_on(&rows, false, t)?;
                    let bits = |a: Array| -> Result<Vec<u32>> {
                        let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
                        assert!(values.iter().all(|v| v.is_finite()));
                        Ok(values.into_iter().map(f32::to_bits).collect())
                    };
                    let dots = bits(screened.dots_on(&head, &rows, &ids, t)?)?;
                    assert_eq!(
                        dots,
                        bits(project(&x, window)?)?,
                        "window {window} seed {seed}"
                    );
                }
            }
        }
        Ok(())
    }
}
