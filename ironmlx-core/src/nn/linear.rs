//! `nn::Linear` — single struct with private enum dispatch over fp and
//! quantized backends.
//!
//! Construction goes through [`Linear::from_loader`], which probes
//! `{prefix}.scales` to choose the variant. Forward computes
//! `y = x @ W^T + bias` for fp weights, or calls
//! [`mlx::quantization::quantized_matmul`] (with `transpose=true`) for
//! quantized weights, then optionally adds the (non-quantized) `bias`.

use anyhow::anyhow;
use mlx::{Array, StreamOrDevice};

use crate::weights::{logical_width_from_packed, QuantMode, WeightSource};
use crate::Result;

/// Linear projection layer. Handles both full-precision and quantized
/// weight checkpoints transparently.
pub struct Linear {
    inner: LinearImpl,
}

impl Linear {
    /// Build a `Linear` from `loader`, looking for tensors at
    /// `{prefix}.weight` (required), `{prefix}.bias` (optional),
    /// `{prefix}.scales` (signals quantized variant), and
    /// `{prefix}.biases` (optional zero-points for affine quant).
    pub fn from_loader(loader: &(impl WeightSource + ?Sized), prefix: &str) -> Result<Self> {
        let weight_key = format!("{prefix}.weight");
        let bias_key = format!("{prefix}.bias");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");

        let weight = loader.tensor(&weight_key)?.clone();
        let bias = loader.tensor_opt(&bias_key).cloned();

        if loader.contains(&scales_key) {
            let qmeta = loader.quant_meta_for(prefix).ok_or_else(|| {
                anyhow!(
                    "Linear `{prefix}`: `{scales_key}` present but Loader has no quantization meta"
                )
            })?;
            let scales = loader.tensor(&scales_key)?.clone();
            let biases = loader.tensor_opt(&biases_key).cloned();
            qmeta.validate_storage(prefix, &weight, &scales, biases.as_ref())?;
            Ok(Linear {
                inner: LinearImpl::Quant {
                    weight,
                    scales,
                    biases,
                    bias,
                    group_size: qmeta.group_size,
                    bits: qmeta.bits,
                    mode: qmeta.mode,
                },
            })
        } else {
            Ok(Linear {
                inner: LinearImpl::Fp { weight, bias },
            })
        }
    }

    /// Test/composition seam: build an FP `Linear` from in-memory weight (and optional bias).
    /// Production code should use [`Linear::from_loader`]. This bypass lets `nn` building
    /// blocks be composed without writing a safetensors file (used by `GatedAttention`'s
    /// `from_components` constructor, unit tests, and integration tests).
    ///
    /// `weight` must be shape `[out, in]`; `bias` must be `[out]` if `Some`.
    ///
    /// `pub` (not `pub(crate)`) so integration tests in `ironmlx/tests/` can use it
    /// — those tests are compiled as external crates. Hidden from rustdoc via
    /// `#[doc(hidden)]`.
    #[doc(hidden)]
    pub fn new_fp(weight: Array, bias: Option<Array>) -> Self {
        Self {
            inner: LinearImpl::Fp { weight, bias },
        }
    }

    /// Compose a quantized [`Linear`] from already-loaded Arrays. Used by
    /// callers that fuse multiple weight tensors at load time (e.g.
    /// model layers's concatenated input
    /// projections). Production code that loads a single weight from a
    /// safetensors checkpoint should use [`Linear::from_loader`].
    ///
    /// `weight` is the packed quantized weight matrix; `scales` is per-group
    /// scales; `biases` is per-group zero-points (Some for affine
    /// quantization, None for symmetric); `bias` is the additive linear bias
    /// term separate from `biases` (typically None for Qwen3.5).
    /// `group_size` and `bits` are the quantization metadata (typically
    /// 64 / 4 for Qwen3.5 4-bit checkpoints).
    ///
    /// `pub` (not `pub(crate)`) so integration tests in `ironmlx/tests/` can
    /// use it. Hidden from rustdoc via `#[doc(hidden)]`.
    #[doc(hidden)]
    pub fn new_quant(
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        group_size: i32,
        bits: i32,
    ) -> Self {
        Self::new_quant_with_mode(
            weight,
            scales,
            biases,
            bias,
            group_size,
            bits,
            QuantMode::Affine,
        )
    }

    /// Compose a quantized [`Linear`] with an explicit quantization mode.
    #[doc(hidden)]
    pub fn new_quant_with_mode(
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        Self {
            inner: LinearImpl::Quant {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
                mode,
            },
        }
    }

    /// Forward pass: `y = x @ W^T (+ bias)`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_on(x, ())
    }

    /// Number of input features (the trailing axis of the input the layer accepts).
    ///
    /// For fp weights stored as `[out, in]`, returns `weight.shape()[1]`.
    /// For quantized weights packed at `bits` bits per element into `u32`
    /// (32-bit) lanes, `in_features = weight.shape()[1] * 32 / bits`.
    pub fn in_features(&self) -> usize {
        match &self.inner {
            LinearImpl::Fp { weight, .. } => weight.shape().as_slice()[1] as usize,
            LinearImpl::Quant { weight, bits, .. } => {
                logical_width_from_packed(weight.shape().as_slice()[1], *bits)
                    .expect("quantized Linear must have a valid packed input width")
                    as usize
            }
        }
    }

    /// Number of output features (the trailing axis of the output the layer produces).
    pub fn out_features(&self) -> usize {
        match &self.inner {
            LinearImpl::Fp { weight, .. } => weight.shape().as_slice()[0] as usize,
            LinearImpl::Quant { weight, .. } => weight.shape().as_slice()[0] as usize,
        }
    }

    /// Every array the layer holds: weight, quantization scales and
    /// zero-points, bias.
    pub fn arrays(&self) -> Vec<&Array> {
        match &self.inner {
            LinearImpl::Fp { weight, bias } => std::iter::once(weight).chain(bias).collect(),
            LinearImpl::Quant {
                weight,
                scales,
                biases,
                bias,
                ..
            } => [weight, scales]
                .into_iter()
                .chain(biases)
                .chain(bias)
                .collect(),
        }
    }

    pub fn quantized_parts(&self) -> Option<QuantizedLinearParts<'_>> {
        match &self.inner {
            LinearImpl::Fp { .. } => None,
            LinearImpl::Quant {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
                mode,
            } => Some(QuantizedLinearParts {
                weight,
                scales,
                biases: biases.as_ref(),
                bias: bias.as_ref(),
                group_size: *group_size,
                bits: *bits,
                mode: *mode,
            }),
        }
    }

    /// Ordinary projection on the caller-selected stream.
    pub fn forward_on(&self, x: &Array, target: impl Into<StreamOrDevice>) -> Result<Array> {
        self.inner.forward_on(x, target.into())
    }
}

/// Borrowed quantized Linear internals for architecture-specific fused paths.
#[derive(Clone, Copy)]
pub struct QuantizedLinearParts<'a> {
    pub weight: &'a Array,
    pub scales: &'a Array,
    pub biases: Option<&'a Array>,
    pub bias: Option<&'a Array>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
}

/// Owned parameters for ordinary linear projection, independent of model routing.
enum LinearImpl {
    Fp {
        /// `[out, in]` dense weight, dtype as stored in the checkpoint.
        weight: Array,
        /// Optional `[out]` bias.
        bias: Option<Array>,
    },
    Quant {
        /// Packed quantized weight (layout per `mlx::quantization`).
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group zero-points (affine quantization).
        biases: Option<Array>,
        /// Optional Linear bias term, applied after the quantized matmul.
        bias: Option<Array>,
        /// Group size from quantization metadata.
        group_size: i32,
        /// Bits per quantized weight.
        bits: i32,
        /// Quantization scheme from loader metadata.
        mode: QuantMode,
    },
}

impl LinearImpl {
    /// Ordinary MLX projection with no model-specific verification scopes.
    fn forward_on(&self, x: &Array, target: StreamOrDevice) -> Result<Array> {
        match self {
            Self::Fp { weight, bias } => {
                let wt = weight.transpose_on(target)?;
                let mut y = x.matmul_on(&wt, target)?;
                if let Some(b) = bias {
                    y = &y + b;
                }
                Ok(y)
            }
            Self::Quant {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
                mode,
            } => {
                let mut y = mlx::quantization::quantized_matmul_on(
                    x,
                    weight,
                    scales,
                    biases.as_ref(),
                    true,
                    Some(*group_size),
                    Some(*bits),
                    mode.mlx_backend_mode(),
                    target,
                )?;
                if let Some(b) = bias {
                    y = &y + b;
                }
                Ok(y)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use serial_test::serial;
    fn fp_linear(weight: Array, bias: Option<Array>) -> Linear {
        Linear::new_fp(weight, bias)
    }

    #[test]
    fn arrays_lists_every_held_array() {
        let w = Array::try_from((&[1.0_f32, 2.0, 3.0, 4.0][..], &[2, 2][..])).unwrap();
        let b = Array::try_from((&[0.5_f32, 0.25][..], &[2][..])).unwrap();
        assert_eq!(fp_linear(w.clone(), None).arrays().len(), 1);
        assert_eq!(fp_linear(w.clone(), Some(b.clone())).arrays().len(), 2);
        let packed = Array::try_from((&[0_u32, 0][..], &[2, 1][..])).unwrap();
        let scales = Array::try_from((&[1.0_f32, 1.0][..], &[2, 1][..])).unwrap();
        let zeros = Array::try_from((&[0.0_f32, 0.0][..], &[2, 1][..])).unwrap();
        let quant = Linear::new_quant(packed, scales, Some(zeros), Some(b), 32, 4);
        assert_eq!(quant.arrays().len(), 4);
    }

    fn assert_quantized_forward_matches_mlx(bits: i32, raw_dtype: mlx::Dtype, rows: i32) {
        let out = 3_i32;
        let in_dim = 32_i32;
        let group_size = 32_i32;
        let w_data: Vec<f32> = (0..(out * in_dim))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
            .collect();
        let x_data: Vec<f32> = (0..(rows * in_dim))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
            .collect();
        let raw_w_f32: Array = (w_data.as_slice(), &[out, in_dim][..]).try_into().unwrap();
        let x_f32: Array = (x_data.as_slice(), &[rows, in_dim][..]).try_into().unwrap();
        let raw_w = mlx::ops::cast::astype(&raw_w_f32, raw_dtype).unwrap();
        let x = mlx::ops::cast::astype(&x_f32, raw_dtype).unwrap();
        let q = mlx::quantization::quantize(&raw_w, Some(group_size), Some(bits), "affine", None)
            .unwrap();

        let layer = Linear::new_quant(
            q[0].clone(),
            q[1].clone(),
            Some(q[2].clone()),
            None,
            group_size,
            bits,
        );
        let got = layer.forward(&x).unwrap();
        let expected = mlx::quantization::quantized_matmul(
            &x,
            &q[0],
            &q[1],
            Some(&q[2]),
            true,
            Some(group_size),
            Some(bits),
            "affine",
        )
        .unwrap();

        let got = mlx::ops::cast::astype(&got, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let expected = mlx::ops::cast::astype(&expected, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(got.len(), expected.len());
        for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() <= 0.001, "idx={idx} got={g} expected={e}");
        }
    }

    fn assert_mxfp_forward_matches_mlx(mode: QuantMode, bits: i32) {
        let out = 3_i32;
        let in_dim = 32_i32;
        let group_size = 32_i32;
        let w_data: Vec<f32> = (0..(out * in_dim))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
            .collect();
        let x_data: Vec<f32> = (0..(2 * in_dim))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
            .collect();
        let raw_w_f32: Array = (w_data.as_slice(), &[out, in_dim][..]).try_into().unwrap();
        let x_f32: Array = (x_data.as_slice(), &[2_i32, in_dim][..])
            .try_into()
            .unwrap();
        let raw_w = mlx::ops::cast::astype(&raw_w_f32, mlx::Dtype::Bfloat16).unwrap();
        let x = mlx::ops::cast::astype(&x_f32, mlx::Dtype::Bfloat16).unwrap();
        let q = mlx::quantization::quantize(
            &raw_w,
            Some(group_size),
            Some(bits),
            mode.mlx_backend_mode(),
            None,
        )
        .unwrap();
        assert_eq!(q.len(), 2, "MXFP quantization returns weight and scales");

        let layer = Linear::new_quant_with_mode(
            q[0].clone(),
            q[1].clone(),
            None,
            None,
            group_size,
            bits,
            mode,
        );
        let got = layer.forward(&x).unwrap();
        let expected = mlx::quantization::quantized_matmul(
            &x,
            &q[0],
            &q[1],
            None,
            true,
            Some(group_size),
            Some(bits),
            mode.mlx_backend_mode(),
        )
        .unwrap();

        assert_eq!(got.dtype(), mlx::Dtype::Bfloat16);
        let got = mlx::ops::cast::astype(&got, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let expected = mlx::ops::cast::astype(&expected, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(got.len(), expected.len());
        for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() <= 0.001, "idx={idx} got={g} expected={e}");
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn fp_forward_matches_manual_matmul() {
        // weight [out=2, in=3] = [[1,2,3],[4,5,6]]
        // x [batch=1, in=3] = [1,1,1]
        // y = x @ W^T = [[1+2+3, 4+5+6]] = [[6, 15]]
        let weight =
            Array::try_from((&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0][..], &[2, 3][..])).unwrap();
        let x = Array::try_from((&[1.0f32, 1.0, 1.0][..], &[1, 3][..])).unwrap();
        let layer = fp_linear(weight, None);

        let y = layer.forward(&x).expect("forward");
        let v = y.to_vec::<f32>().expect("to_vec");
        assert_eq!(v, vec![6.0, 15.0]);
        assert_eq!(y.shape().as_slice(), &[1, 2]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn fp_forward_with_bias() {
        // weight = identity [[1,0],[0,1]], x = [3, 4], bias = [10, 20]
        // y = [3*1+4*0, 3*0+4*1] + [10, 20] = [13, 24]
        let weight = Array::try_from((&[1.0f32, 0.0, 0.0, 1.0][..], &[2, 2][..])).unwrap();
        let bias = Array::try_from((&[10.0f32, 20.0][..], &[2][..])).unwrap();
        let x = Array::try_from((&[3.0f32, 4.0][..], &[1, 2][..])).unwrap();
        let layer = fp_linear(weight, Some(bias));

        let y = layer.forward(&x).expect("forward");
        let v = y.to_vec::<f32>().expect("to_vec");
        assert_abs_diff_eq!(v[0], 13.0, epsilon = 1e-6);
        assert_abs_diff_eq!(v[1], 24.0, epsilon = 1e-6);
    }

    #[test]
    #[serial(mlx_metal)]
    fn fp_dtype_preserved() {
        let weight = Array::try_from((&[1.0f32, 0.0, 0.0, 1.0][..], &[2, 2][..])).unwrap();
        let x = Array::try_from((&[1.0f32, 2.0][..], &[1, 2][..])).unwrap();
        let layer = fp_linear(weight, None);

        let y = layer.forward(&x).expect("forward");
        assert_eq!(x.dtype(), mlx::Dtype::Float32);
        assert_eq!(y.dtype(), mlx::Dtype::Float32);
    }

    #[test]
    #[serial(mlx_metal)]
    fn new_quant_round_trips_via_from_loader_shape() {
        // We cannot construct a real quantized weight from thin air without a
        // tokenizer / safetensors fixture. Instead verify the structural
        // contract: new_quant accepts the 6 fields exactly and stores them in
        // LinearImpl::Quant. Cross-check by inspecting in_features /
        // out_features which compute from the stored shapes.

        // Build a fake quantized weight matching MLX's packed layout for
        // 4-bit, group_size=64: weight shape [out, in/8] u32, scales shape
        // [out, in/64] f32, biases (zero-points) shape [out, in/64] f32.
        let out = 32_i32;
        let in_dim = 64_i32; // single q-group along input axis
        let weight_packed_dim = in_dim / 8; // 4 bits per weight, 8 weights per u32
        let weight_data = vec![0u32; (out * weight_packed_dim) as usize];
        let scales_data = vec![0.01_f32; out as usize]; // in/group_size=1
        let weight: Array = (weight_data.as_slice(), &[out, weight_packed_dim][..])
            .try_into()
            .unwrap();
        let scales: Array = (scales_data.as_slice(), &[out, 1_i32][..])
            .try_into()
            .unwrap();
        let biases: Array = (scales_data.as_slice(), &[out, 1_i32][..])
            .try_into()
            .unwrap();

        let lin = Linear::new_quant(weight, scales, Some(biases), None, 64, 4);

        assert_eq!(lin.in_features(), in_dim as usize);
        assert_eq!(lin.out_features(), out as usize);
    }

    #[test]
    fn non_power_of_two_affine_widths_recover_exact_input_features() {
        let out = 2_i32;
        let logical_in = 2560_i32;
        for bits in [5_i32, 6_i32] {
            let packed_in = logical_in * bits / 32;
            let weight = Array::zeros((out, packed_in), mlx::Dtype::Uint32).unwrap();
            let scales = Array::zeros((out, logical_in / 64), mlx::Dtype::Bfloat16).unwrap();
            let biases = Array::zeros((out, logical_in / 64), mlx::Dtype::Bfloat16).unwrap();
            let linear = Linear::new_quant(weight, scales, Some(biases), None, 64, bits);

            assert_eq!(linear.in_features(), logical_in as usize);
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn quantized_8bit_forward_matches_mlx_bfloat16() {
        assert_quantized_forward_matches_mlx(8, mlx::Dtype::Bfloat16, 2);
    }

    #[test]
    #[serial(mlx_metal)]
    fn quantized_2bit_forward_matches_mlx_float32() {
        assert_quantized_forward_matches_mlx(2, mlx::Dtype::Float32, 2);
    }

    #[test]
    #[serial(mlx_metal)]
    fn quantized_5bit_and_6bit_forward_match_mlx_bfloat16() {
        for bits in [5, 6] {
            for rows in [1, 64] {
                assert_quantized_forward_matches_mlx(bits, mlx::Dtype::Bfloat16, rows);
            }
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn mxfp4_forward_matches_native_mlx() {
        assert_mxfp_forward_matches_mlx(QuantMode::Mxfp4, 4);
    }

    #[test]
    #[serial(mlx_metal)]
    fn mxfp8_forward_matches_native_mlx() {
        assert_mxfp_forward_matches_mlx(QuantMode::Mxfp8, 8);
    }

    #[test]
    #[serial(mlx_metal)]
    fn optiq_quantized_forward_uses_independent_mode_with_affine_backend() {
        let out = 3_i32;
        let in_dim = 64_i32;
        let group_size = 64_i32;
        let bits = 4_i32;
        let w_data: Vec<f32> = (0..(out * in_dim))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.015)
            .collect();
        let x_data: Vec<f32> = (0..(2 * in_dim))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.025)
            .collect();
        let raw_w: Array = (w_data.as_slice(), &[out, in_dim][..]).try_into().unwrap();
        let x: Array = (x_data.as_slice(), &[2_i32, in_dim][..])
            .try_into()
            .unwrap();
        let q = mlx::quantization::quantize(&raw_w, Some(group_size), Some(bits), "affine", None)
            .unwrap();

        let layer = Linear::new_quant_with_mode(
            q[0].clone(),
            q[1].clone(),
            Some(q[2].clone()),
            None,
            group_size,
            bits,
            QuantMode::OptiQ,
        );
        let got = layer.forward(&x).unwrap();
        let expected = mlx::quantization::quantized_matmul(
            &x,
            &q[0],
            &q[1],
            Some(&q[2]),
            true,
            Some(group_size),
            Some(bits),
            "affine",
        )
        .unwrap();

        let got = mlx::ops::cast::astype(&got, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let expected = mlx::ops::cast::astype(&expected, mlx::Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(got.len(), expected.len());
        for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() <= 0.001, "idx={idx} got={g} expected={e}");
        }
    }
}
