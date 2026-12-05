//! B1 decode of the Qwen4 sigmoid-gated linear attention recurrence.
use super::*;
use crate::models::flash_core::math::ActivationTable;

impl GatedDeltaNet {
    pub(crate) fn qwen4_single_token(
        &self,
        x: &Array,
        conv: &Array,
        state: &Array,
        t: StreamOrDevice,
    ) -> Result<Option<Vec<Array>>> {
        let GatedDeltaInputProjections::Fused { projection, .. } = &self.input_projections else {
            return Ok(None);
        };
        if x.shape().as_slice() != [1, 1, 2048]
            || x.dtype() != Dtype::Bfloat16
            || conv.shape().as_slice() != [1, 3, 8192]
            || state.shape().as_slice() != [1, 32, 128, 128]
            || self.conv1d.bias().is_some()
            || self.conv1d.weight().shape().as_slice() != [8192, 4, 1]
            || state.dtype() != Dtype::Float32
            || [conv, self.conv1d.weight(), &self.dt_bias, &self.a_log]
                .iter()
                .any(|v| v.dtype() != Dtype::Bfloat16)
            || projection.out_features() != 12352
        {
            return Ok(None);
        }
        let p = projection.forward_on(x, t)?;
        use std::sync::OnceLock;
        static PRE: OnceLock<MetalKernel> = OnceLock::new();
        static REC: OnceLock<MetalKernel> = OnceLock::new();
        if PRE.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_token_conv")
                .inputs(&["proj", "history", "w", "dt", "alog", "silu"])
                .outputs(&["q", "k", "value", "decay", "beta", "next_history"])
                .header(crate::nn::gdn_prep::HEADER)
                .source(include_str!("../../models/qwen4_moe/ordinary_gdn.metal"))
                .build()?;
            let _ = PRE.set(kernel);
        }
        if REC.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_token_delta")
                .inputs(&["q", "k", "value", "decay", "beta", "previous"])
                .outputs(&["y", "next"])
                .source(include_str!(
                    "../../models/qwen4_moe/ordinary_recurrent.metal"
                ))
                .build()?;
            let _ = REC.set(kernel);
        }
        let mut prep = PRE
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                &p,
                conv,
                self.conv1d.weight(),
                &self.dt_bias,
                &self.a_log,
                &crate::models::flash_core::math::activation_table(ActivationTable::Bf16Silu, t)?,
            ])
            .output_shapes(&[
                Shape::from([16, 128]),
                Shape::from([16, 128]),
                Shape::from([32, 128]),
                Shape::from([32]),
                Shape::from([32]),
                conv.shape(),
            ])
            .output_dtypes(&[
                Dtype::Bfloat16,
                Dtype::Bfloat16,
                Dtype::Bfloat16,
                Dtype::Float32,
                Dtype::Bfloat16,
                Dtype::Bfloat16,
            ])
            .grid(64 * 32, 1, 1)
            .threadgroup(32, 1, 1)
            .stream(t)
            .dispatch()?;
        let q = prep.take_at(0)?;
        let k = prep.take_at(0)?;
        let v = prep.take_at(0)?;
        let g = prep.take_at(0)?;
        let b = prep.take_at(0)?;
        let next_conv = prep.take_at(0)?;
        let mut updated = REC
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[&q, &k, &v, &g, &b, state])
            .output_shapes(&[Shape::from([1, 1, 32, 128]), state.shape()])
            .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
            .grid(32, 128, 32)
            .threadgroup(32, 8, 1)
            .stream(t)
            .dispatch()?;
        let y = updated.take_at(0)?;
        let next = updated.take_at(0)?;
        let z = p
            .slice_on([0, 0, 8192], [1, 1, 12288], t)?
            .reshape_on([1, 1, 32, 128], t)?;
        let y = crate::models::flash_core::math::sigmoid_gated_rms_impl(
            &y,
            &z,
            self.norm.weight(),
            self.cfg.rms_norm_eps,
            t,
            true,
        )?
        .reshape_on([1, 1, 4096], t)?;
        Ok(Some(vec![
            self.out_proj.forward_on(&y, t)?,
            next_conv,
            next,
        ]))
    }
}
