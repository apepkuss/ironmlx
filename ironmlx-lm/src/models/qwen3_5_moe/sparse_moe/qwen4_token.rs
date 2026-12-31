//! Single-token Qwen4 routed and shared experts, including the residual update.
use super::*;
use crate::models::flash_core::math::ActivationTable;

impl SparseMoeBlock {
    pub(crate) fn forward_qwen4_token(
        &self,
        branch: &crate::models::flash_core::math::HyperBranch,
        t: StreamOrDevice,
        layer: i32,
    ) -> Result<Array> {
        let x = &branch.input;
        let fallback = || branch.combine_on(&self.forward_on(x, t, layer)?, t);
        let (Some(r), Some(router)) = (&self.routed, &self.router_gate) else {
            return fallback();
        };
        let GateUpPath::Split { gate, up } = &r.gate_up else {
            return fallback();
        };
        if ![&gate.meta, &up.meta, &r.down_meta]
            .iter()
            .all(|m| m.mode == crate::core::QuantMode::Affine && m.bits == 4 && m.group_size == 64)
            || x.dtype() != mlx::Dtype::Bfloat16
            || x.shape().as_slice() != [1, 1, 2048]
            || gate.weight.shape().as_slice() != [256, 512, 256]
            || up.weight.shape() != gate.weight.shape()
            || r.down_weight.shape().as_slice() != [256, 2048, 64]
        {
            return fallback();
        }
        let (Some(gb), Some(ub), Some(db)) = (&gate.biases, &up.biases, &r.down_biases) else {
            return fallback();
        };
        let (Some(shared), Some(shared_route)) = (&self.shared_expert, &self.shared_expert_gate)
        else {
            return fallback();
        };
        let [Some(sg), Some(su), Some(sd)] =
            shared.separate_projections().map(Linear::quantized_parts)
        else {
            return fallback();
        };
        if [
            gate.scales.dtype(),
            up.scales.dtype(),
            r.down_scales.dtype(),
            gb.dtype(),
            ub.dtype(),
            db.dtype(),
        ]
        .iter()
        .any(|&dt| dt != mlx::Dtype::Bfloat16)
            || self.num_experts_per_tok != 8
            || ![&sg, &su, &sd].iter().all(|p| {
                p.bits == 8
                    && p.group_size == 128
                    && p.mode == crate::core::QuantMode::Affine
                    && p.scales.dtype() == mlx::Dtype::Bfloat16
                    && p.bias.is_none()
                    && p.biases.is_some()
            })
            || sg.weight.shape().as_slice() != [512, 512]
            || su.weight.shape() != sg.weight.shape()
            || sd.weight.shape().as_slice() != [2048, 128]
        {
            return fallback();
        }
        let flat = x.reshape_on([1, 2048], t)?;
        let Some(route) = shared_route.quantized_parts() else {
            return fallback();
        };
        let Some(route_bias) = route.biases else {
            return fallback();
        };
        if route.bits != 8
            || route.group_size != 64
            || route.mode != crate::core::QuantMode::Affine
            || route.weight.shape().as_slice() != [1, 512]
            || route.scales.dtype() != mlx::Dtype::Bfloat16
            || route_bias.dtype() != mlx::Dtype::Bfloat16
            || route.bias.is_some()
        {
            return fallback();
        }
        let logits = router.forward_on(x, t)?.reshape_on([1, 256], t)?;
        let (scores, ids) =
            router_topk_scores_and_indices(&logits, 8, 256, self.norm_topk_prob, false, t)?;
        use mlx::{Dtype, MetalKernel, Shape};
        static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
        if KERNEL.get().is_none() {
            let f = MetalKernel::builder("ironmlx_qwen4_routed_vector")
                .inputs(&[
                    "x",
                    "ids",
                    "wg",
                    "sg",
                    "bg",
                    "wu",
                    "su",
                    "bu",
                    "swg",
                    "ssg",
                    "sbg",
                    "swu",
                    "ssu",
                    "sbu",
                    "silu",
                    "scores",
                    "rw",
                    "rs",
                    "rb",
                    "sig",
                    "residual",
                    "injection",
                ])
                .outputs(&["out"])
                .source(include_str!("../../qwen4_moe/ordinary_experts.metal"))
                .build()?;
            let _ = KERNEL.set(f);
        }
        let silu = crate::models::flash_core::math::activation_table(ActivationTable::Bf16Silu, t)?;
        let sig =
            crate::models::flash_core::math::activation_table(ActivationTable::Bf16Sigmoid, t)?;
        let run = |x: &Array,
                   g: [&Array; 3],
                   u: [&Array; 3],
                   s: [&Array; 3],
                   v: [&Array; 3],
                   n: i32,
                   k: i32,
                   gate: bool|
         -> Result<Array> {
            let rows = 1;
            let groups = 4;
            Ok(KERNEL
                .get()
                .unwrap()
                .dispatch_builder()
                .inputs(&[
                    x,
                    &ids,
                    g[0],
                    g[1],
                    g[2],
                    u[0],
                    u[1],
                    u[2],
                    s[0],
                    s[1],
                    s[2],
                    v[0],
                    v[1],
                    v[2],
                    &silu,
                    &scores,
                    route.weight,
                    route.scales,
                    route_bias,
                    &sig,
                    &branch.residual,
                    &branch.injection,
                ])
                .output_shapes(&[Shape::from(if gate {
                    [1, 1, 9 * n + 1]
                } else {
                    [1, 1, 8192]
                })])
                .output_dtypes(&[Dtype::Bfloat16])
                .template_int("K", k)
                .template_int("N", n)
                .template_int("GATE", i32::from(gate))
                .template_int("ROWS", rows)
                .template_int("SG", groups)
                .grid(
                    if gate {
                        n * 32 / rows
                    } else {
                        n * 32 * 9 / rows
                    },
                    if gate { 9 } else { 1 },
                    1,
                )
                .threadgroup(32 * if gate { groups } else { 9 }, 1, 1)
                .stream(t)
                .dispatch()?
                .take_at(0)?)
        };
        let act = run(
            &flat,
            [&gate.weight, &gate.scales, gb],
            [&up.weight, &up.scales, ub],
            [sg.weight, sg.scales, sg.biases.unwrap()],
            [su.weight, su.scales, su.biases.unwrap()],
            512,
            2048,
            true,
        )?;
        let dw = [&r.down_weight, &r.down_scales, db];
        let shared_down = [sd.weight, sd.scales, sd.biases.unwrap()];
        run(&act, dw, dw, shared_down, shared_down, 2048, 512, false)
    }
}
