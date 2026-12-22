//! Routed experts of a short prefill chunk on the M5 tensor units.
//!
//! MLX multiplies a chunk's sorted routes as one matrix per expert from four
//! routes an expert up, and one route at a time below that, which reads an
//! expert's weights again for every row that picked it. Here the routes are
//! cut into tiles of up to 32 rows of one expert, so short prompts read each
//! expert about once, and a tile multiplies by its expert's weights rebuilt
//! as halves 32 inputs at a time. Longer chunks keep MLX's route, which is as
//! fast there.
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// Widest chunk the tiles beat MLX's gathered products at on an M5 Max.
pub(crate) const MAX_ROWS: i32 = 256;
const HEADER: &str = include_str!("qwen4_m5_rows_header.metal");
const EXPERTS: i32 = 256;

fn kernel<'a>(
    slot: &'a OnceLock<MetalKernel>,
    name: &str,
    inputs: &[&str],
    output: &str,
    header: &str,
    source: &str,
) -> Result<&'a MetalKernel> {
    if slot.get().is_none() {
        let built = MetalKernel::builder(name)
            .inputs(inputs)
            .outputs(&[output])
            .header(header)
            .source(source)
            .build()?;
        let _ = slot.set(built);
    }
    Ok(slot.get().unwrap())
}

/// The weighted sum `[rows, 2048]` of each row's eight experts. Projections
/// are `[256, outputs, ...]` affine4 group-64 triplets. `None` for layouts
/// the kernels do not take.
pub(crate) fn routed_on(
    x: &Array,
    ids: &Array,
    scores: &Array,
    gate: [&Array; 3],
    up: [&Array; 3],
    down: [&Array; 3],
    t: StreamOrDevice,
) -> Result<Option<Array>> {
    use super::math::{activation_table, ActivationTable};
    let &[rows, 2048] = x.shape().as_slice() else {
        return Ok(None);
    };
    let layout = |p: &[&Array; 3], outputs: i32, inputs: i32| {
        p[0].shape().as_slice() == [EXPERTS, outputs, inputs / 8]
            && p[0].dtype() == Dtype::Uint32
            && p[1..].iter().all(|a| {
                a.shape().as_slice() == [EXPERTS, outputs, inputs / 64]
                    && a.dtype() == Dtype::Bfloat16
            })
    };
    if !(1..=MAX_ROWS).contains(&rows)
        || x.dtype() != Dtype::Bfloat16
        || ids.shape().as_slice() != [rows, 8]
        || ids.dtype() != Dtype::Uint32
        || scores.shape().as_slice() != [rows, 8]
        || scores.dtype() != Dtype::Bfloat16
        || !layout(&gate, 512, 2048)
        || !layout(&up, 512, 2048)
        || !layout(&down, 2048, 512)
    {
        return Ok(None);
    }
    let routes = rows * 8;
    let flat = ids.reshape_on([routes], t)?;
    let order = mlx::ops::sort::argsort_on(&flat, -1, t)?.astype_on(Dtype::Uint32, t)?;
    let sorted = flat.take_on(&order, 0, t)?;
    static GATHER: OnceLock<MetalKernel> = OnceLock::new();
    if GATHER.get().is_none() {
        let built = MetalKernel::builder("ironmlx_qwen4_m5_routes_gather")
            .inputs(&["x", "order"])
            .outputs(&["rows"])
            .source(
                "const uint c = thread_position_in_grid.x * 8, r = thread_position_in_grid.y;
                 const uint token = order[r] / 8;
                 *reinterpret_cast<device vec<bfloat, 8> *>(rows + r * 2048 + c) =
                     *reinterpret_cast<const device vec<bfloat, 8> *>(x + token * 2048 + c);",
            )
            .build()?;
        let _ = GATHER.set(built);
    }
    let mut out = GATHER
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, &order])
        .output_shapes(&[Shape::from([routes, 2048])])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(256, routes, 1)
        .threadgroup(256, 1, 1)
        .stream(t)
        .dispatch()?;
    let gathered = out.take_at(0)?;

    static PLAN: OnceLock<MetalKernel> = OnceLock::new();
    let tiles = EXPERTS.min(routes) + routes / 32;
    let plan = kernel(
        &PLAN,
        "ironmlx_qwen4_m5_routes_plan",
        &["ids"],
        "tiles",
        "",
        include_str!("qwen4_m5_routes_plan.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&sorted])
    .output_shapes(&[Shape::from([tiles, 3])])
    .output_dtypes(&[Dtype::Uint32])
    .grid(EXPERTS, 1, 1)
    .threadgroup(EXPERTS, 1, 1)
    .stream(t)
    .dispatch()?
    .take_at(0)?;

    static GATE_UP: OnceLock<MetalKernel> = OnceLock::new();
    let silu = activation_table(ActivationTable::Bf16Silu, t)?;
    let activation = kernel(
        &GATE_UP,
        "ironmlx_qwen4_m5_routes_gate_up",
        &["x", "tiles", "gw", "gs", "gb", "uw", "us", "ub", "silu"],
        "act",
        HEADER,
        include_str!("qwen4_m5_routes_gateup.metal"),
    )?
    .dispatch_builder()
    .inputs(&[
        &gathered, &plan, gate[0], gate[1], gate[2], up[0], up[1], up[2], &silu,
    ])
    .output_shapes(&[Shape::from([routes, 512])])
    .output_dtypes(&[Dtype::Bfloat16])
    .grid(512, tiles, 1)
    .threadgroup(128, 1, 1)
    .stream(t)
    .dispatch()?
    .take_at(0)?;

    static DOWN: OnceLock<MetalKernel> = OnceLock::new();
    let weighted = kernel(
        &DOWN,
        "ironmlx_qwen4_m5_routes_down",
        &["act", "routes", "tiles", "w", "s", "bias", "scores"],
        "y",
        HEADER,
        include_str!("qwen4_m5_routes_down.metal"),
    )?
    .dispatch_builder()
    .inputs(&[
        &activation,
        &order,
        &plan,
        down[0],
        down[1],
        down[2],
        &scores.reshape_on([routes], t)?,
    ])
    .output_shapes(&[Shape::from([routes, 2048])])
    .output_dtypes(&[Dtype::Bfloat16])
    .grid(2048, tiles, 1)
    .threadgroup(128, 1, 1)
    .stream(t)
    .dispatch()?
    .take_at(0)?;

    static SUM: OnceLock<MetalKernel> = OnceLock::new();
    let mut out = kernel(
        &SUM,
        "ironmlx_qwen4_m5_routes_sum",
        &["x"],
        "y",
        "",
        "const uint c = thread_position_in_grid.x * 4, row = thread_position_in_grid.y;
         bfloat4 z = bfloat4(0);
         for (uint s = 0; s < 8; ++s)
           z = bfloat4(z + *reinterpret_cast<const device bfloat4 *>(x + (row * 8 + s) * 2048 + c));
         *reinterpret_cast<device bfloat4 *>(y + row * 2048 + c) = z;",
    )?
    .dispatch_builder()
    .inputs(&[&weighted])
    .output_shapes(&[Shape::from([rows, 2048])])
    .output_dtypes(&[Dtype::Bfloat16])
    .grid(512, rows, 1)
    .threadgroup(256, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(Some(out.take_at(0)?))
}
