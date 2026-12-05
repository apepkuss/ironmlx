//! Flash-Next math differs from the Qwen3.5 graph: grouped zero-centered
//! RMS weights, hyper-connections and L2 q/k normalization with epsilon
//! after the sum. Keep explicit stream targets and dtype transitions.
use crate::Result;
use anyhow::ensure;
use mlx::ops::binary::{add_on, divide_on, multiply_on};
use mlx::{Array, Dtype, StreamOrDevice};

fn scalar(value: f32, like: &Array, target: StreamOrDevice) -> Result<Array> {
    Ok(Array::try_from((&[value][..], ()))?.astype_on(like.dtype(), target)?)
}

/// A scalar constant cast once, at load, to the dtype its operand normally
/// has, so decode does not rebuild and recast it for every token. An operand
/// of another dtype gets the per-call cast, which yields the same value.
pub struct Scalar {
    value: f32,
    cast: Array,
}

impl Scalar {
    pub fn new(value: f32, dtype: Dtype) -> Result<Self> {
        let cast = scalar_as(value, dtype, StreamOrDevice::default())?;
        cast.eval()?;
        Ok(Self { value, cast })
    }

    fn like_on(&self, like: &Array, target: StreamOrDevice) -> Result<Array> {
        if like.dtype() == self.cast.dtype() {
            Ok(self.cast.clone())
        } else {
            scalar(self.value, like, target)
        }
    }
}

fn scalar_as(value: f32, dtype: Dtype, target: StreamOrDevice) -> Result<Array> {
    Ok(Array::try_from((&[value][..], ()))?.astype_on(dtype, target)?)
}

/// Weight of a grouped zero-centered RMS norm: `1 + checkpoint_weight` in
/// fp32, one row per group, and the fp32 epsilon. Both are built once at load;
/// they are the same values the norm used to rebuild on every call.
pub struct GroupedRms {
    gamma: Array,
    eps: Scalar,
    width: i32,
    group: i32,
}

impl GroupedRms {
    pub fn new(weight: &Array, group: i32, eps: f32) -> Result<Self> {
        ensure!(
            group > 0 && eps.is_finite() && eps > 0.0,
            "invalid grouped RMS configuration"
        );
        let shape = weight.shape();
        let width = match shape.as_slice() {
            [width] if *width > 0 && width % group == 0 => *width,
            _ => anyhow::bail!("grouped RMS weight shape mismatch"),
        };
        let target = StreamOrDevice::default();
        let raw_weight = weight.astype_on(Dtype::Float32, target)?;
        let gamma = add_on(&raw_weight, &scalar(1.0, &raw_weight, target)?, target)?
            .reshape_on([width / group, group], target)?;
        gamma.eval()?;
        Ok(Self {
            gamma,
            eps: Scalar::new(eps, Dtype::Float32)?,
            width,
            group,
        })
    }
}

/// Qwen4's small resident windows use the same fp32 reduction tree in
/// one dispatch, including the fp32 gamma multiplication before rounding.
pub(super) fn vector_grouped_rms_on(
    x: &Array,
    norm: &GroupedRms,
    target: StreamOrDevice,
) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let h = norm.group;
    let dims = x.shape();
    let groups = norm.width / h;
    if !matches!(h, 128 | 256 | 2048 | 8192)
        || x.dtype() != Dtype::Bfloat16
        || dims.as_slice().last() != Some(&norm.width)
        || (x.size() / norm.width as usize > 64 && !matches!(dims.as_slice(), [1, _, 8192]))
    {
        return grouped_residual_rms_on(x, norm, target);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_grouped_rms")
            .inputs(&["x", "gamma", "eps"])
            .outputs(&["y"])
            .ensure_row_contiguous(false)
            .source(include_str!("grouped_rms.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let epsilon = norm.eps.cast.reshape_on([1], target)?;
    let rows = i32::try_from(x.size() / h as usize)?;
    let threads = if h <= 512 { 32 } else { (h / 4).min(1024) };
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, &norm.gamma, &epsilon])
        .output_shapes(&[Shape::from(dims.as_slice())])
        .output_dtypes(&[x.dtype()])
        .template_int("H", h)
        .template_int("G", groups)
        .template_int("THREADS", threads)
        .grid(threads, rows, 1)
        .threadgroup(threads, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

pub(super) fn vector_inject_norm_on(
    x: &Array,
    branch: &Array,
    gate: &Array,
    norm: &GroupedRms,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_residual_norm")
            .inputs(&["residual", "branch", "gate", "gamma", "eps"])
            .outputs(&["written", "normalized"])
            .source(include_str!("residual_norm.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let seq = x.shape().as_slice()[1];
    let eps = norm.eps.cast.reshape_on([1], target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, branch, gate, &norm.gamma, &eps])
        .output_shapes(&[Shape::from([1, seq, 8192]), Shape::from([1, seq, 8192])])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .grid(512, seq * 4, 1)
        .threadgroup(512, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// Normalize a projected head, rotate its first 64 channels and transpose to BHSD.
pub(super) fn norm_rope_on(
    x: &Array,
    norm: &GroupedRms,
    rope: &crate::nn::Mrope,
    positions: &Array,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    pool_norm_rope_on(x, norm, rope, positions, 1, target)
}
pub(super) fn pool_norm_rope_on(
    x: &Array,
    norm: &GroupedRms,
    rope: &crate::nn::Mrope,
    positions: &Array,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let shape = x.shape();
    let &[1, raw_seq, heads, h @ (128 | 256)] = shape.as_slice() else {
        return Ok(None);
    };
    if !matches!(ratio, 1 | 4) || raw_seq % ratio != 0 || !(1..=4).contains(&(raw_seq / ratio)) {
        return Ok(None);
    }
    let seq = raw_seq / ratio;
    let Some((freq, [_, height, width])) = rope.interleaved_frequencies() else {
        return Ok(None);
    };
    if h != norm.width
        || norm.group != h
        || freq.shape().as_slice() != [32]
        || rope.head_dim() != h
        || *height > 11
        || *width > 10
        || x.dtype() != Dtype::Bfloat16
        || positions.shape().as_slice() != [3, 1, seq]
        || !matches!(
            positions.dtype(),
            Dtype::Uint32 | Dtype::Int32 | Dtype::Int64
        )
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_norm_rope")
            .inputs(&["x", "gamma", "eps", "pos", "freq"])
            .outputs(&["y"])
            .ensure_row_contiguous(false)
            .source(include_str!("qwen4_m5_norm_rope.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let eps = norm.eps.cast.reshape_on([1], target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[x, &norm.gamma, &eps, positions, freq])
        .output_shapes(&[Shape::from([1, heads, seq, h])])
        .output_dtypes(&[x.dtype()])
        .template_int("RATIO", ratio)
        .template_int("H", h)
        .template_int("HEIGHT", *height)
        .template_int("WIDTH", *width)
        .grid(32, heads, seq)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// Normalize all QSA query and key heads produced by the same short projection.
pub(super) fn qsa_rotary_on(
    inputs: [&Array; 3],
    norms: [&GroupedRms; 3],
    ropes: [&crate::nn::Mrope; 2],
    pos: &Array,
    t: StreamOrDevice,
) -> Result<Option<[Array; 3]>> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    let [q, k, index] = inputs;
    let dims = q.shape();
    let &[1, seq @ 1..=4, 16, 256] = dims.as_slice() else {
        return Ok(None);
    };
    if k.shape().as_slice() != [1, seq, 2, 256]
        || index.shape().as_slice() != [1, seq, 640]
        || pos.shape().as_slice() != [3, 1, seq]
        || inputs.iter().any(|a| a.dtype() != Dtype::Bfloat16)
        || !matches!(pos.dtype(), Dtype::Uint32 | Dtype::Int32 | Dtype::Int64)
    {
        return Ok(None);
    }
    let Some((f, [_, 11, 10])) = ropes[0].interleaved_frequencies() else {
        return Ok(None);
    };
    let Some((fi, [_, 11, 10])) = ropes[1].interleaved_frequencies() else {
        return Ok(None);
    };
    if f.size() != 32
        || fi.size() != 32
        || norms
            .iter()
            .zip([256, 256, 128])
            .any(|(n, d)| n.width != d || n.group != d)
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_rotary_qki")
            .inputs(&["q", "k", "ix", "gq", "gk", "gi", "eps", "pos", "fq", "fi"])
            .outputs(&["oq", "okey", "oi"])
            .ensure_row_contiguous(false)
            .source(include_str!("rotary_qki.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let eps = norms[0].eps.cast.reshape_on([1], t)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            q,
            k,
            index,
            &norms[0].gamma,
            &norms[1].gamma,
            &norms[2].gamma,
            &eps,
            pos,
            f,
            fi,
        ])
        .output_shapes(&[
            Shape::from([1, 16, seq, 256]),
            Shape::from([1, 2, seq, 256]),
            Shape::from([1, 4, seq, 128]),
        ])
        .output_dtypes(&[q.dtype(); 3])
        .grid(32, 22, seq)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some([out.take_at(0)?, out.take_at(0)?, out.take_at(0)?]))
}

/// Normalize every hidden-width group in fp32, apply `1 + checkpoint_weight`
/// in fp32, then cast once. Pre-adding one in BF16 loses checkpoint precision.
pub fn grouped_residual_rms_on(
    x: &Array,
    norm: &GroupedRms,
    target: StreamOrDevice,
) -> Result<Array> {
    let shape = x.shape();
    let dims = shape.as_slice();
    let (width, group) = (norm.width, norm.group);
    ensure!(
        dims.last() == Some(&width),
        "grouped RMS weight/input mismatch"
    );
    let y = x
        .astype_on(Dtype::Float32, target)?
        .reshape_on([-1, width / group, group], target)?;
    let mean = y.square_on(target)?.mean_on(-1, true, target)?;
    let inverse = add_on(&mean, &norm.eps.like_on(&mean, target)?, target)?.rsqrt_on(target)?;
    let gamma = &norm.gamma;
    Ok(
        multiply_on(&multiply_on(&y, &inverse, target)?, gamma, target)?
            .reshape_on(dims, target)?
            .astype_on(x.dtype(), target)?,
    )
}

pub fn hc_activate_on(
    projected: &Array,
    streams: &Scalar,
    target: StreamOrDevice,
) -> Result<Array> {
    let x = divide_on(projected, &streams.like_on(projected, target)?, target)?;
    Ok(multiply_on(&x, &x.sigmoid_on(target)?, target)?)
}

pub fn hc_mix_on(
    projected: &Array,
    normed: &Array,
    streams: i32,
    hidden: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    ensure!(
        streams > 1 && hidden > 0 && projected.shape() == normed.shape(),
        "hyper-connection mix shape mismatch"
    );
    let shape = normed.shape();
    let dims = shape.as_slice();
    ensure!(
        dims.last().copied() == streams.checked_mul(hidden),
        "hyper-connection width mismatch"
    );
    let mut view = dims[..dims.len() - 1].to_vec();
    view.extend([streams, hidden]);
    let gates = projected
        .sigmoid_on(target)?
        .reshape_on(view.as_slice(), target)?;
    let mixed = multiply_on(&gates, &normed.reshape_on(view.as_slice(), target)?, target)?;
    Ok(mixed.mean_on(-2, false, target)?)
}

pub fn hc_injection_gate_on(
    projected: &Array,
    streams: &Scalar,
    two: &Scalar,
    target: StreamOrDevice,
) -> Result<Array> {
    let scaled = divide_on(projected, &streams.like_on(projected, target)?, target)?;
    let gate = scaled.sigmoid_on(target)?;
    Ok(multiply_on(&gate, &two.like_on(&gate, target)?, target)?)
}

pub fn hc_inject_on(
    hyper: &Array,
    branch: &Array,
    weights: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    let hs = hyper.shape();
    let bs = branch.shape();
    let ws = weights.shape();
    let h = hs.as_slice();
    let b = bs.as_slice();
    let w = ws.as_slice();
    ensure!(
        !h.is_empty()
            && h.len() == b.len()
            && b.len() == w.len()
            && h[..h.len() - 1] == b[..b.len() - 1]
            && h[..h.len() - 1] == w[..w.len() - 1]
            && b.last().unwrap().checked_mul(*w.last().unwrap()) == h.last().copied(),
        "hyper-connection injection shape mismatch"
    );
    if crate::nn::product_stable_qmm::q1_batch_armed()
        && matches!(h, [1, 1..=4, 8192])
        && b[2] == 2048
        && w[2] == 4
        && [hyper, branch, weights]
            .iter()
            .all(|x| x.dtype() == Dtype::Bfloat16)
    {
        use std::sync::OnceLock;
        static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
        if KERNEL.get().is_none() {
            let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_m5_hc_inject")
                .inputs(&["residual", "branch", "weights"])
                .outputs(&["result"])
                .source(
                    r#"
                    const uint i = thread_position_in_grid.x;
                    const uint row = i / 8192;
                    const uint stream = i / 2048;
                    const bfloat update = weights[stream] * branch[row * 2048 + i % 2048];
                    result[i] = residual[i] + update;
                "#,
                )
                .build()?;
            let _ = KERNEL.set(kernel);
        }
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[hyper, branch, weights])
            .output_shapes(std::slice::from_ref(&hs))
            .output_dtypes(&[Dtype::Bfloat16])
            .grid(h[1] * 8192, 1, 1)
            .threadgroup(256, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok(out.take_at(0)?);
    }
    let branch = mlx::ops::shape::expand_dims_on(branch, -2, target)?;
    let weights = mlx::ops::shape::expand_dims_on(weights, -1, target)?;
    Ok(add_on(
        hyper,
        &multiply_on(&branch, &weights, target)?.reshape_on(h, target)?,
        target,
    )?)
}

/// Drafter-author contract: completed zero-based layer outputs, averaged
/// over HC streams. This deliberately does not apply the learned final mixer.
pub fn capture_hc_mean_on(
    hyper: &Array,
    streams: i32,
    hidden: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let shape = hyper.shape();
    let dims = shape.as_slice();
    ensure!(
        streams > 1 && hidden > 0 && dims.last().copied() == streams.checked_mul(hidden),
        "invalid HC capture shape"
    );
    let mut view = dims[..dims.len() - 1].to_vec();
    view.extend([streams, hidden]);
    Ok(hyper
        .reshape_on(view.as_slice(), target)?
        .mean_on(-2, false, target)?)
}

/// Scalars of the GDN q/k normalization for one head width, cast at load.
pub struct DeltaQk {
    head: i32,
    eps: Scalar,
    scale: Scalar,
}

impl DeltaQk {
    pub fn new(head: i32, dtype: Dtype) -> Result<Self> {
        ensure!(head > 0, "invalid GDN q/k head width");
        Ok(Self {
            head,
            eps: Scalar::new(1e-6, dtype)?,
            scale: Scalar::new(1.0 / (head as f32).sqrt(), dtype)?,
        })
    }
}

pub fn normalize_delta_qk_on(
    q: &Array,
    k: &Array,
    constants: &DeltaQk,
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    let head = constants.head;
    ensure!(
        q.shape().as_slice().last() == Some(&head) && k.shape().as_slice().last() == Some(&head),
        "invalid GDN q/k head width"
    );
    let normalize = |x: &Array| -> Result<Array> {
        let sum = x.square_on(target)?.sum_on(-1, true, target)?;
        let inverse =
            add_on(&sum, &constants.eps.like_on(&sum, target)?, target)?.rsqrt_on(target)?;
        Ok(multiply_on(x, &inverse, target)?)
    };
    let q = normalize(q)?;
    let scale = constants.scale.like_on(&q, target)?;
    Ok((multiply_on(&q, &scale, target)?, normalize(k)?))
}

/// GDN uses direct gamma, unlike the zero-centered HC/QSA norms.
pub fn sigmoid_gated_rms_on(
    x: &Array,
    gate: &Array,
    weight: &Array,
    eps: f32,
    target: StreamOrDevice,
) -> Result<Array> {
    sigmoid_gated_rms_impl(
        x,
        gate,
        weight,
        eps,
        target,
        crate::nn::product_stable_qmm::q1_batch_armed(),
    )
}

pub(crate) fn sigmoid_gated_rms_impl(
    x: &Array,
    gate: &Array,
    weight: &Array,
    eps: f32,
    target: StreamOrDevice,
    vector: bool,
) -> Result<Array> {
    ensure!(
        x.shape() == gate.shape(),
        "Flash GDN output gate shape mismatch"
    );
    if vector
        && matches!(x.shape().as_slice(), [1, 1..=4, 32, 128])
        && weight.shape().as_slice() == [128]
        && [x, gate, weight]
            .iter()
            .all(|a| a.dtype() == Dtype::Bfloat16)
    {
        use std::sync::OnceLock;
        static KERNEL: OnceLock<mlx::MetalKernel> = OnceLock::new();
        if KERNEL.get().is_none() {
            let kernel = mlx::MetalKernel::builder("ironmlx_qwen4_gated_rms")
                .inputs(&["x", "gate", "weight", "epsilon","sig"]).outputs(&["out"])
                .ensure_row_contiguous(false)
                .source(r#"
                    const uint lane = thread_index_in_simdgroup;
                    const uint head = threadgroup_position_in_grid.y;
                    const uint pos = threadgroup_position_in_grid.z;
                    const uint col = 4 * lane;
                    const uint xb = pos * x_strides[1] + head * x_strides[2];
                    const uint gb = pos * gate_strides[1] + head * gate_strides[2];
                    float v[4], sum = 0;
                    for (uint i = 0; i < 4; ++i) {
                        v[i] = float(x[xb + (col + i) * x_strides[3]]);
                        sum += v[i] * v[i];
                    }
                    const float inverse = metal::precise::rsqrt(simd_sum(sum) / 128.0f + epsilon[0]);
                    for (uint i = 0; i < 4; ++i) {
                        const uint d = col + i;
                        const bfloat normalized = weight[d * weight_strides[0]] * bfloat(v[i] * inverse);
                        const bfloat z = gate[gb + d * gate_strides[3]];
                        out[(pos * 32 + head) * 128 + d] = bfloat(float(normalized) * sig[as_type<ushort>(z)]);
                    }
                "#).build()?;
            let _ = KERNEL.set(kernel);
        }
        let epsilon = Array::try_from((&[eps][..], [1]))?;
        let shape = x.shape();
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                x,
                gate,
                weight,
                &epsilon,
                &activation_table(ActivationTable::F32Sigmoid, target)?,
            ])
            .output_shapes(std::slice::from_ref(&shape))
            .output_dtypes(&[x.dtype()])
            .grid(32, 32, shape.as_slice()[1])
            .threadgroup(32, 1, 1)
            .stream(target)
            .dispatch()?;
        return Ok(out.take_at(0)?);
    }
    let normed =
        mlx::fast::rms_norm_on(x, Some(weight), eps, target)?.astype_on(Dtype::Float32, target)?;
    let gate = gate.astype_on(Dtype::Float32, target)?.sigmoid_on(target)?;
    Ok(multiply_on(&normed, &gate, target)?.astype_on(x.dtype(), target)?)
}

#[derive(Clone, Copy)]
pub(crate) enum ActivationTable {
    Bf16Sigmoid,
    F32Sigmoid,
    Bf16Silu,
}

pub(crate) fn activation_table(kind: ActivationTable, t: StreamOrDevice) -> Result<Array> {
    thread_local! {static TABLES:std::cell::RefCell<Option<[Array;3]>>=const {std::cell::RefCell::new(None)};}
    TABLES.with(|slot| {
        let mut entry = slot.borrow_mut();
        if entry.is_none() {
            let values: Vec<f32> = (0u32..65536).map(|v| f32::from_bits(v << 16)).collect();
            let values = Array::try_from((values.as_slice(), [65536]))?;
            let bf = values.astype_on(mlx::Dtype::Bfloat16, t)?.sigmoid_on(t)?;
            let fp = values.sigmoid_on(t)?;
            let silu = &values.astype_on(mlx::Dtype::Bfloat16, t)? * &bf;
            mlx::transforms::eval(&[&bf, &fp, &silu])?;
            *entry = Some([bf, fp, silu]);
        }
        Ok(entry.as_ref().unwrap()[kind as usize].clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn m5_fused_rotary_preserves_grouped_norm_and_axis_positions() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let t = StreamOrDevice::Default;
        for (width, heads) in [(128, 4), (256, 16), (256, 2)] {
            let rope = crate::nn::Mrope::new_reference_power(
                width,
                10_000_000.,
                64. / width as f32,
                &[11, 11, 10],
                true,
            )?;
            let w = mlx::random::normal()
                .shape(&[width])
                .key(&mlx::random::key(155)?)
                .sample()?
                .astype(Dtype::Bfloat16)?;
            let norm = GroupedRms::new(&w, width, 1e-6)?;
            for seq in 1..=4 {
                let ids = (0..3 * (seq + 1))
                    .map(|v| 30720 + v * 17)
                    .collect::<Vec<_>>();
                let pos = Array::try_from((ids.as_slice(), [3, 1, seq + 1]))?.slice_on(
                    [0, 0, 1],
                    [3, 1, seq + 1],
                    t,
                )?;
                let x = mlx::random::normal()
                    .shape(&[1, seq, heads, width * 2])
                    .key(&mlx::random::key(seq as u64)?)
                    .sample()?
                    .astype(Dtype::Bfloat16)?
                    .slice_on([0, 0, 0, width], [1, seq, heads, 2 * width], t)?;
                let normalized =
                    grouped_residual_rms_on(&x, &norm, t)?.transpose_axes_on([0, 2, 1, 3], t)?;
                let (c, s) = rope.cos_sin(&pos)?;
                let (expected, _) = rope.apply(&normalized, &normalized, &c, &s)?;
                let actual = norm_rope_on(&x, &norm, &rope, &pos, t)?.unwrap();
                assert!(
                    actual
                        .not_equal(&expected)?
                        .astype(Dtype::Int32)?
                        .reshape([-1])?
                        .to_vec::<i32>()?
                        .into_iter()
                        .all(|v| v == 0),
                    "width {width} heads {heads} sequence {seq}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn m5_gated_recurrent_norm_matches_mlx() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let target = StreamOrDevice::Default;
        let rand = |shape: &[i32], seed| -> Result<Array> {
            Ok(mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?
                .astype(Dtype::Bfloat16)?)
        };
        for seq in 1..=4 {
            for seed in 0..8 {
                let x = rand(&[1, seq, 32, 128], seed)?;
                let gate = rand(&[1, seq, 32, 256], seed + 1)?.slice_on(
                    [0, 0, 0, 128],
                    [1, seq, 32, 256],
                    target,
                )?;
                let w = rand(&[128], 125)?;
                let expected = sigmoid_gated_rms_on(&x, &gate, &w, 1e-6, target)?;
                let _scope = crate::nn::product_stable_qmm::q1_batch_scope();
                let actual = sigmoid_gated_rms_on(&x, &gate, &w, 1e-6, target)?;
                let diff = actual
                    .not_equal(&expected)?
                    .astype(Dtype::Int32)?
                    .reshape([-1])?
                    .to_vec::<i32>()?
                    .into_iter()
                    .sum::<i32>();
                assert_eq!(diff, 0, "length={seq} seed={seed}");
            }
        }
        Ok(())
    }

    #[test]
    fn m5_grouped_norm_matches_strided_query_and_pooled_index() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let target = StreamOrDevice::Default;
        for (width, heads, groups) in [
            (128, 4, 1),
            (256, 16, 1),
            (256, 2, 1),
            (128, 1, 1),
            (2048, 1, 4),
        ] {
            let weight = mlx::random::normal()
                .shape(&[width * groups])
                .key(&mlx::random::key(123)?)
                .sample()?
                .astype(Dtype::Bfloat16)?;
            let norm = GroupedRms::new(&weight, width, 1e-6)?;
            for seq in [1, 2, 3, 4] {
                for seed in 0..16 {
                    let end = width * groups;
                    let x = mlx::random::normal()
                        .shape(&[1, seq, heads, end * 2])
                        .key(&mlx::random::key(seed)?)
                        .sample()?
                        .astype(Dtype::Bfloat16)?
                        .slice_on([0, 0, 0, 0], [1, seq, heads, end], target)?;
                    let y = vector_grouped_rms_on(&x, &norm, target)?;
                    let expected = grouped_residual_rms_on(&x, &norm, target)?;
                    let diffs = y
                        .not_equal(&expected)?
                        .reshape([-1])?
                        .astype(Dtype::Int32)?
                        .to_vec::<i32>()?
                        .into_iter()
                        .sum::<i32>();
                    assert_eq!(
                        diffs, 0,
                        "width={width} heads={heads} seq={seq} seed={seed}"
                    );
                }
            }
        }
        Ok(())
    }

    fn values(case: &serde_json::Value, field: &str) -> Vec<f32> {
        case[field]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    }
    fn array(case: &serde_json::Value, field: &str, shape: &[i32], dtype: Dtype) -> Array {
        Array::try_from((values(case, field).as_slice(), shape))
            .unwrap()
            .astype(dtype)
            .unwrap()
    }
    fn compare(case: &serde_json::Value, field: &str, actual: Array, dtype: Dtype) {
        assert_eq!(actual.dtype(), dtype, "{field} dtype");
        let a = actual
            .astype(Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let b = values(case, field);
        assert_eq!(a.len(), b.len());
        for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
            let tolerance = if dtype == Dtype::Bfloat16 {
                b.abs().max(1e-3) * 0.008
            } else {
                3e-6
            };
            assert!(
                (a - b).abs() <= tolerance,
                "{field}[{i}]: actual {a}, reference {b}, tolerance {tolerance}"
            );
        }
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn flash_components_match_pinned_mlx_vlm_reference() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qwen38_flash_next/components.json"
        )))
        .unwrap();
        for case in fixture["component_cases"].as_array().unwrap() {
            let dtype = if case["dtype"] == "float32" {
                Dtype::Float32
            } else {
                Dtype::Bfloat16
            };
            let target = StreamOrDevice::default();
            let input = array(case, "input", &[1, 2, 16], dtype);
            compare(
                case,
                "capture_mean",
                capture_hc_mean_on(&input, 4, 4, target).unwrap(),
                dtype,
            );
            compare(
                case,
                "gdn_norm_output",
                sigmoid_gated_rms_on(
                    &array(case, "q", &[1, 2, 2, 4], dtype),
                    &array(case, "k", &[1, 2, 2, 4], dtype),
                    &array(case, "gdn_norm_weight", &[4], dtype),
                    1e-6,
                    target,
                )
                .unwrap(),
                dtype,
            );
            let norm = grouped_residual_rms_on(
                &input,
                &GroupedRms::new(&array(case, "weight", &[16], dtype), 4, 1e-6).unwrap(),
                target,
            )
            .unwrap();
            compare(case, "norm_output", norm.clone(), dtype);
            compare(
                case,
                "activated_low",
                hc_activate_on(
                    &array(case, "low_projection", &[1, 2, 3], dtype),
                    &Scalar::new(4.0, dtype).unwrap(),
                    target,
                )
                .unwrap(),
                dtype,
            );
            let mixed = hc_mix_on(
                &array(case, "mix_projection", &[1, 2, 16], dtype),
                &norm,
                4,
                4,
                target,
            )
            .unwrap();
            compare(case, "mixed_output", mixed.clone(), dtype);
            let gate = hc_injection_gate_on(
                &array(case, "injection_projection", &[1, 2, 4], dtype),
                &Scalar::new(4.0, dtype).unwrap(),
                &Scalar::new(2.0, dtype).unwrap(),
                target,
            )
            .unwrap();
            compare(case, "injection_output", gate.clone(), dtype);
            compare(
                case,
                "residual_output",
                hc_inject_on(&input, &mixed, &gate, target).unwrap(),
                dtype,
            );
            let (q, k) = normalize_delta_qk_on(
                &array(case, "q", &[1, 2, 2, 4], dtype),
                &array(case, "k", &[1, 2, 2, 4], dtype),
                &DeltaQk::new(4, dtype).unwrap(),
                target,
            )
            .unwrap();
            compare(case, "q_output", q, dtype);
            compare(case, "k_output", k, dtype);
        }
    }
}
