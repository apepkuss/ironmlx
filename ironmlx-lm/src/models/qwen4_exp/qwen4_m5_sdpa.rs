//! Resident indexed attention for short Qwen4 MoE verifier windows.
//! Keep each key in the same partial as a single query of its logical length.
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

fn kernel() -> Result<&'static MetalKernel> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(kernel) = SLOT.get() {
        return Ok(kernel);
    }
    let built = MetalKernel::builder("ironmlx_qwen4_m5_resident_sdpa")
        .inputs(&[
            "queries", "prefix_k", "prefix_v", "keys", "values", "flags", "offset", "scale",
        ])
        .outputs(&["partials", "sums", "maxs"])
        .ensure_row_contiguous(false)
        .source(include_str!("qwen4_m5_sdpa.metal"))
        .build()?;
    let _ = SLOT.set(built);
    Ok(SLOT.get().unwrap())
}

/// Build one bitmap per Q1 partial class. Consecutive logical pages that
/// share a partial are visited in increasing order, including the open page.
fn page_flags_on(
    selected: &Array,
    start: &Array,
    seq: i32,
    n: i32,
    ratio: i32,
    end: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_qwen4_m5_page_flags")
            .inputs(&["pages","offset"]).outputs(&["flags"])
            .source(r#"
            uint pos = threadgroup_position_in_grid.y;
            uint word = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            threadgroup atomic_uint bits[CLASSES];
            for (uint i=lane; i<CLASSES; i+=128) atomic_store_explicit(&bits[i],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int end = offset[0] + int(pos) + 1;
            // Include the open page. Its invisible suffix is checked in SDPA.
            for (int i=int(lane); i<=pages_shape[2]; i+=128) {
                int p = i == pages_shape[2] ? (end%RATIO ? end/RATIO : -1) : pages[pos*pages_shape[2]+i];
                if (p >= 0 && uint(p)/CLASSES/32 == word) {
                    atomic_fetch_or_explicit(&bits[uint(p)%CLASSES],1u<<((uint(p)/CLASSES)%32),memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i=lane; i<CLASSES; i+=128)
                flags[(pos*WORDS+word)*CLASSES+i]=atomic_load_explicit(&bits[i],memory_order_relaxed);
            "#)
            .build()?;
        let _ = SLOT.set(built);
    }
    let words = (end - 1) / (n * 32) + 1;
    let mut output = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[selected, start])
        .output_shapes(&[Shape::from([seq, words, n / ratio])])
        .output_dtypes(&[Dtype::Uint32])
        .template_int("CLASSES", n / ratio)
        .template_int("RATIO", ratio)
        .template_int("WORDS", words)
        .grid(128 * words, seq, 1)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(output.take_at(0)?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resident_on(
    q: &Array,
    gate: &Array,
    prefix: &(Array, Array),
    k: &Array,
    v: &Array,
    selected: &Array,
    ready_flags: Option<&Array>,
    offset: i32,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    let shape = q.shape();
    let &[1, heads @ 16, seq @ 1..=4, d @ 256] = shape.as_slice() else {
        return Ok(None);
    };
    let end = offset + seq;
    if q.dtype() != Dtype::Bfloat16
        || k.shape().as_slice() != [1, 2, end - prefix.0.shape().as_slice()[2], d]
        || v.shape() != k.shape()
        || offset < 2048
    {
        return Ok(None);
    }
    let n = super::indexed_sdpa::blocks(end as usize)? as i32;
    if seq > 1 && super::indexed_sdpa::blocks((offset + 1) as usize)? as i32 != n {
        return Ok(None);
    }
    if n % ratio != 0 {
        return Ok(None);
    }
    let start = Array::try_from((&[offset][..], [1]))?;
    let flags = match ready_flags {
        Some(flags) => flags.clone(),
        None => page_flags_on(selected, &start, seq, n, ratio, end, target)?,
    };
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let mut outputs = kernel()?
        .dispatch_builder()
        .inputs(&[q, &prefix.0, &prefix.1, k, v, &flags, &start, &scale])
        .output_shapes(&[
            Shape::from([heads, seq, n, d]),
            Shape::from([heads, seq, n]),
            Shape::from([heads, seq, n]),
        ])
        .output_dtypes(&[q.dtype(), Dtype::Float32, Dtype::Float32])
        .template_dtype("T", q.dtype())
        .template_int("D", d)
        .template_int("GQA", 8)
        .template_int("BLOCKS", n)
        .template_int("RATIO", ratio)
        .grid(32 * seq, heads / 2, n)
        .threadgroup(32, 4, 1)
        .stream(target)
        .dispatch()?;
    let part = outputs.take_at(0)?;
    let sums = outputs.take_at(0)?;
    let maxs = outputs.take_at(0)?;
    static FINAL: OnceLock<MetalKernel> = OnceLock::new();
    if FINAL.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_attention_gate")
            .inputs(&["partials", "sums", "maxs", "gate"])
            .outputs(&["out"])
            .ensure_row_contiguous(false)
            .source(include_str!("qwen4_m5_sdpa_gate.metal"))
            .build()?;
        let _ = FINAL.set(kernel);
    }
    let mut out = FINAL
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&part, &sums, &maxs, gate])
        .template_int("BLOCKS", n)
        .output_shapes(&[Shape::from([1, seq, heads * d])])
        .output_dtypes(&[q.dtype()])
        .template_dtype("T", q.dtype())
        .template_int("D", d)
        .grid(128 * (d / 32), heads, seq)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

/// For the checkpoint's four-token pages, four GQA heads reuse the same
/// K/V vector. Each head retains the pinned prefill partial order.
pub(super) fn prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    ends: &Array,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    let shape = q.shape();
    let &[1, 16, seq, 256] = shape.as_slice() else {
        return Ok(None);
    };
    let ks = k.shape();
    let &[1, 2, len, 256] = ks.as_slice() else {
        return Ok(None);
    };
    if ratio != 4
        || seq <= 1
        || q.dtype() != Dtype::Bfloat16
        || v.shape() != ks
        || k.dtype() != q.dtype()
        || v.dtype() != q.dtype()
        || selected.shape().as_slice() != [1, seq, 512]
        || ends.shape().as_slice() != [1, seq]
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill")
            .inputs(&[
                "queries", "keys", "values", "blocks", "ends", "scale", "ksize",
            ])
            .outputs(&["out"])
            .source(include_str!("qwen4_m5_prefill.metal"))
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let pages = if len / ratio <= super::index_scores::radix_block_limit(seq, false) {
        selected.clone()
    } else {
        mlx::ops::sort::sort_on(&selected.astype_on(Dtype::Int32, target)?, -1, target)?
    };
    let ends = ends.astype_on(Dtype::Int32, target)?;
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let size = Array::try_from((&[len][..], [1]))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[q, k, v, &pages, &ends, &scale, &size])
        .output_shapes(&[shape])
        .output_dtypes(&[q.dtype()])
        .template_int("Q_LEN", seq)
        .template_int("HEADS", 4)
        .grid(1024, 4 * seq, 1)
        .threadgroup(1024, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}
