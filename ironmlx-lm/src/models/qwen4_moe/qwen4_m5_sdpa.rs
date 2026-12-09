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

/// Whether tensor-unit prefill attends adjacent query pairs over the union of
/// their selected pages. `IRONMLX_QWEN4_QSA_PREFILL=vector` keeps the vector
/// route. The choice is fixed for the process, so every request takes the
/// same route.
fn pair_prefill() -> bool {
    static MODE: OnceLock<bool> = OnceLock::new();
    *MODE.get_or_init(|| std::env::var("IRONMLX_QWEN4_QSA_PREFILL").map_or(true, |m| m != "vector"))
}

/// For the checkpoint's four-token pages, four GQA heads reuse the same
/// K/V vector. Each head retains the pinned prefill partial order. With
/// `tensor_units`, query pairs run on the GPU tensor units instead.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    ends: &Array,
    ratio: i32,
    tensor_units: bool,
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
    let pages = if len / ratio <= super::index_scores::RADIX_BLOCK_LIMIT {
        selected.clone()
    } else {
        mlx::ops::sort::sort_on(&selected.astype_on(Dtype::Int32, target)?, -1, target)?
    };
    let ends = ends.astype_on(Dtype::Int32, target)?;
    let dispatch = if tensor_units && pair_prefill() {
        prefill_pair_on
    } else {
        prefill_vector_on
    };
    dispatch(q, k, v, &pages, &ends, target).map(Some)
}

fn prefill_vector_on(
    q: &Array,
    k: &Array,
    v: &Array,
    pages: &Array,
    ends: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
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
    let shape = q.shape();
    let seq = shape.as_slice()[2];
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let size = Array::try_from((&[k.shape().as_slice()[2]][..], [1]))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[q, k, v, pages, ends, &scale, &size])
        .output_shapes(&[shape])
        .output_dtypes(&[q.dtype()])
        .template_int("Q_LEN", seq)
        .template_int("HEADS", 4)
        .grid(1024, 4 * seq, 1)
        .threadgroup(1024, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// Two adjacent queries and the eight query heads of one KV head form the
/// 16 rows of each tensor-unit product, over the union of the two queries'
/// page selections.
const MPP: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                   using namespace mpp::tensor_ops;\n";

/// The pair kernels' shared inputs: each query pair's sorted page union
/// with its count, and the queries grouped so each product's 16 rows are
/// contiguous.
struct PairInputs {
    grouped: Array,
    union_pages: Array,
    counts: Array,
    seq: i32,
    pairs: i32,
}
fn pair_inputs_on(q: &Array, pages: &Array, target: StreamOrDevice) -> Result<PairInputs> {
    static UNION: OnceLock<MetalKernel> = OnceLock::new();
    if UNION.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_union")
            .inputs(&["pages"])
            .outputs(&["out", "counts"])
            .source(include_str!("qwen4_m5_prefill_union.metal"))
            .build()?;
        let _ = UNION.set(kernel);
    }
    let shape = q.shape();
    let seq = shape.as_slice()[2];
    let pairs = (seq + 1) / 2;
    let mut union = UNION
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[pages])
        .output_shapes(&[Shape::from([pairs, 1024]), Shape::from([pairs])])
        .output_dtypes(&[Dtype::Int32, Dtype::Int32])
        .template_int("Q_LEN", seq)
        .grid(512, pairs, 1)
        .threadgroup(512, 1, 1)
        .stream(target)
        .dispatch()?;
    let counts = union.take_at(1)?;
    let union_pages = union.take_at(0)?;
    // [pair][kv][query of the pair][head][d], so each product's 16 rows are
    // contiguous.
    let padded = if seq % 2 == 1 {
        let zeros = Array::zeros_on([1, 16, 1, 256], q.dtype(), target)?;
        mlx::ops::shape::concatenate_on(&[q, &zeros], 2, target)?
    } else {
        q.clone()
    };
    let grouped = mlx::ops::shape::transpose_axes_on(
        &padded.reshape_on([2, 8, pairs, 2, 256], target)?,
        [2, 0, 3, 1, 4],
        target,
    )?;
    let grouped = mlx::ops::shape::contiguous_on(&grouped, false, target)?;
    Ok(PairInputs {
        grouped,
        union_pages,
        counts,
        seq,
        pairs,
    })
}

fn prefill_pair_on(
    q: &Array,
    k: &Array,
    v: &Array,
    pages: &Array,
    ends: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    static ATTEND: OnceLock<MetalKernel> = OnceLock::new();
    if ATTEND.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_pair")
            .inputs(&[
                "queries", "keys", "values", "pages", "counts", "ends", "scale", "ksize",
            ])
            .outputs(&["out"])
            .header(MPP)
            .source(include_str!("qwen4_m5_prefill_pair.metal"))
            .build()?;
        let _ = ATTEND.set(kernel);
    }
    let shape = q.shape();
    let PairInputs {
        grouped,
        union_pages,
        counts,
        seq,
        pairs,
    } = pair_inputs_on(q, pages, target)?;
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let size = Array::try_from((&[k.shape().as_slice()[2]][..], [1]))?;
    let mut out = ATTEND
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&grouped, k, v, &union_pages, &counts, ends, &scale, &size])
        .output_shapes(&[shape])
        .output_dtypes(&[q.dtype()])
        .template_int("Q_LEN", seq)
        .template_int("PAIRS", pairs)
        .grid(32, 2 * pairs, 1)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// The pair kernel folded over contiguous spans of a paged history, for a
/// chunk whose rows together select more pages than one gather holds. Each
/// SIMD group keeps its online-softmax state between spans in FP32.
pub(super) struct PairSpans {
    inputs: PairInputs,
    ends: Array,
    shape: Shape,
    dtype: Dtype,
    state: [Array; 3],
    target: StreamOrDevice,
}
impl PairSpans {
    /// `None` when the pair kernel does not serve this layout, as for
    /// [`prefill_on`] without tensor units.
    pub fn begin_on(
        q: &Array,
        selected: &Array,
        ends: &Array,
        ratio: i32,
        tensor_units: bool,
        target: StreamOrDevice,
    ) -> Result<Option<Self>> {
        let shape = q.shape();
        let &[1, 16, seq, 256] = shape.as_slice() else {
            return Ok(None);
        };
        if !tensor_units
            || !pair_prefill()
            || ratio != 4
            || seq <= 1
            || q.dtype() != Dtype::Bfloat16
            || selected.shape().as_slice() != [1, seq, 512]
            || ends.shape().as_slice() != [1, seq]
        {
            return Ok(None);
        }
        let pages =
            mlx::ops::sort::sort_on(&selected.astype_on(Dtype::Int32, target)?, -1, target)?;
        let inputs = pair_inputs_on(q, &pages, target)?;
        let lanes = 2 * inputs.pairs * 32;
        let state = [
            mlx::ops::constructors::full(
                [lanes, 2],
                &Array::try_from((&[f32::NEG_INFINITY][..], [1]))?,
                Dtype::Float32,
            )?,
            Array::zeros([lanes, 2], Dtype::Float32)?,
            Array::zeros([lanes, 128], Dtype::Float32)?,
        ];
        Ok(Some(Self {
            inputs,
            ends: ends.astype_on(Dtype::Int32, target)?,
            shape,
            dtype: q.dtype(),
            state,
            target,
        }))
    }
    /// Folds history pages `[lo, hi)`; `k`/`v` hold exactly those pages
    /// (`[1, 2, (hi - lo) * 4, 256]`).
    pub fn fold(&mut self, k: &Array, v: &Array, span: (i32, i32)) -> Result<()> {
        static FOLD: OnceLock<MetalKernel> = OnceLock::new();
        if FOLD.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_pair_span")
                .inputs(&[
                    "queries", "keys", "values", "pages", "counts", "ends", "scale", "span",
                    "m_in", "l_in", "o_in",
                ])
                .outputs(&["m_out", "l_out", "o_out"])
                .header(MPP)
                .source(include_str!("qwen4_m5_prefill_pair_span.metal"))
                .build()?;
            let _ = FOLD.set(kernel);
        }
        anyhow::ensure!(
            k.shape().as_slice() == [1, 2, (span.1 - span.0) * 4, 256]
                && v.shape() == k.shape()
                && k.dtype() == self.dtype
                && v.dtype() == self.dtype,
            "invalid Qwen4 pair span layout"
        );
        let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
        let bounds = Array::try_from((&[span.0, span.1][..], [2]))?;
        let PairInputs {
            grouped,
            union_pages,
            counts,
            seq,
            pairs,
        } = &self.inputs;
        let [m, l, o] = &self.state;
        let mut out = FOLD
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                grouped,
                k,
                v,
                union_pages,
                counts,
                &self.ends,
                &scale,
                &bounds,
                m,
                l,
                o,
            ])
            .output_shapes(&[m.shape(), l.shape(), o.shape()])
            .output_dtypes(&[Dtype::Float32, Dtype::Float32, Dtype::Float32])
            .template_int("Q_LEN", *seq)
            .template_int("PAIRS", *pairs)
            .grid(32, 2 * pairs, 1)
            .threadgroup(32, 1, 1)
            .stream(self.target)
            .dispatch()?;
        self.state = [out.take_at(0)?, out.take_at(0)?, out.take_at(0)?];
        Ok(())
    }
    pub fn state(&self) -> [&Array; 3] {
        [&self.state[0], &self.state[1], &self.state[2]]
    }
    pub fn finish(self) -> Result<Array> {
        static FINISH: OnceLock<MetalKernel> = OnceLock::new();
        if FINISH.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_pair_finish")
                .inputs(&["l_in", "o_in"])
                .outputs(&["out"])
                .source(include_str!("qwen4_m5_prefill_pair_finish.metal"))
                .build()?;
            let _ = FINISH.set(kernel);
        }
        let mut out = FINISH
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[&self.state[1], &self.state[2]])
            .output_shapes(&[self.shape])
            .output_dtypes(&[self.dtype])
            .template_int("Q_LEN", self.inputs.seq)
            .template_int("PAIRS", self.inputs.pairs)
            .grid(32, 2 * self.inputs.pairs, 1)
            .threadgroup(32, 1, 1)
            .stream(self.target)
            .dispatch()?;
        Ok(out.take_at(0)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn bf16(values: Vec<f32>, shape: &[i32]) -> Array {
        Array::try_from((values.as_slice(), shape))
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap()
    }

    /// The pair route reorders the dot-product and softmax sums and rounds
    /// softmax weights to fp16, so it is compared within that rounding of the
    /// vector route, including odd query counts, including queries
    /// that see fewer than 512 complete pages, sentinel pages and
    /// the open page after the selection. Both routes are Qwen4's M5 path,
    /// so the comparison needs the tensor units that path is enabled on.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn pair_prefill_matches_vector_prefill() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        for (len, seq) in [(1300, 96), (1301, 95), (6000, 64)] {
            let offset = len - seq;
            let q = bf16(noise(16 * seq as usize * 256, 1), &[1, 16, seq, 256]);
            let k = bf16(noise(2 * len as usize * 256, 2), &[1, 2, len, 256]);
            let v = bf16(noise(2 * len as usize * 256, 3), &[1, 2, len, 256]);
            let mut pages = Vec::with_capacity(seq as usize * 512);
            let mut ends = Vec::with_capacity(seq as usize);
            for t in 0..seq {
                let end = offset + t + 1;
                ends.push(end);
                let complete = end / 4;
                let step = (complete as f32 / 512.0).max(1.0);
                let mut row: Vec<i32> = (0..512)
                    .map(|i| (i as f32 * step) as i32)
                    .filter(|&p| p < complete)
                    .collect();
                row.dedup();
                row.resize(512, -1);
                row.sort_unstable();
                pages.extend(row);
            }
            let pages = Array::try_from((pages.as_slice(), [1, seq, 512]))?;
            let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
            let vector = prefill_vector_on(&q, &k, &v, &pages, &ends, target)?
                .astype(Dtype::Float32)?
                .to_vec::<f32>()?;
            let pair = prefill_pair_on(&q, &k, &v, &pages, &ends, target)?
                .astype(Dtype::Float32)?
                .to_vec::<f32>()?;
            assert!(vector.iter().all(|x| x.is_finite()));
            let (mut worst, mut total) = (0f32, 0f64);
            for (a, b) in vector.iter().zip(&pair) {
                let d = (a - b).abs();
                worst = worst.max(d);
                total += f64::from(d);
            }
            let mean = total / vector.len() as f64;
            assert!(
                worst <= 4e-3 && mean <= 5e-5,
                "len {len}: max {worst}, mean {mean}"
            );
        }
        Ok(())
    }

    /// Folding the pair kernel over history spans matches it over the whole
    /// history: exactly with one span, and within its per-tile rounding when
    /// span edges regroup the keys, including an edge inside the chunk's own
    /// pages, so some rows' open page sits in a middle span.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn pair_spans_match_pair_prefill() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        for (len, seq) in [(6000, 64), (6001, 63)] {
            let offset = len - seq;
            let q = bf16(noise(16 * seq as usize * 256, 1), &[1, 16, seq, 256]);
            let k = bf16(noise(2 * len as usize * 256, 2), &[1, 2, len, 256]);
            let v = bf16(noise(2 * len as usize * 256, 3), &[1, 2, len, 256]);
            let mut pages = Vec::with_capacity(seq as usize * 512);
            let mut ends = Vec::with_capacity(seq as usize);
            for t in 0..seq {
                let end = offset + t + 1;
                ends.push(end);
                let complete = end / 4;
                let step = complete as f32 / 512.0;
                let mut row: Vec<i32> = (0..512).map(|i| (i as f32 * step) as i32).collect();
                row.dedup();
                row.resize(512, -1);
                // Unsorted, as the indexer leaves them.
                row.rotate_left(t as usize * 7 % 512);
                pages.extend(row);
            }
            let pages = Array::try_from((pages.as_slice(), [1, seq, 512]))?;
            let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
            let whole = prefill_pair_on(&q, &k, &v, &pages, &ends, target)?
                .astype(Dtype::Float32)?
                .to_vec::<f32>()?;
            let total = (len + 3) / 4;
            for width in [total, 497] {
                let mut spans = PairSpans::begin_on(&q, &pages, &ends, 4, true, target)?
                    .expect("pair spans serve this layout");
                for lo in (0..total).step_by(width as usize) {
                    let hi = (lo + width).min(total);
                    // A partial last page is zero-padded, as a paged gather holds it.
                    let cut = |a: &Array| -> Result<Array> {
                        let part =
                            a.slice(&[0, 0, lo * 4, 0][..], &[1, 2, (hi * 4).min(len), 256][..])?;
                        let pad = hi * 4 - (hi * 4).min(len);
                        Ok(if pad == 0 {
                            part
                        } else {
                            mlx::ops::shape::concatenate(
                                &[&part, &Array::zeros([1, 2, pad, 256], Dtype::Bfloat16)?],
                                2,
                            )?
                        })
                    };
                    spans.fold(&cut(&k)?, &cut(&v)?, (lo, hi))?;
                }
                let folded = spans.finish()?.astype(Dtype::Float32)?.to_vec::<f32>()?;
                assert!(folded.iter().all(|x| x.is_finite()));
                if width == total {
                    assert_eq!(
                        whole, folded,
                        "len {len}: one span must match the whole kernel"
                    );
                    continue;
                }
                let (mut worst, mut sum) = (0f32, 0f64);
                for (a, b) in whole.iter().zip(&folded) {
                    let d = (a - b).abs();
                    worst = worst.max(d);
                    sum += f64::from(d);
                }
                let mean = sum / whole.len() as f64;
                assert!(
                    worst <= 4e-3 && mean <= 5e-5,
                    "len {len}: max {worst}, mean {mean}"
                );
            }
        }
        Ok(())
    }
}
