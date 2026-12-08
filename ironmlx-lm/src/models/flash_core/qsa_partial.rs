//! Sparse QSA prefill over one contiguous span of history pages, carrying the
//! online-softmax state (row maximum, normalizer, unnormalized output) from
//! span to span. A long history is then read once per prefill chunk, span by
//! span, instead of once per group of query rows.
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// SIMD groups per (row, head). 512 threads fit every Apple GPU's limit.
const SIMD_GROUPS: i32 = 16;

const SOURCE: &str = r#"
    constexpr int BN = 16;
    constexpr int PER = D_SIZE / 32;
    constexpr float LOWEST = -3.4028234663852886e38f;
    threadgroup float span_max[BN];
    threadgroup float span_sum[BN];
    threadgroup float span_out[BN * D_SIZE];

    uint row = threadgroup_position_in_grid.y;
    int group = int(simdgroup_index_in_threadgroup);
    int lane = int(thread_index_in_simdgroup);
    int query = int(row % Q_LEN);
    int head = int(row / Q_LEN);
    int kv_head = head / GQA_FACTOR;
    int key_length = int(k_size[0]);
    int lo = int(span[0]);
    int hi = int(span[1]);
    int end = int(query_ends[query]);
    int complete = end / BLOCK_SIZE;
    int upper = min(hi, complete);

    // Selections are sorted ascending (sentinels first): the blocks inside
    // [lo, upper) are one contiguous run of slots.
    const device int* picks = block_indices + query * TOPK_BLOCKS;
    int a = 0;
    int b = TOPK_BLOCKS;
    while (a < b) {
        int m = (a + b) / 2;
        if (picks[m] < lo) { a = m + 1; } else { b = m; }
    }
    int first = a;
    b = TOPK_BLOCKS;
    while (a < b) {
        int m = (a + b) / 2;
        if (picks[m] < upper) { a = m + 1; } else { b = m; }
    }
    int selected = (a - first) * BLOCK_SIZE;
    // The incomplete block holding the query is attended up to the query.
    int partial = (complete >= lo && complete < hi) ? end - complete * BLOCK_SIZE : 0;

    float q[PER];
    float o[PER];
    const device T* qptr = queries + (head * Q_LEN + query) * D_SIZE + lane * PER;
    float s = scale[0];
    for (int i = 0; i < PER; ++i) {
        q[i] = s * float(qptr[i]);
        o[i] = 0;
    }
    float best = LOWEST;
    float total = 0;
    for (int j = group; j < selected + partial; j += BN) {
        int block = j < selected ? picks[first + j / BLOCK_SIZE] : complete;
        int offset = j < selected ? j % BLOCK_SIZE : j - selected;
        int key = (block - lo) * BLOCK_SIZE + offset;
        if (key >= key_length) {
            continue;
        }
        const device T* kptr = keys + (kv_head * key_length + key) * D_SIZE + lane * PER;
        const device T* vptr = values + (kv_head * key_length + key) * D_SIZE + lane * PER;
        float score = 0;
        for (int i = 0; i < PER; ++i) {
            score += q[i] * float(kptr[i]);
        }
        score = simd_sum(score);
        float next = max(best, score);
        float factor = fast::exp(best - next);
        float weight = fast::exp(score - next);
        best = next;
        total = total * factor + weight;
        for (int i = 0; i < PER; ++i) {
            o[i] = o[i] * factor + weight * float(vptr[i]);
        }
    }
    if (lane == 0) {
        span_max[group] = best;
        span_sum[group] = total;
    }
    for (int i = 0; i < PER; ++i) {
        span_out[group * D_SIZE + lane * PER + i] = o[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        int state = head * Q_LEN + query;
        float carried = max_in[state];
        float next = carried;
        for (int g = 0; g < BN; ++g) {
            next = max(next, span_max[g]);
        }
        float keep = fast::exp(carried - next);
        float sum = sum_in[state] * keep;
        float weights[BN];
        for (int g = 0; g < BN; ++g) {
            weights[g] = fast::exp(span_max[g] - next);
            sum += span_sum[g] * weights[g];
        }
        for (int i = 0; i < PER; ++i) {
            int d = lane * PER + i;
            float acc = acc_in[state * D_SIZE + d] * keep;
            for (int g = 0; g < BN; ++g) {
                acc += span_out[g * D_SIZE + d] * weights[g];
            }
            acc_out[state * D_SIZE + d] = acc;
        }
        if (lane == 0) {
            max_out[state] = next;
            sum_out[state] = sum;
        }
    }
"#;

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            MetalKernel::builder("ironmlx_flash_qsa_span")
                .inputs(&[
                    "queries",
                    "keys",
                    "values",
                    "block_indices",
                    "query_ends",
                    "span",
                    "scale",
                    "k_size",
                    "max_in",
                    "sum_in",
                    "acc_in",
                ])
                .outputs(&["max_out", "sum_out", "acc_out"])
                .header("#include <metal_simdgroup>\nusing namespace metal;\n")
                .source(SOURCE)
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("QSA span kernel: {e}"))
}

/// Online-softmax state of every (head, query) row: running maximum and
/// normalizer `[heads * rows]` and unnormalized output `[heads * rows, dim]`,
/// all FP32.
pub(crate) struct SpanState {
    max: Array,
    sum: Array,
    acc: Array,
}
impl SpanState {
    pub fn new(heads: i32, rows: i32, dim: i32) -> Result<Self> {
        let n = heads.checked_mul(rows).context("QSA span state overflow")?;
        Ok(Self {
            max: mlx::ops::constructors::full(
                [n],
                &Array::try_from((&[f32::MIN][..], [1]))?,
                Dtype::Float32,
            )?,
            sum: Array::zeros([n], Dtype::Float32)?,
            acc: Array::zeros([n, dim], Dtype::Float32)?,
        })
    }
    pub fn arrays(&self) -> [&Array; 3] {
        [&self.max, &self.sum, &self.acc]
    }
    /// `[1, heads, rows, dim]` in `dtype`.
    pub fn finish_on(
        self,
        heads: i32,
        rows: i32,
        dtype: Dtype,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let tiny = Array::try_from((&[f32::MIN_POSITIVE][..], [1]))?;
        let sum = mlx::ops::binary::maximum_on(&self.sum, &tiny, target)?;
        let sum = sum.reshape_on([heads * rows, 1], target)?;
        let out = mlx::ops::binary::divide_on(&self.acc, &sum, target)?;
        let dim = out.shape().as_slice()[1];
        Ok(out
            .reshape_on([1, heads, rows, dim], target)?
            .astype_on(dtype, target)?)
    }
}

/// Fold history pages `[lo, hi)` into `state`. `k`/`v` hold exactly those
/// pages (`[1, kv_heads, (hi - lo) * block_size, dim]`, the last page possibly
/// partial). `selected` is `[1, rows, picks]` sorted ascending with `-1`
/// sentinels, in absolute block ids; `query_ends` `[1, rows]` is each row's
/// absolute key end.
#[allow(clippy::too_many_arguments)]
pub fn fold_span_on(
    state: SpanState,
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    query_ends: &Array,
    span: (i32, i32),
    scale: f32,
    block_size: i32,
    target: StreamOrDevice,
) -> Result<SpanState> {
    let qd = q.shape();
    let qd = qd.as_slice();
    let kd = k.shape();
    let kd = kd.as_slice();
    let bd = selected.shape();
    let bd = bd.as_slice();
    ensure!(
        qd.len() == 4
            && qd[0] == 1
            && qd[3] % 32 == 0
            && kd.len() == 4
            && kd[0] == 1
            && kd[1] > 0
            && qd[1] % kd[1] == 0
            && kd[3] == qd[3]
            && k.shape() == v.shape()
            && q.dtype() == k.dtype()
            && k.dtype() == v.dtype()
            && matches!(q.dtype(), Dtype::Bfloat16 | Dtype::Float16)
            && bd == [1, qd[2], bd[2]]
            && bd[2] > 0
            && selected.dtype() == Dtype::Int32
            && query_ends.shape().as_slice() == [1, qd[2]]
            && query_ends.dtype() == Dtype::Int32
            && block_size > 0
            && block_size <= SIMD_GROUPS
            && 0 <= span.0
            && span.0 < span.1
            && kd[2] <= (span.1 - span.0) * block_size,
        "unsupported QSA span geometry"
    );
    let grid_y = qd[1]
        .checked_mul(qd[2])
        .context("QSA span dispatch overflow")?;
    let rows = (qd[1] * qd[2]) as usize;
    let range = Array::try_from((&[span.0, span.1][..], [2]))?;
    let scale = Array::try_from((&[scale][..], [1]))?;
    let key_length = Array::try_from((&[kd[2]][..], [1]))?;
    let mut outputs = kernel()?
        .dispatch_builder()
        .inputs(&[
            q,
            k,
            v,
            selected,
            query_ends,
            &range,
            &scale,
            &key_length,
            &state.max,
            &state.sum,
            &state.acc,
        ])
        .output_shapes(&[
            Shape::from(&[rows as i32][..]),
            Shape::from(&[rows as i32][..]),
            Shape::from(&[rows as i32, qd[3]][..]),
        ])
        .output_dtypes(&[Dtype::Float32, Dtype::Float32, Dtype::Float32])
        .template_dtype("T", q.dtype())
        .template_int("D_SIZE", qd[3])
        .template_int("Q_LEN", qd[2])
        .template_int("GQA_FACTOR", qd[1] / kd[1])
        .template_int("BLOCK_SIZE", block_size)
        .template_int("TOPK_BLOCKS", bd[2])
        .grid(SIMD_GROUPS * 32, grid_y, 1)
        .threadgroup(SIMD_GROUPS * 32, 1, 1)
        .stream(target)
        .dispatch()?;
    // Each take removes the front output.
    Ok(SpanState {
        max: outputs.take_at(0)?,
        sum: outputs.take_at(0)?,
        acc: outputs.take_at(0)?,
    })
}
