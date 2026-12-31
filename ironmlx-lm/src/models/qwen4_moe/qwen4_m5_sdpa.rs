//! Resident indexed attention for short Qwen4 MoE verifier windows.
//! Keep each key in the same partial as a single query of its logical length.
use crate::models::flash_core::kv_pack;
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
        .header(kv_pack::READ)
        .source(include_str!("qwen4_m5_sdpa.metal"))
        .build()?;
    let _ = SLOT.set(built);
    Ok(SLOT.get().unwrap())
}

/// Build one bitmap per Q1 partial class. Consecutive logical pages that
/// share a partial are visited in increasing order, including the open page.
pub(super) fn page_flags_on(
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
            int end = (offset_shape[0] > 1 ? offset[pos] : offset[0] + int(pos)) + 1;
            // Include the open page. Its invisible suffix is checked in SDPA.
            for (int i=int(lane); i<=pages_shape[2]; i+=128) {
                int p = i == pages_shape[2] ? (end%RATIO ? end/RATIO : -1) : pages[pos*pages_shape[2]+i];
                if (p >= 0 && uint(p)/CLASSES/32 == word) {
                    atomic_fetch_or_explicit(&bits[uint(p)%CLASSES],1u<<((uint(p)/CLASSES)%32),memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i=lane; i<CLASSES; i+=128)
                flags[(pos*threadgroups_per_grid.x+word)*CLASSES+i]=atomic_load_explicit(&bits[i],memory_order_relaxed);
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
    let &[1, heads @ 16, seq, d @ 256] = shape.as_slice() else {
        return Ok(None);
    };
    if !(1..=crate::nn::product_stable_qmm::stable_rows()).contains(&seq) {
        return Ok(None);
    }
    let end = offset + seq;
    let packed = kv_pack::is_packed(k);
    let width = if packed { kv_pack::PACKED_ROW } else { d };
    if q.dtype() != Dtype::Bfloat16
        || k.shape().as_slice() != [1, 2, end - prefix.0.shape().as_slice()[2], width]
        || v.shape() != k.shape()
        || kv_pack::is_packed(&prefix.0) != packed
        || offset < 2048
    {
        return Ok(None);
    }
    let n = super::indexed_sdpa::partials(end as usize)? as i32;
    if seq > 1 && super::indexed_sdpa::partials((offset + 1) as usize)? as i32 != n {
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
        .template_int("PACKED", i32::from(packed))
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

/// Classes of positions a window's keys are summed in, whatever the
/// context's length.
pub(super) const WINDOW_PARTIALS: i32 = 128;

/// Classes of positions (block % 32) a window sums packed keys in.
const PACKED_CLASSES: i32 = 32;

/// Longest frozen history whose windows attend on the tensor units. Past it
/// the pages a row selects lie too far apart for products over whole runs.
const TENSOR_HISTORY: i32 = 8192;

/// Whether a window over a packed history of `rows` frozen rows multiplies
/// its codes in place, without unpacking.
pub(super) fn reads_packed_in_place(rows: i32) -> bool {
    rows > TENSOR_HISTORY
}
const TENSOR_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

/// Rows that fill the units' tiles and share a read of the history.
const PAIR: i32 = 2;
/// Where a request's histories lie, for the kernels of its own window.
const LONE: &str = include_str!("qwen4_m5_window_lone.metal");
/// The key or value row a thread of the tails kernel copies.
const TAILS_AT: &str =
    "const int c = thread_position_in_grid.x * 4, n = thread_position_in_grid.y;\n\
     const int slot = n % 64, kv = n / 64 % 2, which = n / 128;\n";

fn built<'a>(
    slot: &'a OnceLock<MetalKernel>,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    header: &str,
    source: &str,
) -> Result<&'a MetalKernel> {
    if slot.get().is_none() {
        let kernel = MetalKernel::builder(name)
            .inputs(inputs)
            .outputs(outputs)
            .ensure_row_contiguous(false)
            .header(header)
            .source(source)
            .build()?;
        let _ = slot.set(kernel);
    }
    Ok(slot.get().unwrap())
}

/// The gated attention `[1, rows, heads * head_dim]` of a window whose rows
/// form `tree`. `window` holds their keys and values by row, `prefix` and
/// `tail` the `base` positions before them, and `flags` a bitmap of each
/// row's pages by class; every row reads its own pages of those and of its
/// Rows from which a history is a frozen prefix: a state moves its keys and
/// values there once, and leaves them until its next prefill.
const FROZEN_ROWS: i32 = 2048;

/// Unpacked frozen prefixes by the identity of their packed rows, which each
/// entry keeps alive so no other array takes that identity, the last used at
/// the end. Every sparse layer of a request holds two; a prefill and the end
/// of a request drop them all.
static UNPACKED: std::sync::Mutex<Vec<(usize, Array, Array)>> = std::sync::Mutex::new(Vec::new());
/// Two for each sparse layer of the requests that may decode together.
const UNPACKED_ENTRIES: usize = 24 * super::dflash2::SHARED_WINDOW_REQUESTS;

fn unpacked_prefix_on(packed: &Array, target: StreamOrDevice) -> Result<Array> {
    let id = packed.id();
    let mut held = UNPACKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = held.iter().position(|(key, _, _)| *key == id) {
        let entry = held.remove(at);
        let rows = entry.2.clone();
        held.push(entry);
        return Ok(rows);
    }
    let rows = kv_pack::unpack_on(packed, target)?;
    if held.len() == UNPACKED_ENTRIES {
        held.remove(0);
    }
    held.push((id, packed.clone(), rows.clone()));
    Ok(rows)
}

/// Drops the unpacked prefixes: a prefill is about to move the rows of the
/// states they belong to, or their request has ended.
pub(super) fn drop_unpacked_prefixes() {
    UNPACKED.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// own path, with the bits it has alone.
#[allow(clippy::too_many_arguments)]
pub(super) fn window_on(
    q: &Array,
    gate: &Array,
    prefix: &(Array, Array),
    tail: Option<&(Array, Array)>,
    window: (&Array, &Array),
    window_read: Option<(&Array, &Array)>,
    flags: &Array,
    tree: &super::window_tree::WindowTree,
    base: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let shape = q.shape();
    let &[1, heads @ 16, seq, d @ 256] = shape.as_slice() else {
        anyhow::bail!("window attention query layout");
    };
    let own_tail = tail.is_some();
    let tail = tail.map_or(window, |(k, v)| (k, v));
    // Packed 8-bit rows are read in place past the tensor route's history:
    // the units multiply their codes, and a row's scale its score or
    // weight. The tensor route reads them unpacked.
    let packed = kv_pack::is_packed(&prefix.0);
    let long = prefix.0.shape_at(2) > TENSOR_HISTORY;
    let unpacked = if packed && !long {
        // The window's rows come with what they read back as.
        let (wk, wv) = match window_read {
            Some((k, v)) => (k.clone(), v.clone()),
            None => kv_pack::unpack_pair_on(window.0, window.1, target)?,
        };
        // A frozen prefix keeps its rows for the request: unpack it once.
        let (pk, pv) = if prefix.0.shape_at(2) >= FROZEN_ROWS {
            (
                unpacked_prefix_on(&prefix.0, target)?,
                unpacked_prefix_on(&prefix.1, target)?,
            )
        } else {
            kv_pack::unpack_pair_on(&prefix.0, &prefix.1, target)?
        };
        let (tk, tv) = if own_tail {
            kv_pack::unpack_pair_on(tail.0, tail.1, target)?
        } else {
            (wk.clone(), wv.clone())
        };
        Some([pk, pv, tk, tv, wk, wv])
    } else {
        None
    };
    let (prefix, tail, window) = match &unpacked {
        Some([pk, pv, tk, tv, wk, wv]) => ((pk, pv), (tk, tv), (wk, wv)),
        None => ((&prefix.0, &prefix.1), tail, window),
    };
    // Each row's depth, then the rows of its path.
    let mut slots = Vec::with_capacity(9 * tree.rows());
    for (row, depth) in tree.depths().iter().enumerate() {
        slots.push(*depth);
        slots.extend(tree.path(row));
        slots.resize(9 * (row + 1), 0);
    }
    let slots = Array::try_from((slots.as_slice(), [9 * tree.rows() as i32]))?;
    let start = Array::try_from((&[base][..], [1]))?;
    let q = mlx::ops::shape::contiguous_on(q, false, target)?;
    // The frozen history keeps its length while a request decodes, so all of
    // its windows take one route; the two round differently.
    let tensor = !long;
    let classes = if tensor {
        32
    } else if packed {
        PACKED_CLASSES
    } else {
        WINDOW_PARTIALS
    };
    let shapes = [
        Shape::from([seq, heads, classes, d]),
        Shape::from([seq, heads, classes]),
    ];
    let mut parts = if tensor {
        // The runs of 64 positions a row's path may touch from the window on.
        let runs = if base % 64 + tree.rows() as i32 > 64 {
            2
        } else {
            1
        };
        let held = Shape::from([seq * runs + 1, 2, 64, d]);
        static TAILS: OnceLock<MetalKernel> = OnceLock::new();
        let source = format!(
            "constexpr int D = 256;\nconstexpr int request = 0, first = 0;\n{TAILS_AT}\
             const int total = window_k_shape[2];\n{LONE}{}",
            include_str!("qwen4_m5_window_tails.metal")
        );
        let mut own = built(
            &TAILS,
            "ironmlx_qwen4_m5_window_tails",
            &[
                "prefix_k", "prefix_v", "tail_k", "tail_v", "window_k", "window_v", "offset",
                "slots",
            ],
            &["keys", "values"],
            "",
            &source,
        )?
        .dispatch_builder()
        .inputs(&[
            prefix.0, prefix.1, tail.0, tail.1, window.0, window.1, &start, &slots,
        ])
        .output_shapes(&[held.clone(), held])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .template_int("RUNS", runs)
        .grid(d / 4, 128 * (seq * runs + 1), 1)
        .threadgroup(d / 4, 2, 1)
        .stream(target)
        .dispatch()?;
        let (own_k, own_v) = (own.take_at(0)?, own.take_at(0)?);
        static ROWS: OnceLock<MetalKernel> = OnceLock::new();
        let source = format!(
            "constexpr int D = 256, request = 0;\n\
             const int kv = threadgroup_position_in_grid.z;\n\
             const int first = threadgroup_position_in_grid.y * ROWS;\n\
             const int count = min(ROWS, int(queries_shape[2]) - first);\n{LONE}{}",
            include_str!("qwen4_m5_window_rows.metal")
        );
        built(
            &ROWS,
            "ironmlx_qwen4_m5_window_rows",
            &[
                "queries", "prefix_k", "prefix_v", "tail_k", "tail_v", "own_k", "own_v", "flags",
                "offset", "slots",
            ],
            &["partials", "sums"],
            TENSOR_HEADER,
            &source,
        )?
        .dispatch_builder()
        .inputs(&[
            &q, prefix.0, prefix.1, tail.0, tail.1, &own_k, &own_v, flags, &start, &slots,
        ])
        .output_shapes(&shapes)
        .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
        .template_int("CLASSES", classes)
        .template_int("ROWS", PAIR)
        .template_int("RUNS", runs)
        .grid(128 * classes, (seq + PAIR - 1) / PAIR, 2)
        .threadgroup(128, 1, 1)
        .stream(target)
        .dispatch()?
    } else if packed {
        static PACKED: OnceLock<MetalKernel> = OnceLock::new();
        let header = format!("{TENSOR_HEADER}{}", kv_pack::READ);
        // [KV head][row][query head], the eight heads of a product together.
        let by_row = mlx::ops::shape::contiguous_on(
            &mlx::ops::shape::transpose_axes_on(
                &q.reshape_on([2, 8, seq, d], target)?,
                [0, 2, 1, 3],
                target,
            )?,
            false,
            target,
        )?;
        built(
            &PACKED,
            "ironmlx_qwen4_m5_window_packed",
            &[
                "queries", "prefix_k", "prefix_v", "tail_k", "tail_v", "window_k", "window_v",
                "flags", "offset", "slots",
            ],
            &["partials", "sums"],
            &header,
            include_str!("qwen4_m5_window_packed.metal"),
        )?
        .dispatch_builder()
        .inputs(&[
            &by_row, prefix.0, prefix.1, tail.0, tail.1, window.0, window.1, flags, &start, &slots,
        ])
        .output_shapes(&shapes)
        .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
        .template_int("CLASSES", classes)
        // One row of threadgroups: a row's two KV heads, then its classes.
        .grid(256 * 2 * seq * classes, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?
    } else {
        // Query heads of one SIMD group.
        const HEADS: i32 = 2;
        static ATTEND: OnceLock<MetalKernel> = OnceLock::new();
        built(
            &ATTEND,
            "ironmlx_qwen4_m5_window_attend",
            &[
                "queries", "prefix_k", "prefix_v", "tail_k", "tail_v", "window_k", "window_v",
                "flags", "offset", "slots",
            ],
            &["partials", "sums"],
            "",
            include_str!("qwen4_m5_window_attend.metal"),
        )?
        .dispatch_builder()
        .inputs(&[
            &q, prefix.0, prefix.1, tail.0, tail.1, window.0, window.1, flags, &start, &slots,
        ])
        .output_shapes(&shapes)
        .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
        .template_int("CLASSES", classes)
        .template_int("HEADS", HEADS)
        .grid(32 * seq, heads / HEADS, classes)
        .threadgroup(32, 2, 1)
        .stream(target)
        .dispatch()?
    };
    let (partials, sums) = (parts.take_at(0)?, parts.take_at(0)?);
    joined_on(&partials, &sums, gate, target)
}

/// The classes of each row and head added up, under the output gate.
fn joined_on(
    partials: &Array,
    sums: &Array,
    gate: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    let shape = partials.shape();
    let &[seq, heads, classes, d] = shape.as_slice() else {
        anyhow::bail!("window attention classes layout");
    };
    static JOIN: OnceLock<MetalKernel> = OnceLock::new();
    let mut out = built(
        &JOIN,
        "ironmlx_qwen4_m5_window_join",
        &["partials", "sums", "gate"],
        &["out"],
        "",
        include_str!("qwen4_m5_window_join.metal"),
    )?
    .dispatch_builder()
    .inputs(&[partials, sums, gate])
    .output_shapes(&[Shape::from([1, seq, heads * d])])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("CLASSES", classes)
    .grid(d, seq * heads, 1)
    .threadgroup(256, 1, 1)
    .stream(target)
    .dispatch()?;
    Ok(out.take_at(0)?)
}

/// One request's part of a window several share.
pub(super) struct SharedLane<'a> {
    /// Packed keys and values before `base`: the frozen ones, or all.
    pub prefix: (Array, Array),
    /// Those since the frozen ones.
    pub tail: Option<(Array, Array)>,
    pub base: i32,
    pub tree: &'a super::window_tree::WindowTree,
}

/// Whether [`shared_windows_on`] takes these requests.
pub(super) fn shares_windows(lanes: &[SharedLane<'_>]) -> bool {
    (2..=4).contains(&lanes.len())
        && lanes.iter().all(|lane| {
            kv_pack::is_packed(&lane.prefix.0) && lane.prefix.0.shape_at(2) <= TENSOR_HISTORY
        })
}

/// [`window_on`] for the windows of two to four requests at once, `q`,
/// `gate`, `flags` and `window`, what the rows' keys and values read back as,
/// holding their rows in turn. Each request's rows read its own history, and
/// have the bits its own window gives them.
pub(super) fn shared_windows_on(
    q: &Array,
    gate: &Array,
    window: (&Array, &Array),
    flags: &Array,
    lanes: &[SharedLane<'_>],
    target: StreamOrDevice,
) -> Result<Array> {
    const PLAN: usize = 7;
    let shape = q.shape();
    let &[1, heads @ 16, seq, d @ 256] = shape.as_slice() else {
        anyhow::bail!("window attention query layout");
    };
    anyhow::ensure!(shares_windows(lanes), "unsupported shared window attention");
    // What each request reads that is not unpacked yet, in one array: the
    // keys since its frozen prefix, or a history too short to have one.
    let mut fresh = Vec::with_capacity(lanes.len());
    let mut frozen = Vec::with_capacity(lanes.len());
    for lane in lanes {
        if lane.prefix.0.shape_at(2) >= FROZEN_ROWS {
            frozen.push(Some((
                unpacked_prefix_on(&lane.prefix.0, target)?,
                unpacked_prefix_on(&lane.prefix.1, target)?,
            )));
            fresh.extend(lane.tail.clone());
        } else {
            anyhow::ensure!(lane.tail.is_none(), "a short history has no tail");
            frozen.push(None);
            fresh.push(lane.prefix.clone());
        }
    }
    let live = if fresh.is_empty() {
        (window.0.clone(), window.1.clone())
    } else {
        kv_pack::unpack_joined_on(&fresh, target)?
    };
    let live_rows = live.0.shape_at(2);
    let (mut plan, mut pairs, mut slots) = (Vec::new(), Vec::new(), Vec::new());
    let (mut first, mut at, mut runs) = (0, 0, 1);
    for (request, (lane, frozen)) in (0..).zip(lanes.iter().zip(&frozen)) {
        let rows = lane.tree.rows() as i32;
        let history = lane.prefix.0.shape_at(2);
        let kept = if frozen.is_some() {
            lane.tail.as_ref().map_or(0, |(k, _)| k.shape_at(2))
        } else {
            history
        };
        let (from, span) = if frozen.is_some() {
            (0, history)
        } else {
            (at, live_rows)
        };
        plan.extend([first, lane.base, history, from, span, at, live_rows]);
        at += kept;
        for row in (0..rows).step_by(PAIR as usize) {
            pairs.extend([request, first + row, (rows - row).min(PAIR)]);
        }
        for (row, depth) in lane.tree.depths().iter().enumerate() {
            let end = slots.len() + 9;
            slots.push(*depth);
            slots.extend(lane.tree.path(row));
            slots.resize(end, 0);
        }
        if lane.base % 64 + rows > 64 {
            runs = 2;
        }
        first += rows;
    }
    anyhow::ensure!(first == seq, "shared window rows");
    let groups = pairs.len() as i32 / 3;
    // Eight elements or more keep one kernel for every number of rows.
    pairs.resize(pairs.len().max(8), 0);
    let ints = |v: &[i32]| Array::try_from((v, [v.len() as i32]));
    let (plan, pairs, slots) = (ints(&plan)?, ints(&pairs)?, ints(&slots)?);
    let q = mlx::ops::shape::contiguous_on(q, false, target)?;
    let mut histories = Vec::with_capacity(2 * lanes.len() + 2);
    for frozen in &frozen {
        let (k, v) = frozen.as_ref().unwrap_or(&live);
        histories.extend([k, v]);
    }
    histories.extend([&live.0, &live.1]);
    let names: Vec<String> = (0..lanes.len())
        .flat_map(|r| [format!("prefix_k{r}"), format!("prefix_v{r}")])
        .chain(["live_k".into(), "live_v".into()])
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let list = |what: &str| {
        (0..lanes.len())
            .map(|r| format!("{what}{r}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let head = format!(
        "constexpr int D = 256, PLAN = {PLAN};\n\
         const device bfloat *prefix_ks[] = {{{}}}, *prefix_vs[] = {{{}}};\n",
        list("prefix_k"),
        list("prefix_v")
    );
    const JOINED: &str = include_str!("qwen4_m5_window_joined.metal");
    static TAILS: [OnceLock<MetalKernel>; 3] = [const { OnceLock::new() }; 3];
    static ROWS: [OnceLock<MetalKernel>; 3] = [const { OnceLock::new() }; 3];
    let slot = lanes.len() - 2;
    let count = lanes.len() as i32;
    let source = format!(
        "{head}{TAILS_AT}const int total = window_k_shape[2];\n\
         int request = which - total * RUNS;\n\
         if (request < 0)\n\
           for (request = {count} - 1; plan[request * PLAN] > which / RUNS; --request) {{}}\n\
         const int first = plan[request * PLAN];\n{JOINED}{}",
        include_str!("qwen4_m5_window_tails.metal")
    );
    let held = Shape::from([seq * runs + count, 2, 64, d]);
    let mut own = built(
        &TAILS[slot],
        &format!("ironmlx_qwen4_m5_window_tails_of_{count}"),
        &[&names[..], &["window_k", "window_v", "plan", "slots"]].concat(),
        &["keys", "values"],
        "",
        &source,
    )?
    .dispatch_builder()
    .inputs(&[&histories[..], &[window.0, window.1, &plan, &slots]].concat())
    .output_shapes(&[held.clone(), held])
    .output_dtypes(&[Dtype::Bfloat16; 2])
    .template_int("RUNS", runs)
    .grid(d / 4, 128 * (seq * runs + count), 1)
    .threadgroup(d / 4, 2, 1)
    .stream(target)
    .dispatch()?;
    let (own_k, own_v) = (own.take_at(0)?, own.take_at(0)?);
    let source = format!(
        "{head}const int kv = threadgroup_position_in_grid.z;\n\
         const device int *pair = pairs + threadgroup_position_in_grid.y * 3;\n\
         const int request = pair[0], first = pair[1], count = pair[2];\n{JOINED}{}",
        include_str!("qwen4_m5_window_rows.metal")
    );
    const CLASSES: i32 = 32;
    let mut parts = built(
        &ROWS[slot],
        &format!("ironmlx_qwen4_m5_window_rows_of_{count}"),
        &[
            &["queries"],
            &names[..],
            &["own_k", "own_v", "flags", "plan", "pairs", "slots"],
        ]
        .concat(),
        &["partials", "sums"],
        TENSOR_HEADER,
        &source,
    )?
    .dispatch_builder()
    .inputs(
        &[
            &[&q],
            &histories[..],
            &[&own_k, &own_v, flags, &plan, &pairs, &slots],
        ]
        .concat(),
    )
    .output_shapes(&[
        Shape::from([seq, heads, CLASSES, d]),
        Shape::from([seq, heads, CLASSES]),
    ])
    .output_dtypes(&[Dtype::Bfloat16, Dtype::Float32])
    .template_int("CLASSES", CLASSES)
    .template_int("ROWS", PAIR)
    .template_int("RUNS", runs)
    .grid(128 * CLASSES, groups, 2)
    .threadgroup(128, 1, 1)
    .stream(target)
    .dispatch()?;
    let (partials, sums) = (parts.take_at(0)?, parts.take_at(0)?);
    joined_on(&partials, &sums, gate, target)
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
/// `tensor_units`, query pairs run on the GPU tensor units instead. `k`/`v`
/// may hold spare rows past the `len` positions of the history; the kernels
/// read only selected pages before each query's end.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    len: i32,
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
    let packed = kv_pack::is_packed(k);
    let &[1, 2, rows, _] = ks.as_slice() else {
        return Ok(None);
    };
    if ratio != 4
        || len > rows
        || seq <= 1
        || q.dtype() != Dtype::Bfloat16
        || v.shape() != ks
        || v.dtype() != k.dtype()
        || !(packed || (ks.as_slice()[3] == 256 && k.dtype() == q.dtype()))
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
    if tensor_units && pair_prefill() {
        return prefill_pair_on(q, k, v, &pages, &ends, target).map(Some);
    }
    // The vector kernel takes packed rows unpacked.
    let (k, v) = (
        kv_pack::values_on(k, target)?,
        kv_pack::values_on(v, target)?,
    );
    prefill_vector_on(q, &k, &v, &pages, &ends, target).map(Some)
}

fn prefill_vector_on(
    q: &Array,
    k: &Array,
    v: &Array,
    pages: &Array,
    ends: &Array,
    target: StreamOrDevice,
) -> Result<Array> {
    crate::models::flash_core::qsa_grouped_prefill::prefill_on(q, k, v, pages, ends, 4, target)?
        .ok_or_else(|| anyhow::anyhow!("Qwen4 prefill layout outside the grouped kernel"))
}

/// Two adjacent queries and the eight query heads of one KV head attend the
/// union of the two queries' page selections on the tensor units: over BF16
/// rows as the 16 rows of each product, over packed rows as 16-bit codes in
/// integer products, straight from the rows.
const MPP: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                   using namespace mpp::tensor_ops;\n";

/// Prepended to the pair kernels: the chunk length and its query-pair count
/// arrive as data, so one compiled kernel serves every chunk length.
const PAIR_DIMS: &str = "const int Q_LEN = dims[0];\nconst int PAIRS = dims[1];\n";

/// The pair kernels' shared inputs: each query pair's sorted page union
/// with its count, and the queries grouped so each product's 16 rows are
/// contiguous.
struct PairInputs {
    grouped: Array,
    union_pages: Array,
    counts: Array,
    pairs: i32,
    /// `[seq, pairs]`, the `dims` input of every pair kernel.
    dims: Array,
}
fn pair_inputs_on(q: &Array, pages: &Array, target: StreamOrDevice) -> Result<PairInputs> {
    static UNION: OnceLock<MetalKernel> = OnceLock::new();
    if UNION.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_prefill_union")
            .inputs(&["pages", "dims"])
            .outputs(&["out", "counts"])
            .source([PAIR_DIMS, include_str!("qwen4_m5_prefill_union.metal")].concat())
            .build()?;
        let _ = UNION.set(kernel);
    }
    let shape = q.shape();
    let seq = shape.as_slice()[2];
    let pairs = (seq + 1) / 2;
    let dims = Array::try_from((&[seq, pairs][..], [2]))?;
    let mut union = UNION
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[pages, &dims])
        .output_shapes(&[Shape::from([pairs, 1024]), Shape::from([pairs])])
        .output_dtypes(&[Dtype::Int32, Dtype::Int32])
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
        pairs,
        dims,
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
    static PACKED: OnceLock<MetalKernel> = OnceLock::new();
    let packed = kv_pack::is_packed(k);
    let slot = if packed { &PACKED } else { &ATTEND };
    if slot.get().is_none() {
        let inputs = [
            "queries", "keys", "values", "pages", "counts", "ends", "scale", "ksize", "dims",
        ];
        let kernel = if packed {
            MetalKernel::builder("ironmlx_qwen4_m5_prefill_pair_packed")
                .inputs(&inputs)
                .outputs(&["out"])
                .header([MPP, kv_pack::READ].concat())
                .source(
                    [
                        PAIR_DIMS,
                        include_str!("qwen4_m5_prefill_pair_packed.metal"),
                    ]
                    .concat(),
                )
                .build()?
        } else {
            MetalKernel::builder("ironmlx_qwen4_m5_prefill_pair")
                .inputs(&inputs)
                .outputs(&["out"])
                .header(MPP)
                .source([PAIR_DIMS, include_str!("qwen4_m5_prefill_pair.metal")].concat())
                .build()?
        };
        let _ = slot.set(kernel);
    }
    let shape = q.shape();
    let PairInputs {
        grouped,
        union_pages,
        counts,
        pairs,
        dims,
        ..
    } = pair_inputs_on(q, pages, target)?;
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let size = Array::try_from((&[k.shape().as_slice()[2]][..], [1]))?;
    // Packed rows take a threadgroup of eight SIMD groups.
    let lanes = if packed { 256 } else { 32 };
    let mut out = slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[
            &grouped,
            k,
            v,
            &union_pages,
            &counts,
            ends,
            &scale,
            &size,
            &dims,
        ])
        .output_shapes(&[shape])
        .output_dtypes(&[q.dtype()])
        .grid(lanes, 2 * pairs, 1)
        .threadgroup(lanes, 1, 1)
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
                    "m_in", "l_in", "o_in", "dims",
                ])
                .outputs(&["m_out", "l_out", "o_out"])
                .header(MPP)
                .source([PAIR_DIMS, include_str!("qwen4_m5_prefill_pair_span.metal")].concat())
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
            pairs,
            dims,
            ..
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
                dims,
            ])
            .output_shapes(&[m.shape(), l.shape(), o.shape()])
            .output_dtypes(&[Dtype::Float32, Dtype::Float32, Dtype::Float32])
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
                .inputs(&["l_in", "o_in", "dims"])
                .outputs(&["out"])
                .source(
                    [
                        PAIR_DIMS,
                        include_str!("qwen4_m5_prefill_pair_finish.metal"),
                    ]
                    .concat(),
                )
                .build()?;
            let _ = FINISH.set(kernel);
        }
        let mut out = FINISH
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[&self.state[1], &self.state[2], &self.inputs.dims])
            .output_shapes(&[self.shape])
            .output_dtypes(&[self.dtype])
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

    /// Both window routes: a row of a tree has the bits it has as the only
    /// row after its path, wherever the frozen history ends, and they are the
    /// attention over the keys its flags select.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn window_rows_match_lone_rows_and_the_exact_attention() -> Result<()> {
        use crate::models::qwen4_moe::window_tree::WindowTree;
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let d = 256usize;
        let parents = [-1, 0, 0, 1, 2, 3, 4, 5];
        let tree = WindowTree::new(&parents)?;
        let rows = parents.len();
        for (base, frozen) in [(61, 61), (1030, 1021), (9000, 8990)] {
            let unit = |count: usize, seed| {
                let mut v = noise(count * d, seed);
                for row in v.chunks_mut(d) {
                    let scale = (row.iter().map(|x| x * x).sum::<f32>() / d as f32).sqrt();
                    row.iter_mut().for_each(|x| *x /= scale);
                }
                v
            };
            let end = base + rows;
            let (hk, hv) = (unit(2 * base, 1), noise(2 * base * d, 2));
            let (wk, wv) = (unit(2 * rows, 3), noise(2 * rows * d, 4));
            let q = bf16(unit(16 * rows, 5), &[1, 16, rows as i32, 256]);
            let gate = bf16(noise(16 * rows * d, 6), &[1, rows as i32, 16, 256]);
            let words = (end - 1) / 4096 + 1;
            // Every third page, and the pages of the row's own path.
            let reads = |page: usize| page.is_multiple_of(3) || page >= base / 4;
            let mut flags = vec![0u32; words * 32];
            for page in (0..end.div_ceil(4)).filter(|&p| reads(p)) {
                flags[page / 1024 * 32 + page % 32] |= 1 << (page / 32 % 32);
            }
            let flags_of = |n: usize| {
                Array::try_from((flags.repeat(n).as_slice(), [n as i32, words as i32, 32]))
            };
            // Positions `from..to` of both KV heads: the history, then `path`.
            let span = |h: &[f32], w: &[f32], path: &[i32], from: usize, to: usize| {
                let mut out = Vec::new();
                for kv in 0..2 {
                    for at in from..to {
                        let (src, i) = if at < base {
                            (h, kv * base + at)
                        } else {
                            (w, kv * rows + path[at - base] as usize)
                        };
                        out.extend_from_slice(&src[i * d..(i + 1) * d]);
                    }
                }
                bf16(out, &[1, 2, (to - from) as i32, 256])
            };
            let pair = |path: &[i32], from, to| {
                (
                    span(&hk, &wk, path, from, to),
                    span(&hv, &wv, path, from, to),
                )
            };
            let all: Vec<i32> = (0..rows as i32).collect();
            let window = pair(&all, base, end);
            let tail = (frozen < base).then(|| pair(&[], frozen, base));
            let got = window_on(
                &q,
                &gate,
                &pair(&[], 0, frozen),
                tail.as_ref(),
                (&window.0, &window.1),
                None,
                &flags_of(rows)?,
                &tree,
                base as i32,
                t,
            )?;
            let line = |a: &Array, row: i32| -> Result<Vec<f32>> {
                Ok(a.slice(&[0, row, 0][..], &[1, row + 1, 4096][..])?
                    .astype(Dtype::Float32)?
                    .to_vec::<f32>()?)
            };
            let gates = gate.astype(Dtype::Float32)?.to_vec::<f32>()?;
            let queries = q.astype(Dtype::Float32)?.to_vec::<f32>()?;
            for row in 0..rows {
                let path = tree.path(row);
                let start = base + path.len() - 1;
                let r = row as i32;
                let own = pair(&path, start, start + 1);
                // The same history frozen elsewhere, on the same route.
                let seam = if frozen > 8192 { start - 3 } else { start / 2 };
                let alone = window_on(
                    &q.slice(&[0, 0, r, 0][..], &[1, 16, r + 1, 256][..])?,
                    &gate.slice(&[0, r, 0, 0][..], &[1, r + 1, 16, 256][..])?,
                    &pair(&path, 0, seam),
                    Some(&pair(&path, seam, start)),
                    (&own.0, &own.1),
                    None,
                    &flags_of(1)?,
                    &WindowTree::new(&[-1])?,
                    start as i32,
                    t,
                )?;
                let row_bits = line(&got, r)?;
                assert_eq!(row_bits, line(&alone, 0)?, "base {base} row {row}");
                let (keys, values) = pair(&path, 0, start + 1);
                let keys = keys.astype(Dtype::Float32)?.to_vec::<f32>()?;
                let values = values.astype(Dtype::Float32)?.to_vec::<f32>()?;
                let (mut wrong, mut size) = (0f64, 0f64);
                for head in 0..16 {
                    let query = &queries[(head * rows + row) * d..][..d];
                    let (mut sum, mut mass) = (vec![0f64; d], 0f64);
                    for at in (0..=start).filter(|at| reads(at / 4)) {
                        let i = (head / 8 * (start + 1) + at) * d;
                        let dot: f64 = (0..d).map(|c| f64::from(query[c] * keys[i + c])).sum();
                        let p = (dot / 16.0).exp();
                        mass += p;
                        (0..d).for_each(|c| sum[c] += p * f64::from(values[i + c]));
                    }
                    for (c, sum) in sum.iter().enumerate() {
                        let g = f64::from(gates[(row * 16 + head) * d + c]);
                        let want = sum / mass / (1.0 + (-g).exp());
                        wrong += (f64::from(row_bits[head * d + c]) - want).powi(2);
                        size += want * want;
                    }
                }
                let error = (wrong / size).sqrt();
                assert!(error < 6e-3, "base {base} row {row} error {error}");
            }
        }
        Ok(())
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

    /// Over packed rows the pair kernel gives the attention over the values
    /// the rows hold, within the rounding of its BF16 output: for an odd
    /// chunk, a short history and one whose rows select different pages. A
    /// query or a row that is not finite leaves the same outputs not finite
    /// as over the BF16 rows read back.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn packed_pair_prefill_attends_the_packed_values() -> Result<()> {
        if !(crate::nn::m5_affine4::tensor_unit_available() && mlx::metal::nax_available()?) {
            return Ok(());
        }
        let target = StreamOrDevice::default();
        for (len, seq) in [(1300, 96), (1301, 95), (6000, 64), (9, 9), (3000, 2)] {
            let offset = len - seq;
            let mut queries = noise(16 * seq as usize * 256, 1);
            // Head 3 of the second query is not finite.
            if seq > 2 {
                queries[(3 * seq as usize + 1) * 256 + 7] = f32::NAN;
            }
            let q = bf16(queries, &[1, 16, seq, 256]);
            let mut keys = noise(2 * len as usize * 256, 2);
            // A key only the last query attends is not finite.
            if len > 2000 {
                keys[(len as usize - 1) * 256 + 9] = f32::INFINITY;
            }
            let k = bf16(keys, &[1, 2, len, 256]);
            let v = bf16(noise(2 * len as usize * 256, 3), &[1, 2, len, 256]);
            let mut pages = Vec::with_capacity(seq as usize * 512);
            let mut ends = Vec::with_capacity(seq as usize);
            for t in 0..seq {
                let end = offset + t + 1;
                ends.push(end);
                let complete = end / 4;
                // Odd queries start their selection one page later, so the
                // two of a pair differ.
                let step = (complete as f32 / 500.0).max(1.0);
                let mut row: Vec<i32> = (0..500)
                    .map(|i| (i as f32 * step) as i32 + t % 2)
                    .filter(|&p| p < complete)
                    .collect();
                row.dedup();
                row.resize(512, -1);
                row.sort_unstable();
                pages.extend(row);
            }
            let selected = Array::try_from((pages.as_slice(), [1, seq, 512]))?;
            let ends_array = Array::try_from((ends.as_slice(), [1, seq]))?;
            let (pk, pv) = (kv_pack::pack_on(&k, target)?, kv_pack::pack_on(&v, target)?);
            let unpacked = prefill_pair_on(
                &q,
                &kv_pack::unpack_on(&pk, target)?,
                &kv_pack::unpack_on(&pv, target)?,
                &selected,
                &ends_array,
                target,
            )?
            .astype(Dtype::Float32)?
            .to_vec::<f32>()?;
            let packed = prefill_pair_on(&q, &pk, &pv, &selected, &ends_array, target)?
                .astype(Dtype::Float32)?
                .to_vec::<f32>()?;
            for (at, (a, b)) in unpacked.iter().zip(&packed).enumerate() {
                assert_eq!(
                    a.is_finite(),
                    b.is_finite(),
                    "len {len} head {} query {}",
                    at / 256 / seq as usize,
                    at / 256 % seq as usize
                );
            }
            // The attention over codes times scales, in f64, of some queries.
            let queries = q.astype(Dtype::Float32)?.to_vec::<f32>()?;
            let (key_rows, value_rows) = (pk.to_vec::<u8>()?, pv.to_vec::<u8>()?);
            let row = |rows: &[u8], head: usize, pos: usize| -> (f64, Vec<f64>) {
                let at = (head * len as usize + pos) * 264;
                let scale = f32::from_le_bytes(rows[at + 256..at + 260].try_into().unwrap());
                let codes = rows[at..at + 256]
                    .iter()
                    .map(|&c| f64::from(c as i8))
                    .collect();
                (f64::from(scale), codes)
            };
            let (mut worst, mut total, mut rows) = (0f64, 0f64, 0usize);
            for query in (0..seq as usize).step_by(13).chain([seq as usize - 1]) {
                let end = ends[query] as usize;
                let mut positions: Vec<usize> = pages[query * 512..(query + 1) * 512]
                    .iter()
                    .filter(|&&p| p >= 0)
                    .flat_map(|&p| (0..4).map(move |j| p as usize * 4 + j))
                    .chain(end / 4 * 4..end)
                    .filter(|&pos| pos < end)
                    .collect();
                positions.sort_unstable();
                positions.dedup();
                for head in 0..16 {
                    let out = &packed[(head * seq as usize + query) * 256..][..256];
                    if !out[0].is_finite() {
                        continue;
                    }
                    let query_row = &queries[(head * seq as usize + query) * 256..][..256];
                    let scores: Vec<f64> = positions
                        .iter()
                        .map(|&pos| {
                            let (scale, codes) = row(&key_rows, head / 8, pos);
                            let dot: f64 = codes
                                .iter()
                                .zip(query_row)
                                .map(|(c, &x)| c * f64::from(x))
                                .sum();
                            dot * scale / 16.0
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let sum: f64 = weights.iter().sum();
                    let mut expected = [0f64; 256];
                    for (&pos, weight) in positions.iter().zip(&weights) {
                        let (scale, codes) = row(&value_rows, head / 8, pos);
                        for (e, c) in expected.iter_mut().zip(&codes) {
                            *e += weight / sum * scale * c;
                        }
                    }
                    let norm: f64 = expected.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let error: f64 = expected
                        .iter()
                        .zip(out)
                        .map(|(e, &o)| (e - f64::from(o)).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    worst = worst.max(error / norm);
                    total += error / norm;
                    rows += 1;
                }
            }
            // A BF16 output rounds by up to 1/256 of each element.
            assert!(
                rows > 16 && worst <= 3e-3 && total / rows as f64 <= 2e-3,
                "len {len}: {rows} rows, relative error max {worst}, mean {}",
                total / rows as f64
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
