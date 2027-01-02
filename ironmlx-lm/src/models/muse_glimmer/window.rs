//! Attention of a speculative window's rows on the M5 tensor units. The rows
//! form a tree: row 0 is the last committed token and every other row follows
//! its parent. A row has the bits it gets when its path is decoded one token
//! at a time, whatever the other rows are and wherever the cache begins, so
//! verification and single-token steps agree.
use anyhow::{ensure, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// Most rows of one request's window: an anchor and the proposals after it.
pub(super) const MAX_ROWS: usize = 16;
/// Most rows of a window whose rows each follow the one before: the kernels
/// need a row's depth alone of such a window, not its path.
pub(super) const CHAIN_ROWS: usize = 2 * MAX_ROWS;
const STRIDE: i32 = MAX_ROWS as i32 + 1;
const HEADS: i32 = 32;
const KV_HEADS: i32 = 2;
const DIM: i32 = 128;
/// Parts of a row's keys that are summed apart. A row's bits follow from it.
const CLASSES: i32 = 32;
/// Classes of a layer whose window holds at most 33 runs: each takes up to
/// five of them in turn, and the partial sums a row writes and reads again
/// are a quarter of what a class a run would make them.
const WINDOW_CLASSES: i32 = 8;

/// Whether the window kernels take the attention layout of `config`.
pub(super) fn supports(config: &super::config::TextConfig) -> bool {
    (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    ) == (HEADS, KV_HEADS, DIM)
}

/// The rows of one window and where it continues from.
pub(super) struct WindowTree {
    depths: Vec<i32>,
    chain: bool,
    /// Per row its depth, then the rows of its path from row 0 on.
    paths: Array,
    /// Each row's position in the text.
    positions: Array,
    base: i32,
}

impl WindowTree {
    /// `parents[row]` is the row that `row` follows, -1 for row 0, whose
    /// position is `base`.
    pub(super) fn new(parents: &[i32], base: i32) -> Result<Self> {
        let chain = (-1..)
            .zip(parents)
            .all(|(before, &parent)| parent == before);
        ensure!(
            (1..=if chain { CHAIN_ROWS } else { MAX_ROWS }).contains(&parents.len())
                && parents[0] == -1
                && parents
                    .iter()
                    .enumerate()
                    .skip(1)
                    .all(|(row, &p)| p >= 0 && (p as usize) < row),
            "invalid Muse Glimmer window tree {parents:?}"
        );
        ensure!(base >= 0, "invalid Muse Glimmer window position {base}");
        let rows = parents.len();
        let mut depths = vec![0_i32; rows];
        let mut paths: Vec<Vec<i32>> = Vec::with_capacity(rows);
        for (row, &parent) in parents.iter().enumerate() {
            let mut path = match usize::try_from(parent) {
                Ok(parent) => {
                    depths[row] = depths[parent] + 1;
                    paths[parent].clone()
                }
                Err(_) => Vec::new(),
            };
            path.push(row as i32);
            paths.push(path);
        }
        let mut flat = Vec::with_capacity(rows * STRIDE as usize);
        for (row, path) in paths.iter().enumerate() {
            flat.push(depths[row]);
            flat.extend(path);
            flat.resize(STRIDE as usize * (row + 1), 0);
        }
        let positions: Vec<i32> = depths.iter().map(|depth| base + depth).collect();
        Ok(Self {
            chain,
            depths,
            paths: (flat.as_slice(), &[flat.len() as i32][..]).try_into()?,
            positions: (positions.as_slice(), &[rows as i32][..]).try_into()?,
            base,
        })
    }

    pub(super) fn chain(rows: usize, base: i32) -> Result<Self> {
        Self::new(&(-1..rows as i32 - 1).collect::<Vec<_>>(), base)
    }

    pub(super) fn rows(&self) -> usize {
        self.depths.len()
    }
}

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

fn ints(values: &[i32]) -> Result<Array> {
    Ok((values, &[values.len() as i32][..]).try_into()?)
}

/// `x + post(y)` in the fp32 stream and its `next` norm in BF16, for rows
/// `x` `[.., hidden]` and a sublayer's output `y`: each norm is a scale and
/// its epsilon. One dispatch for two norms, the sum and the casts between.
pub(super) fn norms_on(
    x: &Array,
    y: &Array,
    post: (&Array, f32),
    next: (&Array, f32),
    t: StreamOrDevice,
) -> Result<(Array, Array)> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let hidden = *x.shape().as_slice().last().unwrap_or(&0);
    ensure!(
        x.shape() == y.shape()
            && x.dtype() == Dtype::Float32
            && y.dtype() == Dtype::Bfloat16
            && [post.0, next.0]
                .iter()
                .all(|w| w.shape().as_slice() == [hidden] && w.dtype() == Dtype::Float32),
        "Muse Glimmer window norm layout"
    );
    let rows = x.shape().as_slice().iter().product::<i32>() / hidden;
    let params = ints(&[hidden, post.1.to_bits() as i32, next.1.to_bits() as i32])?;
    let x = mlx::ops::shape::contiguous_on(x, false, t)?;
    let y = mlx::ops::shape::contiguous_on(y, false, t)?;
    let mut out = built(
        &SLOT,
        "ironmlx_muse_glimmer_window_norms",
        &["x", "y", "w_post", "w_next", "params"],
        &["stream", "normalized"],
        "",
        include_str!("window_norms.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&x, &y, post.0, next.0, &params])
    .output_shapes(&[x.shape(), x.shape()])
    .output_dtypes(&[Dtype::Float32, Dtype::Bfloat16])
    .grid(1024 * rows, 1, 1)
    .threadgroup(1024, 1, 1)
    .stream(t)
    .dispatch()?;
    let normalized = out.take_at(1)?;
    Ok((out.take_at(0)?, normalized))
}

/// Rows the query buffer holds: whole tiles of the widest product.
fn padded(rows: i32) -> i32 {
    (rows + 3) / 4 * 4
}

/// The normalized and rotated queries `[2, padded rows, 16, 128]` and keys
/// `[1, 2, rows, 128]` of a window, from the projections `q` `[1, rows, 4096]`
/// and `k` `[1, rows, 256]`. `rope_theta`: `None` for a layer without
/// positions.
pub(super) fn heads_on(
    q: &Array,
    k: &Array,
    tree: &WindowTree,
    eps: f32,
    rope_theta: Option<f32>,
    t: StreamOrDevice,
) -> Result<(Array, Array)> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let rows = tree.rows() as i32;
    ensure!(
        q.shape().as_slice() == [1, rows, HEADS * DIM]
            && k.shape().as_slice() == [1, rows, KV_HEADS * DIM]
            && [q, k].iter().all(|a| a.dtype() == Dtype::Bfloat16),
        "Muse Glimmer window projection layout"
    );
    let params = ints(&[
        rows,
        padded(rows),
        eps.to_bits() as i32,
        i32::from(rope_theta.is_some()),
        rope_theta.unwrap_or(1.0).log2().to_bits() as i32,
    ])?;
    let q = mlx::ops::shape::contiguous_on(q, false, t)?;
    let k = mlx::ops::shape::contiguous_on(k, false, t)?;
    let mut out = built(
        &SLOT,
        "ironmlx_muse_glimmer_window_heads",
        &["q", "k", "positions", "params"],
        &["queries", "keys"],
        "",
        include_str!("window_heads.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&q, &k, &tree.positions, &params])
    .output_shapes(&[
        Shape::from([KV_HEADS, padded(rows), HEADS / KV_HEADS, DIM]),
        Shape::from([1, KV_HEADS, rows, DIM]),
    ])
    .output_dtypes(&[Dtype::Bfloat16; 2])
    .grid(32 * rows * (HEADS + KV_HEADS), 1, 1)
    .threadgroup(32, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// The gated attention `[1, rows, 4096]` of a window. `keys` and `values`
/// `[1, 2, T, 128]` hold the positions from `held` on and then the window's
/// rows in their own order; `window` is the sliding window, 0 for none.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_on(
    queries: &Array,
    keys: &Array,
    values: &Array,
    gate: &Array,
    tree: &WindowTree,
    held: i32,
    window: i32,
    scale: f32,
    t: StreamOrDevice,
) -> Result<Array> {
    static RUNS: OnceLock<MetalKernel> = OnceLock::new();
    static ATTEND: OnceLock<MetalKernel> = OnceLock::new();
    static JOIN: OnceLock<MetalKernel> = OnceLock::new();
    let rows = tree.rows() as i32;
    let base = tree.base;
    ensure!(
        keys.shape().as_slice() == [1, KV_HEADS, base - held + rows, DIM]
            && values.shape() == keys.shape()
            && queries.shape().as_slice() == [KV_HEADS, padded(rows), HEADS / KV_HEADS, DIM]
            && gate.shape().as_slice() == [1, rows, HEADS * DIM]
            && (0..=base).contains(&held)
            && [queries, keys, values, gate]
                .iter()
                .all(|a| a.dtype() == Dtype::Bfloat16),
        "Muse Glimmer window attention layout"
    );
    // The runs of 64 positions the window may touch, and how many paths
    // through them there are to copy.
    let runs = if base % 64 + rows > 64 { 2 } else { 1 };
    let own = if tree.chain { 1 } else { rows };
    // The runs of 64 keys any row may read, from the first a window of the
    // shallowest row reaches to the one the deepest row ends in: only their
    // classes are run, at most every class.
    let classes = if window > 0 { WINDOW_CLASSES } else { CLASSES };
    let low = held.max(if window > 0 { base + 1 - window } else { 0 }) / 64;
    let live = ((base + rows + 63) / 64 - low).clamp(1, classes);
    let params = ints(&[
        rows,
        base,
        held,
        runs,
        own,
        window,
        padded(rows),
        scale.to_bits() as i32,
        low,
        live,
    ])?;
    let copies = own * runs + 1;
    let mut copied = built(
        &RUNS,
        "ironmlx_muse_glimmer_window_runs",
        &["k", "v", "paths", "params"],
        &["keys", "values"],
        "",
        include_str!("window_runs.metal"),
    )?
    .dispatch_builder()
    .inputs(&[keys, values, &tree.paths, &params])
    .output_shapes(&[
        Shape::from([copies, KV_HEADS, 64, DIM]),
        Shape::from([copies, KV_HEADS, 64, DIM]),
    ])
    .output_dtypes(&[Dtype::Bfloat16; 2])
    .template_int("STRIDE", STRIDE)
    .grid(DIM / 4, 64 * KV_HEADS * copies, 1)
    .threadgroup(DIM / 4, 16, 1)
    .stream(t)
    .dispatch()?;
    let (own_k, own_v) = (copied.take_at(0)?, copied.take_at(0)?);
    let each = if rows == 1 { 1 } else { 4 };
    let mut parts = built(
        &ATTEND,
        "ironmlx_muse_glimmer_window_attend",
        &["queries", "k", "v", "own_k", "own_v", "paths", "params"],
        &["partials", "sums"],
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
         using namespace mpp::tensor_ops;\n",
        include_str!("window_attend.metal"),
    )?
    .dispatch_builder()
    .inputs(&[queries, keys, values, &own_k, &own_v, &tree.paths, &params])
    .output_shapes(&[
        Shape::from([rows, HEADS, live, DIM]),
        Shape::from([rows, HEADS, live]),
    ])
    .output_dtypes(&[Dtype::Float32; 2])
    .template_int("STRIDE", STRIDE)
    .template_int("CLASSES", classes)
    .template_int("ROWS", each)
    .grid(128 * live, (rows + each - 1) / each, KV_HEADS)
    .threadgroup(128, 1, 1)
    .stream(t)
    .dispatch()?;
    let (partials, sums) = (parts.take_at(0)?, parts.take_at(0)?);
    let gate = mlx::ops::shape::contiguous_on(gate, false, t)?;
    let mut out = built(
        &JOIN,
        "ironmlx_muse_glimmer_window_join",
        &["partials", "sums", "gate", "span"],
        &["out"],
        "",
        include_str!("window_join.metal"),
    )?
    .dispatch_builder()
    .inputs(&[&partials, &sums, &gate, &ints(&[low % classes, live])?])
    .output_shapes(&[Shape::from([1, rows, HEADS * DIM])])
    .output_dtypes(&[Dtype::Bfloat16])
    .template_int("CLASSES", classes)
    .grid(DIM, rows * HEADS, 1)
    .threadgroup(DIM, 1, 1)
    .stream(t)
    .dispatch()?;
    Ok(out.take_at(0)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::ops::{indexing, shape};
    use serial_test::serial;

    fn normal(dims: &[i32], seed: u64) -> Result<Array> {
        Ok(mlx::random::normal()
            .shape(dims)
            .key(&mlx::random::key(seed)?)
            .sample()?
            .astype(Dtype::Bfloat16)?)
    }

    fn values_of(a: &Array) -> Result<Vec<f32>> {
        let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
        ensure!(values.iter().all(|v| v.is_finite()), "value is not finite");
        Ok(values)
    }

    /// The fused norms are MLX's norm, sum and norm bit for bit, over rows of
    /// very different sizes and whichever rows share the pass.
    #[test]
    #[serial(mlx_metal)]
    fn fused_norms_are_the_separate_ones() -> Result<()> {
        let t = StreamOrDevice::default();
        let (rows, hidden) = (16, 6656);
        let number = |v: f32| -> Result<Array> { Ok((&[v][..], &[1][..]).try_into()?) };
        let sizes = &normal(&[1, rows, 1], 5)?.astype(Dtype::Float32)? * &number(30.0)?;
        let x = &normal(&[1, rows, hidden], 1)?.astype(Dtype::Float32)? * &sizes;
        let y = (&normal(&[1, rows, hidden], 2)?.astype(Dtype::Float32)? * &sizes)
            .astype(Dtype::Bfloat16)?;
        let scale = |seed: u64| -> Result<Array> {
            Ok(
                &(&normal(&[hidden], seed)?.astype(Dtype::Float32)? * &number(0.1)?)
                    + &number(1.0)?,
            )
        };
        let (post, next) = (scale(3)?, scale(4)?);
        let (post_eps, next_eps) = (1e-6, 1e-5);
        let normed = mlx::fast::rms_norm_on(&y.astype(Dtype::Float32)?, Some(&post), post_eps, t)?;
        let stream = x.try_add_on(&normed, t)?;
        let normalized =
            mlx::fast::rms_norm_on(&stream, Some(&next), next_eps, t)?.astype(Dtype::Bfloat16)?;
        let (got_stream, got_normalized) =
            norms_on(&x, &y, (&post, post_eps), (&next, next_eps), t)?;
        let same = |a: &Array, b: &Array| -> Result<bool> {
            let (a, b) = (values_of(a)?, values_of(b)?);
            Ok(a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()))
        };
        assert!(same(&got_stream, &stream)?, "the stream's bits");
        assert!(same(&got_normalized, &normalized)?, "the next norm's bits");
        for part in [1, 5] {
            let first =
                |a: &Array| indexing::slice_on(a, &[0, 0, 0][..], &[1, part, hidden][..], t);
            let (s, n) = norms_on(
                &first(&x)?,
                &first(&y)?,
                (&post, post_eps),
                (&next, next_eps),
                t,
            )?;
            assert!(
                same(&s, &first(&got_stream)?)? && same(&n, &first(&got_normalized)?)?,
                "{part} rows"
            );
        }
        Ok(())
    }

    #[test]
    fn trees_know_their_paths() -> Result<()> {
        let tree = WindowTree::new(&[-1, 0, 0, 1, 2, 4], 70)?;
        assert!(!tree.chain);
        assert_eq!(tree.depths, [0, 1, 1, 2, 2, 3]);
        assert_eq!(tree.positions.to_vec::<i32>()?, [70, 71, 71, 72, 72, 73]);
        let paths = tree.paths.to_vec::<i32>()?;
        assert_eq!(paths[5 * STRIDE as usize..][..5], [3, 0, 2, 4, 5]);
        assert!(WindowTree::chain(16, 0)?.chain);
        assert!(WindowTree::new(&[-1, 1], 0).is_err());
        assert!(WindowTree::new(&[0], 0).is_err());
        // A chain may be wider than a tree.
        let wide = WindowTree::chain(CHAIN_ROWS, 5)?;
        assert!(wide.chain);
        assert_eq!(wide.positions.to_vec::<i32>()?[CHAIN_ROWS - 1], 36);
        assert!(WindowTree::chain(CHAIN_ROWS + 1, 0).is_err());
        let mut tree: Vec<i32> = (-1..MAX_ROWS as i32).collect();
        tree[MAX_ROWS] = 0;
        assert!(WindowTree::new(&tree, 0).is_err());
        Ok(())
    }

    /// Every row of a chain or a tree has the bits of decoding its path one
    /// token at a time, with any part of the history that its window does not
    /// reach dropped, and the values of MLX's attention.
    #[test]
    #[serial(mlx_metal)]
    fn a_rows_attention_does_not_depend_on_its_window() -> Result<()> {
        if !crate::nn::m5_affine4::tensor_unit_available() {
            return Ok(());
        }
        let t = StreamOrDevice::default();
        let scale = 3.87 * (DIM as f32).powf(-0.5);
        let eps = 1e-5;
        for (base, window, theta) in [
            (0, 0, None),
            (9, 2048, Some(500_000.0)),
            (60, 0, None),
            (3000, 0, None),
            (2050, 2048, Some(500_000.0)),
            (4095, 2048, Some(500_000.0)),
        ] {
            // The history's keys as the heads kernel leaves them.
            let history = mlx::fast::rms_norm_on(&normal(&[1, 2, base, DIM], 1)?, None, eps, t)?;
            let history_v = normal(&[1, 2, base, DIM], 2)?;
            let rows = CHAIN_ROWS as i32;
            let q = normal(&[1, rows, HEADS * DIM], 3)?;
            let k = normal(&[1, rows, KV_HEADS * DIM], 4)?;
            let v = normal(&[1, KV_HEADS, rows, DIM], 5)?;
            let gate = normal(&[1, rows, HEADS * DIM], 6)?;
            let take = |a: &Array, rows: &[i32], axis| -> Result<Array> {
                Ok(indexing::take_on(a, &ints(rows)?, axis, t)?)
            };
            // The window over `tree` whose row i holds the inputs of `of[i]`,
            // with the history from `held` on.
            let run = |parents: &[i32], of: &[i32], held: i32| -> Result<Vec<f32>> {
                let tree = WindowTree::new(parents, base)?;
                let (queries, keys) =
                    heads_on(&take(&q, of, 1)?, &take(&k, of, 1)?, &tree, eps, theta, t)?;
                let old =
                    |a: &Array| indexing::slice_on(a, [0, 0, held, 0], [1, KV_HEADS, base, DIM], t);
                let all_k = shape::concatenate_on(&[&old(&history)?, &keys], 2, t)?;
                let all_v = shape::concatenate_on(&[&old(&history_v)?, &take(&v, of, 2)?], 2, t)?;
                let out = attend_on(
                    &queries,
                    &all_k,
                    &all_v,
                    &take(&gate, of, 1)?,
                    &tree,
                    held,
                    window,
                    scale,
                    t,
                )?;
                values_of(&out)
            };
            let each = (HEADS * DIM) as usize;
            let chain: Vec<i32> = (-1..rows - 1).collect();
            let all: Vec<i32> = (0..rows).collect();
            let whole = run(&chain, &all, 0)?;
            let reach = if window > 0 {
                (base - window + 1).max(0)
            } else {
                0
            };
            for width in [1_usize, 2, 3, 5, 8, 11, 16, 17, 27] {
                for held in [0, reach / 2, reach] {
                    let got = run(&chain[..width], &all[..width], held)?;
                    assert!(
                        got == whole[..width * each],
                        "{width} rows at {base} from {held}"
                    );
                }
            }
            // Two paths through the same inputs: both match the chain's rows
            // up to where they end.
            let parents = [-1, 0, 0, 1, 2, 3, 4, 5, 6, 7];
            let of = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5];
            let got = run(&parents, &of, reach)?;
            for (row, &input) in of.iter().enumerate() {
                assert!(
                    got[row * each..][..each] == whole[input as usize * each..][..each],
                    "tree row {row} at {base}"
                );
            }
            // MLX's attention over the same values.
            let wide = |a: &Array| a.astype_on(Dtype::Float32, t);
            let tree = WindowTree::chain(rows as usize, base)?;
            let (queries, keys) = heads_on(&q, &k, &tree, eps, theta, t)?;
            let queries = queries
                .transpose_axes_on([0, 2, 1, 3], t)?
                .reshape_on([1, HEADS, rows, DIM], t)?;
            let all_k = shape::concatenate_on(&[&history, &keys], 2, t)?;
            let all_v = shape::concatenate_on(&[&history_v, &v], 2, t)?;
            let keys = base + rows;
            let mask: Vec<bool> = (0..rows)
                .flat_map(|row| {
                    let at = base + row;
                    (0..keys).map(move |p| p <= at && (window == 0 || p > at - window))
                })
                .collect();
            let mask: Array = (mask.as_slice(), &[1, 1, rows, keys][..]).try_into()?;
            let expected = mlx::fast::scaled_dot_product_attention_on(
                &wide(&queries)?,
                &wide(&all_k)?,
                &wide(&all_v)?,
                scale,
                "array",
                Some(&mask),
                None,
                t,
            )?
            .transpose_axes_on([0, 2, 1, 3], t)?
            .reshape_on([1, rows, HEADS * DIM], t)?
            .try_mul_on(&wide(&gate)?.sigmoid_on(t)?, t)?;
            let expected = values_of(&expected)?;
            let (mut error, mut norm) = (0.0_f64, 0.0_f64);
            for (a, b) in whole.iter().zip(&expected) {
                error += f64::from(a - b).powi(2);
                norm += f64::from(*b).powi(2);
            }
            let error = (error / norm).sqrt();
            assert!(error < 4e-3, "relative error {error} at {base}");
        }
        Ok(())
    }
}
