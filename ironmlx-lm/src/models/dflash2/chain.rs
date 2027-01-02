//! Device-side window resolution: the target's tokens, how many proposals
//! they accept and the next anchor, so the next draft can follow the verify
//! on the GPU without waiting for the host.
use crate::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// `(kept, anchor)` of a verified window: the target context rows that stay
/// (`[1]`, accepted proposals plus the old anchor) and the token after them
/// (`[1, 1]`). `draft` is `[1, w]`, `target` holds the `w + 1` target tokens.
pub fn resolve_on(draft: &Array, target: &Array, t: StreamOrDevice) -> Result<(Array, Array)> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let width = i32::try_from(draft.size())?;
    anyhow::ensure!(
        width > 0
            && target.size() == draft.size() + 1
            && draft.dtype() == Dtype::Uint32
            && target.dtype() == Dtype::Uint32,
        "DFlash2 chained window token layout"
    );
    if SLOT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_resolve")
            .inputs(&["draft", "target"])
            .outputs(&["kept", "anchor"])
            .source(
                r#"
                int accepted = 0;
                while (accepted < W && draft[accepted] == target[accepted])
                  ++accepted;
                kept[0] = accepted + 1;
                anchor[0] = target[accepted];
                "#,
            )
            .build()?;
        let _ = SLOT.set(built);
    }
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[draft, target])
        .output_shapes(&[Shape::from([1]), Shape::from([1, 1])])
        .output_dtypes(&[Dtype::Int32, Dtype::Uint32])
        .template_int("W", width)
        .grid(1, 1, 1)
        .threadgroup(1, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// [`resolve_on`] for a window whose rows form a tree: row `i` holds token
/// `draft[i - 1]` after row `parents[i]`. Also returns the rows of the path
/// the target's tokens take, filled up with row 0 (`[w + 1]`).
pub fn resolve_tree_on(
    draft: &Array,
    parents: &Array,
    target: &Array,
    t: StreamOrDevice,
) -> Result<(Array, Array, Array)> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let rows = i32::try_from(target.size())?;
    anyhow::ensure!(
        rows > 1
            && draft.size() + 1 == target.size()
            && parents.size() == target.size()
            && draft.dtype() == Dtype::Uint32
            && target.dtype() == Dtype::Uint32
            && parents.dtype() == Dtype::Int32,
        "DFlash2 chained window tree layout"
    );
    if SLOT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_resolve_tree")
            .inputs(&["draft", "parents", "target"])
            .outputs(&["kept", "anchor", "path"])
            .source(
                r#"
                int count = 1, row = 0;
                path[0] = 0;
                for (int i = 1; i < ROWS; ++i) {
                  if (parents[i] == row && draft[i - 1] == target[row]) {
                    row = i;
                    path[count++] = i;
                  }
                }
                kept[0] = count;
                anchor[0] = target[row];
                for (int i = count; i < ROWS; ++i)
                  path[i] = 0;
                "#,
            )
            .build()?;
        let _ = SLOT.set(built);
    }
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[draft, parents, target])
        .output_shapes(&[Shape::from([1]), Shape::from([1, 1]), Shape::from([rows])])
        .output_dtypes(&[Dtype::Int32, Dtype::Uint32, Dtype::Int32])
        .template_int("ROWS", rows)
        .grid(1, 1, 1)
        .threadgroup(1, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?, out.take_at(0)?))
}

/// Sampling filters the device sampler takes.
#[derive(Debug, Clone, Copy)]
pub struct WindowSampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
}

/// The top-k up to which every target's windows are sampled on the device.
pub const WINDOW_TOP_K: i32 = 31;
/// The widest top-k [`sample_window_on`] and [`reject_window_on`] take.
pub const MAX_WINDOW_TOP_K: i32 = 64;

/// Candidates read for each row under a top-k of `k`, with room for ties at
/// its cutoff, or `None` for one the window kernels do not take.
fn candidates_for(k: i32) -> Option<i32> {
    if takes_top_k(k) {
        Some(32)
    } else {
        (1..=MAX_WINDOW_TOP_K).contains(&k).then_some(96)
    }
}

/// Whether a top-k of `k` is at most [`WINDOW_TOP_K`].
pub fn takes_top_k(k: i32) -> bool {
    (1..=WINDOW_TOP_K).contains(&k)
}

/// One token per row of `logits` (`[rows, vocab]`, BF16), each picked with its
/// uniform: temperature, top-k with its ties, softmax, top-p in (probability,
/// lower id) order, min-p, then the first token in id order whose cumulative
/// probability passes `uniform * total`. Returns `(tokens, certain)`; a row is
/// not certain when its top-k ties may reach past the candidates read, or a
/// logit is not finite, and the caller then samples that window on the host.
/// `None` for filters or layouts it does not take.
pub fn sample_window_on(
    logits: &Array,
    uniforms: &Array,
    filters: WindowSampling,
    t: StreamOrDevice,
) -> Result<Option<(Array, Array)>> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let &[rows, vocab] = logits.shape().as_slice() else {
        return Ok(None);
    };
    let Some(candidates) = candidates_for(filters.top_k) else {
        return Ok(None);
    };
    if filters.temperature <= 0.0
        || !matches!(logits.dtype(), Dtype::Bfloat16 | Dtype::Float32)
        || uniforms.dtype() != Dtype::Float32
        || uniforms.size() != rows as usize
        || vocab < 4096
    {
        return Ok(None);
    }
    let Some(ids) =
        super::topk::block_candidates(&logits.reshape_on([1, rows, vocab], t)?, candidates, t)?
    else {
        return Ok(None);
    };
    if SLOT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_window_sample")
            .inputs(&["ids", "logits", "uniforms", "filters"])
            .outputs(&["tokens", "certain"])
            .source(include_str!("window_sample.metal"))
            .build()?;
        let _ = SLOT.set(built);
    }
    let values = Array::try_from((
        &[
            filters.temperature,
            filters.top_p,
            filters.min_p,
            filters.top_k as f32,
        ][..],
        [4],
    ))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&ids, logits, uniforms, &values])
        .output_shapes(&[Shape::from([1, rows]), Shape::from([1, rows])])
        .output_dtypes(&[Dtype::Uint32, Dtype::Uint32])
        .template_dtype("T", logits.dtype())
        .template_int("V", vocab)
        .template_int("C", candidates)
        .grid(rows, 1, 1)
        .threadgroup(1, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some((out.take_at(0)?, out.take_at(0)?)))
}

/// The candidates [`sample_window_on`] and [`reject_window_on`] read for each
/// row of `logits` (`[rows, vocab]`), largest first, and their logits as
/// fp32: a caller that has to know which tokens a row's filters can keep
/// checks the leading `top_k` and the ones tied with the last of them.
pub fn window_candidates_on(
    logits: &Array,
    top_k: i32,
    t: StreamOrDevice,
) -> Result<Option<(Array, Array)>> {
    let Some(candidates) = candidates_for(top_k) else {
        return Ok(None);
    };
    let &[rows, vocab] = logits.shape().as_slice() else {
        return Ok(None);
    };
    let Some(ids) =
        super::topk::block_candidates(&logits.reshape_on([1, rows, vocab], t)?, candidates, t)?
    else {
        return Ok(None);
    };
    let ids = ids.reshape_on([rows, candidates], t)?;
    let values = mlx::ops::indexing::take_along_axis_on(logits, &ids, 1, t)?;
    let values = mlx::ops::cast::astype_on(&values, Dtype::Float32, t)?;
    Ok(Some((ids, values)))
}

/// How many of a row's candidates (logits largest first) its top-k keeps:
/// `top_k` and those tied with the last of them. `None` when the ties may
/// reach past the candidates read, or a logit is not finite.
pub fn kept_candidates(values: &[f32], top_k: i32) -> Option<usize> {
    let k = usize::try_from(top_k)
        .ok()
        .filter(|&k| k >= 1 && k < values.len())?;
    let cutoff = values[k - 1];
    if !values[0].is_finite() || !cutoff.is_finite() || values[values.len() - 1] >= cutoff {
        return None;
    }
    Some(
        k + values[k..]
            .iter()
            .take_while(|&&value| value >= cutoff)
            .count(),
    )
}

/// [`sample_window_on`]'s pick for one row whose logits are masked, from
/// the candidates that stay: `ids` and `values` are the row's candidates the
/// mask allows, largest logit first (lower id first among equals). `None`
/// when the top-k and its ties may reach past them, and the caller then
/// samples the masked row in full.
pub fn sample_candidates(
    ids: &[u32],
    values: &[f32],
    filters: WindowSampling,
    uniform: f32,
) -> Option<u32> {
    let count = kept_candidates(values, filters.top_k)?;
    let top = values[0];
    let mut p: Vec<f32> = values[..count]
        .iter()
        .map(|&value| ((value - top) / filters.temperature).exp())
        .collect();
    let total: f32 = p.iter().sum();
    let (mut kept, mut mass) = (0, 0.0_f32);
    while kept < count && (filters.top_p >= 1.0 || mass < filters.top_p) {
        p[kept] /= total;
        mass += p[kept];
        kept += 1;
    }
    let least = filters.min_p * p[0];
    let mut order: Vec<usize> = (0..kept).filter(|&i| p[i] > 0.0 && p[i] >= least).collect();
    order.sort_by_key(|&i| ids[i]);
    let sum: f32 = order.iter().map(|&i| p[i]).sum();
    let threshold = uniform * sum;
    let mut cumulative = 0.0_f32;
    for &i in &order {
        cumulative += p[i];
        if cumulative > threshold {
            return Some(ids[i]);
        }
    }
    order.last().map(|&i| ids[i])
}

/// How a sampled draft draws a row's children: the seed of its noise and
/// the temperature of the distribution it draws from.
#[derive(Debug, Clone, Copy)]
pub struct Draw {
    pub seed: u64,
    pub temperature: f32,
}

/// [`sample_window_on`] where a draft drew its rows' children (`draws`, the
/// fourth array of the proposal tree, of `nodes` rows): each row tests the
/// draws of its own in the order drawn, by recursive rejection sampling, so
/// its token is a draw from the same filtered distribution and more often one
/// the draft proposed. Only the first `drawn` rows test draws, and none from
/// `nodes` on: the others, as those a caller put behind the draft's, take a
/// plain draw each. `seeds` is `[rows, 2]`.
pub fn reject_window_on(
    logits: &Array,
    seeds: &Array,
    filters: WindowSampling,
    draws: &Array,
    drawn: i32,
    t: StreamOrDevice,
) -> Result<Option<(Array, Array)>> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let &[rows, vocab] = logits.shape().as_slice() else {
        return Ok(None);
    };
    let &[nodes, 48] = draws.shape().as_slice() else {
        return Ok(None);
    };
    let Some(candidates) = candidates_for(filters.top_k) else {
        return Ok(None);
    };
    if filters.temperature <= 0.0
        || !matches!(logits.dtype(), Dtype::Bfloat16 | Dtype::Float32)
        || seeds.dtype() != Dtype::Uint32
        || seeds.shape().as_slice() != [rows, 2]
        || draws.dtype() != Dtype::Uint32
        || vocab < 4096
    {
        return Ok(None);
    }
    let Some(ids) =
        super::topk::block_candidates(&logits.reshape_on([1, rows, vocab], t)?, candidates, t)?
    else {
        return Ok(None);
    };
    if SLOT.get().is_none() {
        let built = MetalKernel::builder("ironmlx_dflash2_window_reject")
            .inputs(&["ids", "logits", "seeds", "filters", "draws"])
            .outputs(&["tokens", "certain"])
            .source(include_str!("window_reject.metal"))
            .build()?;
        let _ = SLOT.set(built);
    }
    let values = Array::try_from((
        &[
            filters.temperature,
            filters.top_p,
            filters.min_p,
            filters.top_k as f32,
            drawn.clamp(0, nodes) as f32,
        ][..],
        [5],
    ))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&ids, logits, seeds, &values, draws])
        .output_shapes(&[Shape::from([1, rows]), Shape::from([1, rows])])
        .output_dtypes(&[Dtype::Uint32, Dtype::Uint32])
        .template_dtype("T", logits.dtype())
        .template_int("V", vocab)
        .template_int("C", candidates)
        .grid(rows, 1, 1)
        .threadgroup(1, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(Some((out.take_at(0)?, out.take_at(0)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib")).unwrap();
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn resolve_keeps_the_accepted_prefix_and_the_target_after_it() -> Result<()> {
        setup();
        for (draft, target, kept, anchor) in [
            (&[5u32, 6, 7][..], &[5u32, 6, 7, 8][..], 4, 8),
            (&[5, 6, 7], &[5, 9, 7, 8], 2, 9),
            (&[5, 6, 7], &[4, 6, 7, 8], 1, 4),
        ] {
            let d = Array::try_from((draft, [1, 3]))?;
            let t = Array::try_from((target, [1, 4]))?;
            let (k, a) = resolve_on(&d, &t, ().into())?;
            assert_eq!(k.to_vec::<i32>()?, [kept]);
            assert_eq!(a.to_vec::<u32>()?, [anchor]);
        }
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn resolve_follows_the_target_down_the_tree() -> Result<()> {
        setup();
        // 0 -> {1: 5, 2: 6}, 1 -> 3: 7, 2 -> {4: 7, 5: 8}, 4 -> 6: 9
        let draft = Array::try_from((&[5u32, 6, 7, 7, 8, 9][..], [1, 6]))?;
        let parents = Array::try_from((&[-1, 0, 0, 1, 2, 2, 4][..], [7]))?;
        for (target, path, anchor) in [
            ([6u32, 0, 7, 0, 9, 0, 3], &[0, 2, 4, 6][..], 3),
            ([6, 0, 8, 0, 9, 4, 3], &[0, 2, 5], 4),
            ([5, 1, 7, 0, 9, 4, 3], &[0, 1], 1),
            ([2, 1, 7, 0, 9, 4, 3], &[0], 2),
        ] {
            let target = Array::try_from((&target[..], [1, 7]))?;
            let (k, a, p) = resolve_tree_on(&draft, &parents, &target, ().into())?;
            let mut rows = path.to_vec();
            rows.resize(7, 0);
            assert_eq!(k.to_vec::<i32>()?, [path.len() as i32]);
            assert_eq!(a.to_vec::<u32>()?, [anchor]);
            assert_eq!(p.to_vec::<i32>()?, rows);
        }
        Ok(())
    }

    /// The device picks the host sampler's token for the same uniform.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn device_sampling_matches_the_host_sampler() -> Result<()> {
        use ironmlx_core::sampler::{prepare_target_tokens_with_uniforms_batch, Sampler};
        setup();
        const V: i32 = 8192;
        const ROWS: i32 = 8;
        let mut certain_rows = 0;
        let mut masked_rows = 0;
        for round in 0..40u64 {
            let key = mlx::random::key(round)?;
            let x = mlx::random::normal()
                .shape([ROWS, V])
                .key(&key)
                .sample()?
                .astype(Dtype::Float32)?;
            let spread = Array::try_from((&[1.0 + (round % 5) as f32][..], ()))?;
            let dtype = [Dtype::Bfloat16, Dtype::Float32][round as usize % 2];
            let x = (&x * &spread).astype(dtype)?;
            let u: Vec<f32> = (0..ROWS)
                .map(|r| ((round * 8 + r as u64) as f32 * 0.618_034) % 1.0)
                .collect();
            let uniforms = Array::try_from((u.as_slice(), [ROWS]))?;
            let filters = WindowSampling {
                temperature: 0.7 + 0.1 * (round % 4) as f32,
                top_k: [20, 12, 32, 64][round as usize / 2 % 4],
                top_p: [0.95, 0.8, 1.0][round as usize % 3],
                min_p: [0.0, 0.05][round as usize % 2],
            };
            let mut sampler = Sampler::greedy()
                .with_temperature(filters.temperature)
                .with_top_k(filters.top_k)
                .with_top_p(filters.top_p);
            sampler.min_p = Some(filters.min_p);
            let host = prepare_target_tokens_with_uniforms_batch(
                &vec![&sampler; ROWS as usize],
                &x,
                &vec![&[][..]; ROWS as usize],
            )?
            .sample(&u)?;
            let (tokens, certain) = sample_window_on(&x, &uniforms, filters, ().into())?.unwrap();
            let (tokens, certain) = (tokens.to_vec::<u32>()?, certain.to_vec::<u32>()?);
            for r in 0..ROWS as usize {
                if certain[r] == 1 {
                    certain_rows += 1;
                    assert_eq!(tokens[r], host[r], "round {round} row {r}");
                }
            }
            // The candidates a constrained window reads give the same picks.
            let (ids, values) = window_candidates_on(&x, filters.top_k, ().into())?.unwrap();
            let (ids, values) = (ids.to_vec::<u32>()?, values.to_vec::<f32>()?);
            let each = ids.len() / ROWS as usize;
            for r in 0..ROWS as usize {
                let picked = sample_candidates(
                    &ids[r * each..(r + 1) * each],
                    &values[r * each..(r + 1) * each],
                    filters,
                    u[r],
                );
                assert_eq!(picked.is_some(), certain[r] == 1, "round {round} row {r}");
                if let Some(picked) = picked {
                    assert_eq!(picked, tokens[r], "round {round} row {r}");
                }
            }
            // A mask over the row: the candidates it leaves give the pick
            // of the masked logits, wherever they settle it.
            let refused = |token: u32| (token as u64 * 2_654_435_761 + round) % 5 == 0;
            let additive: Vec<f32> = (0..V as u32)
                .map(|token| {
                    if refused(token) {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
                .collect();
            let additive = Array::try_from((additive.as_slice(), [1, V]))?.astype(dtype)?;
            let masked = prepare_target_tokens_with_uniforms_batch(
                &vec![&sampler; ROWS as usize],
                &(&x + &additive),
                &vec![&[][..]; ROWS as usize],
            )?
            .sample(&u)?;
            for r in 0..ROWS as usize {
                let (left, kept): (Vec<u32>, Vec<f32>) = ids[r * each..(r + 1) * each]
                    .iter()
                    .zip(&values[r * each..(r + 1) * each])
                    .filter(|(&id, _)| !refused(id))
                    .map(|(&id, &value)| (id, value))
                    .unzip();
                if let Some(picked) = sample_candidates(&left, &kept, filters, u[r]) {
                    masked_rows += 1;
                    assert_eq!(picked, masked[r], "masked round {round} row {r}");
                }
            }
        }
        assert!(certain_rows > 300, "only {certain_rows} rows certain");
        assert!(masked_rows > 200, "only {masked_rows} masked rows settled");
        Ok(())
    }
    /// Whatever children a draft drew, a row's token is a draw from its
    /// filtered distribution, and a single draw is kept as often as the two
    /// distributions overlap.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rejection_sampling_keeps_the_target_distribution() -> Result<()> {
        setup();
        const V: i32 = 8192;
        const ROWS: i32 = 16384;
        const K: usize = 20;
        let mut state = 0x1234_5678_u64;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let x = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        // One row of logits for every trial: 20 tokens stand out, and no two
        // of the others, which a wider top-k reaches, are equal.
        let mut row: Vec<f32> = (0..V).map(|i| -40.0 - 0.001 * i as f32).collect();
        let top: Vec<u32> = (0..K as u32).map(|i| 37 + i * 191).collect();
        let heights = [
            4.0, 3.5, 3.25, 2.5, 2.0, 1.75, 1.0, 0.5, 0.25, 0.0, -0.5, -0.75, -1.0, -1.5, -2.0,
            -2.5, -3.0, -3.5, -4.0, -4.5_f32,
        ];
        for (token, height) in top.iter().zip(heights) {
            row[*token as usize] = height;
        }
        let weights: Vec<f64> = heights.iter().map(|h| f64::from(*h).exp()).collect();
        let total: f64 = weights.iter().sum();
        let p: Vec<f64> = weights.iter().map(|w| w / total).collect();
        // The draft's candidates: some of the target's tokens out of order,
        // some it gives no weight, with probabilities of its own.
        let candidates: Vec<u32> = (0..16)
            .map(|i| {
                if i % 3 == 2 {
                    3000 + i
                } else {
                    top[(i * 5 % 16) as usize]
                }
            })
            .collect();
        let raw: Vec<f64> = (0..16)
            .map(|i| 1.0 / (1.0 + ((i * 7) % 16) as f64))
            .collect();
        let raw_total: f64 = raw.iter().sum();
        let q: Vec<f64> = raw.iter().map(|w| w / raw_total).collect();
        let logits = Array::try_from((row.as_slice(), [1, V]))?;
        let logits = mlx::ops::shape::broadcast_to(&logits, &[ROWS, V][..])?;
        let mut draws = Vec::with_capacity(ROWS as usize * 48);
        let mut seeds = Vec::with_capacity(ROWS as usize * 2);
        let mut first = vec![u32::MAX; ROWS as usize];
        for trial in 0..ROWS as usize {
            // Draws without replacement, in the order of their Gumbel keys.
            let mut keys: Vec<(f64, usize)> = (0..16)
                .map(|i| {
                    let u = ((next() >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
                    (q[i].ln() - (-u.ln()).ln(), i)
                })
                .collect();
            keys.sort_by(|a, b| b.0.total_cmp(&a.0));
            let shown = trial % 5;
            let mut rank = [255_u32; 16];
            for (turn, (_, i)) in keys.iter().take(shown).enumerate() {
                rank[*i] = turn as u32;
            }
            if shown == 1 {
                first[trial] = candidates[keys[0].1];
            }
            draws.extend(&candidates);
            draws.extend(q.iter().map(|v| (*v as f32).to_bits()));
            draws.extend(rank);
            let seed = next();
            seeds.extend([seed as u32, (seed >> 32) as u32]);
        }
        let draws = Array::try_from((draws.as_slice(), [ROWS, 48]))?;
        let seeds = Array::try_from((seeds.as_slice(), [ROWS, 2]))?;
        // One draw is kept at the overlap of the two distributions.
        let overlap: f64 = candidates
            .iter()
            .zip(&q)
            .map(|(token, chance)| {
                top.iter()
                    .position(|t| t == token)
                    .map_or(0.0, |i| chance.min(p[i]))
            })
            .sum();
        for (top_k, dtype) in [
            (K as i32, Dtype::Bfloat16),
            (K as i32, Dtype::Float32),
            (MAX_WINDOW_TOP_K, Dtype::Float32),
        ] {
            let filters = WindowSampling {
                temperature: 1.0,
                top_k,
                top_p: 1.0,
                min_p: 0.0,
            };
            let (tokens, certain) = reject_window_on(
                &logits.astype(dtype)?,
                &seeds,
                filters,
                &draws,
                ROWS,
                ().into(),
            )?
            .unwrap();
            let (tokens, certain) = (tokens.to_vec::<u32>()?, certain.to_vec::<u32>()?);
            assert!(certain.iter().all(|c| *c == 1));
            // Each count of shown draws alone gives the target's distribution.
            for shown in 0..5 {
                let picked: Vec<u32> = tokens
                    .iter()
                    .enumerate()
                    .filter(|(trial, _)| trial % 5 == shown)
                    .map(|(_, token)| *token)
                    .collect();
                let n = picked.len() as f64;
                for (token, chance) in top.iter().zip(&p) {
                    let seen = picked.iter().filter(|t| *t == token).count() as f64 / n;
                    let slack = 5.0 * (chance * (1.0 - chance) / n).sqrt() + 1e-3;
                    assert!(
                        (seen - chance).abs() < slack,
                        "{shown} draws: token {token} at {seen:.4}, wants {chance:.4}"
                    );
                }
                assert!(picked.iter().all(|t| top.contains(t)));
            }
            let single: Vec<usize> = (0..ROWS as usize).filter(|trial| trial % 5 == 1).collect();
            let kept = single.iter().filter(|&&t| tokens[t] == first[t]).count() as f64
                / single.len() as f64;
            assert!(
                (kept - overlap).abs() < 0.04,
                "kept {kept:.3} of single draws, overlap {overlap:.3}"
            );
            // Rows told to test no draws, as those of a chain the draft did
            // not propose: the first half tests its draws, the rest none.
            let (tokens, certain) = reject_window_on(
                &logits.astype(dtype)?,
                &seeds,
                filters,
                &draws,
                ROWS / 2,
                ().into(),
            )?
            .unwrap();
            let (tokens, certain) = (tokens.to_vec::<u32>()?, certain.to_vec::<u32>()?);
            assert!(certain.iter().all(|c| *c == 1));
            for half in [0, 1] {
                let picked = &tokens[half * ROWS as usize / 2..][..ROWS as usize / 2];
                let n = picked.len() as f64;
                for (token, chance) in top.iter().zip(&p) {
                    let seen = picked.iter().filter(|t| *t == token).count() as f64 / n;
                    let slack = 5.0 * (chance * (1.0 - chance) / n).sqrt() + 1e-3;
                    assert!(
                        (seen - chance).abs() < slack,
                        "half {half}: token {token} at {seen:.4}, wants {chance:.4}"
                    );
                }
            }
            // A row that tests none takes its token whatever the draws hold.
            let blank = Array::zeros((ROWS, 48_i32), Dtype::Uint32)?;
            let (plain, _) = reject_window_on(
                &logits.astype(dtype)?,
                &seeds,
                filters,
                &blank,
                ROWS / 2,
                ().into(),
            )?
            .unwrap();
            let plain = plain.to_vec::<u32>()?;
            assert_eq!(plain[ROWS as usize / 2..], tokens[ROWS as usize / 2..]);
            assert!(tokens.iter().all(|t| top.contains(t)));
        }
        Ok(())
    }
}
