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

/// Candidates [`sample_window_on`] reads for each row.
const CANDIDATES: i32 = 32;

/// Whether [`sample_window_on`] takes a top-k of `k`.
pub fn takes_top_k(k: i32) -> bool {
    (1..CANDIDATES).contains(&k)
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
    if !takes_top_k(filters.top_k)
        || filters.temperature <= 0.0
        || logits.dtype() != Dtype::Bfloat16
        || uniforms.dtype() != Dtype::Float32
        || uniforms.size() != rows as usize
        || vocab < 4096
    {
        return Ok(None);
    }
    let Some(ids) =
        super::topk::block_candidates(&logits.reshape_on([1, rows, vocab], t)?, CANDIDATES, t)?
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
        .template_int("V", vocab)
        .template_int("C", CANDIDATES)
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
        for round in 0..40u64 {
            let key = mlx::random::key(round)?;
            let x = mlx::random::normal()
                .shape([ROWS, V])
                .key(&key)
                .sample()?
                .astype(Dtype::Float32)?;
            let spread = Array::try_from((&[1.0 + (round % 5) as f32][..], ()))?;
            let x = (&x * &spread).astype(Dtype::Bfloat16)?;
            let u: Vec<f32> = (0..ROWS)
                .map(|r| ((round * 8 + r as u64) as f32 * 0.618_034) % 1.0)
                .collect();
            let uniforms = Array::try_from((u.as_slice(), [ROWS]))?;
            let filters = WindowSampling {
                temperature: 0.7 + 0.1 * (round % 4) as f32,
                top_k: 20,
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
        }
        assert!(certain_rows > 300, "only {certain_rows} rows certain");
        Ok(())
    }
}
