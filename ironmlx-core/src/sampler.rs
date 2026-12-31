//! Sampler — full pipeline.
//!
//! Pipeline order (each step optional):
//! 1. repetition penalty (divide-by for tokens in history)
//! 2. frequency / presence penalty (subtract `count*freq + presence`)
//! 3. temperature scaling (zero ⇒ greedy short-circuit)
//! 4. top_k mask
//! 5. min_p mask (relative to top-1 prob)
//! 6. top_p (nucleus) mask
//! 7. greedy: argmax | sample: categorical(num_samples=1)

use mlx::ops::sort;
use mlx::{
    ops::{indexing, reduction, unary, All},
    random, Array, Dtype, MetalKernel, Shape,
};
use std::sync::OnceLock;

use crate::Result;

// Compile-time verification that Sampler is a pure config POD.
const _: () = {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    fn assert_clone<T: Clone>() {}
    fn assert_copy<T: Copy>() {}
    let _ = assert_send::<Sampler>;
    let _ = assert_sync::<Sampler>;
    let _ = assert_clone::<Sampler>;
    let _ = assert_copy::<Sampler>;
};

/// Configurable sampler — pure config POD. Build via [`Sampler::greedy`]
/// then chain `with_*` setters. PRNG state is managed externally via
/// `prng_state: &mut Array` (3e.2) rather than stored inside this struct.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    /// Temperature; `<= 0` short-circuits to greedy argmax.
    pub temperature: f32,
    /// Optional top-k filter applied before sampling.
    pub top_k: Option<i32>,
    /// Optional top-p (nucleus) probability mass cap.
    pub top_p: Option<f32>,
    /// Optional min-p relative threshold (vs. top-1 prob).
    pub min_p: Option<f32>,
    /// Optional repetition penalty (divides logits of history tokens).
    pub repetition_penalty: Option<f32>,
    /// Optional frequency penalty (subtracts `count * freq`).
    pub frequency_penalty: Option<f32>,
    /// Optional presence penalty (subtracts `presence` for any token in history).
    pub presence_penalty: Option<f32>,
    /// PRNG seed (retained for external key initialisation in 3e.2 Scheduler).
    pub seed: u64,
    /// Whether the request named its seed, so its text must be the same on
    /// every run. One that did not may sample in ways that follow how the
    /// run went, as long as every token is a draw from the same distribution.
    pub seed_given: bool,
    /// Sampling state contract. Stateful exact sampling is the stable default;
    /// position-keyed sampling is an explicit opt-in for serial/drafted byte
    /// identity at the same absolute token position.
    pub strategy: SamplingStrategy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingStrategy {
    StatefulExact,
    PositionKeyedV1,
}

#[derive(Debug, Clone)]
struct SamplingDistribution {
    #[cfg(feature = "test-support")]
    vocab: usize,
    support: Vec<(u32, f32)>,
}

impl SamplingDistribution {
    #[cfg(feature = "test-support")]
    pub(crate) fn new(probs: Vec<f32>) -> Result<Self> {
        let vocab = probs.len();
        let support = probs
            .into_iter()
            .enumerate()
            .filter_map(|(token, prob)| (prob > 0.0).then_some((token as u32, prob)))
            .collect();
        Self::from_unnormalized_support(vocab, support)
    }

    fn from_unnormalized_support(vocab: usize, mut support: Vec<(u32, f32)>) -> Result<Self> {
        support
            .retain(|(token, prob)| (*token as usize) < vocab && prob.is_finite() && *prob > 0.0);
        support.sort_unstable_by_key(|&(token, _)| token);
        let mut merged = Vec::<(u32, f32)>::with_capacity(support.len());
        for (token, prob) in support {
            if let Some((last_token, last_prob)) = merged.last_mut() {
                if *last_token == token {
                    *last_prob += prob;
                    continue;
                }
            }
            merged.push((token, prob));
        }
        let mut total = 0.0_f64;
        for &(_, prob) in &merged {
            total += f64::from(prob);
        }
        if !total.is_finite() || total <= 0.0 {
            anyhow::bail!("sampling distribution has no finite positive mass");
        }
        let inv_total = (1.0 / total) as f32;
        for (_, prob) in &mut merged {
            *prob *= inv_total;
        }
        Ok(Self {
            #[cfg(feature = "test-support")]
            vocab,
            support: merged,
        })
    }

    pub(crate) fn point_mass(vocab: usize, token: u32) -> Result<Self> {
        if token as usize >= vocab {
            anyhow::bail!("point-mass token {token} is outside sampling vocabulary {vocab}");
        }
        Ok(Self {
            #[cfg(feature = "test-support")]
            vocab,
            support: vec![(token, 1.0)],
        })
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn len(&self) -> usize {
        self.vocab
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn probability(&self, token: u32) -> f32 {
        self.support
            .binary_search_by_key(&token, |&(support_token, _)| support_token)
            .ok()
            .map(|index| self.support[index].1)
            .unwrap_or(0.0)
    }

    pub(crate) fn sample(&self, prng_state_row: &mut Array) -> Result<u32> {
        let uniform = draw_uniform(prng_state_row)?;
        self.sample_with_uniform(uniform)
    }

    pub(crate) fn sample_with_uniform(&self, uniform: f32) -> Result<u32> {
        anyhow::ensure!(
            uniform.is_finite() && (0.0..1.0).contains(&uniform),
            "sampling uniform must be finite and in [0, 1), got {uniform}"
        );
        let mut cumulative = 0.0_f32;
        for &(token, prob) in &self.support {
            cumulative += prob;
            if cumulative > uniform {
                return Ok(token);
            }
        }
        self.support
            .last()
            .map(|&(token, _)| token)
            .ok_or_else(|| anyhow::anyhow!("cannot sample an empty distribution"))
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn probabilities(&self) -> Vec<f32> {
        let mut probs = vec![0.0; self.vocab];
        for &(token, prob) in &self.support {
            probs[token as usize] = prob;
        }
        probs
    }
}

impl Sampler {
    /// Greedy sampler (`temperature = 0`, no penalties / filters).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: 0,
            seed_given: true,
            strategy: SamplingStrategy::StatefulExact,
        }
    }

    /// Set temperature (`<= 0` ⇒ greedy).
    pub fn with_temperature(mut self, t: f32) -> Self {
        self.temperature = t;
        self
    }
    /// Set top-k cutoff. Panics if `k <= 0`.
    pub fn with_top_k(mut self, k: i32) -> Self {
        assert!(k > 0, "top_k must be positive (got {k})");
        self.top_k = Some(k);
        self
    }
    /// Set top-p (nucleus) cumulative probability cap. Panics if `p` is
    /// outside `(0.0, 1.0]`.
    pub fn with_top_p(mut self, p: f32) -> Self {
        assert!(p > 0.0 && p <= 1.0, "top_p must be in (0.0, 1.0] (got {p})");
        self.top_p = Some(p);
        self
    }
    /// Set min-p (relative to top-1 prob). Panics if `p` is outside
    /// `(0.0, 1.0]`.
    pub fn with_min_p(mut self, p: f32) -> Self {
        assert!(p > 0.0 && p <= 1.0, "min_p must be in (0.0, 1.0] (got {p})");
        self.min_p = Some(p);
        self
    }
    /// Set repetition penalty.
    pub fn with_repetition_penalty(mut self, p: f32) -> Self {
        self.repetition_penalty = Some(p);
        self
    }
    /// Set frequency penalty.
    pub fn with_frequency_penalty(mut self, p: f32) -> Self {
        self.frequency_penalty = Some(p);
        self
    }
    /// Set presence penalty.
    pub fn with_presence_penalty(mut self, p: f32) -> Self {
        self.presence_penalty = Some(p);
        self
    }
    /// Set PRNG seed.
    pub fn with_seed(mut self, s: u64) -> Self {
        self.seed = s;
        self.seed_given = true;
        self
    }
    /// The seed of a request that named none.
    pub fn with_fresh_seed(mut self, s: u64) -> Self {
        self.seed = s;
        self.seed_given = false;
        self
    }

    /// Opt into the versioned position-keyed sampling contract. This changes
    /// seeded output and therefore is never enabled implicitly.
    pub fn with_position_keyed_v1(mut self) -> Self {
        self.strategy = SamplingStrategy::PositionKeyedV1;
        self
    }

    pub fn uses_position_keyed_v1(&self) -> bool {
        self.strategy == SamplingStrategy::PositionKeyedV1
    }

    /// Returns `true` iff this sampler has deterministic argmax semantics:
    /// `temperature <= 0` and no repetition / frequency / presence penalty.
    /// `top_k`, `top_p`, and `min_p` are intentionally ignored because
    /// [`Sampler::sample`] returns from its greedy branch before applying
    /// those sampling-only filters. Used by [`sample_batch`] (3e.1a) to pick
    /// the vectorized argmax fast path when every active row is greedy.
    ///
    /// This predicate deliberately matches the eligibility of the greedy
    /// async pipeline so synchronous and batched sampling cannot disagree.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
            && self.repetition_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.presence_penalty.is_none()
    }

    pub fn requires_sampling_history(&self) -> bool {
        self.repetition_penalty
            .is_some_and(|penalty| (penalty - 1.0).abs() > f32::EPSILON)
            || self
                .frequency_penalty
                .is_some_and(|penalty| penalty.abs() > f32::EPSILON)
            || self
                .presence_penalty
                .is_some_and(|penalty| penalty.abs() > f32::EPSILON)
    }

    /// Returns `true` iff this sampler can be driven by the pipelined
    /// (async-eval) decode path. The pipelined path requires:
    /// - greedy short-circuit active (`temperature <= 0.0`)
    /// - no repetition / frequency / presence penalty (those force
    ///   `logits.to_vec()` to host, defeating the pipeline).
    ///
    /// Callers that get `false` must use the synchronous [`Sampler::sample`]
    /// path. There is no silent fallback; this predicate is checked
    /// explicitly at `GenerationStream::new` time.
    pub fn is_pipelinable(&self) -> bool {
        self.temperature <= 0.0
            && self.repetition_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.presence_penalty.is_none()
    }

    /// Greedy-only async sampling. Returns the lazy argmax Array — the caller
    /// is responsible for materialization via `.item()` (or `async_eval` to
    /// pre-dispatch the work for pipelining).
    ///
    /// Returns `Err` if any non-greedy parameter is configured. The caller
    /// must then use [`Sampler::sample`].
    ///
    /// Retained post-3e.2: greedy argmax sampling path needs no PRNG state.
    /// Used by `GenerationStream` for the greedy fast-path in `generate.rs`.
    pub fn sample_async_greedy(&self, logits: &Array) -> Result<Array> {
        if !self.is_pipelinable() {
            return Err(anyhow::anyhow!(
                "sample_async_greedy: only greedy (temperature <= 0, no penalties) is supported"
            ));
        }
        // argmax with keepdims=false matches sample()'s greedy short-circuit.
        Ok(reduction::argmax(logits, All, false)?)
    }

    /// Sample a single token id from `logits` (1-D `[vocab]`).
    ///
    /// `prng_state_row` is a `[2]` u32 Array representing this row's PRNG
    /// state. It is advanced in-place (split → next_key assigned back).
    pub fn sample(
        &self,
        logits: &Array,
        history: &[u32],
        prng_state_row: &mut Array,
    ) -> Result<u32> {
        if self.temperature <= 0.0 {
            let mut logits = logits.clone();
            if let Some(p) = self.repetition_penalty {
                if !history.is_empty() && (p - 1.0).abs() > f32::EPSILON {
                    logits = apply_repetition_penalty(&logits, history, p)?;
                }
            }
            if self.frequency_penalty.unwrap_or(0.0).abs() > f32::EPSILON
                || self.presence_penalty.unwrap_or(0.0).abs() > f32::EPSILON
            {
                let f = self.frequency_penalty.unwrap_or(0.0);
                let pp = self.presence_penalty.unwrap_or(0.0);
                logits = apply_freq_presence_penalty(&logits, history, f, pp)?;
            }
            let idx = reduction::argmax(&logits, All, false)?;
            return Ok(idx.item::<u32>()?);
        }
        if let [vocab] = logits.shape().as_slice() {
            let batched = logits.reshape(&[1_i32, *vocab][..])?;
            if let Some((tokens, mut keys)) = sample_rows_on_device(
                &[self],
                &batched,
                &[history],
                |_| Ok(prng_state_row.clone()),
            )? {
                *prng_state_row = keys.remove(0);
                return Ok(tokens[0]);
            }
        }
        let mut next_key = prng_state_row.clone();
        let uniform = prepare_uniform(&mut next_key)?;
        mlx::transforms::async_eval(&[&uniform, &next_key])?;
        let distribution = self.distribution(logits, history)?;
        let token = distribution.sample_with_uniform(uniform.item::<f32>()?)?;
        *prng_state_row = next_key;
        Ok(token)
    }

    fn distribution(&self, logits: &Array, history: &[u32]) -> Result<SamplingDistribution> {
        anyhow::ensure!(
            self.temperature > 0.0,
            "sampling distribution requires temperature > 0"
        );
        let dims = logits.shape();
        anyhow::ensure!(
            dims.as_slice().len() == 1,
            "sampling distribution expects [vocab] logits, got {:?}",
            dims.as_slice()
        );
        let vocab = dims.as_slice()[0];
        let batched = logits.reshape(&[1_i32, vocab][..])?;
        let samplers = [self];
        let histories = [history];
        configured_distributions(&samplers, &batched, &histories)?
            .pop()
            .ok_or_else(|| anyhow::anyhow!("sampling distribution pipeline returned no row"))
    }

    #[cfg(feature = "test-support")]
    fn distributions(
        &self,
        logits: &Array,
        histories: &[&[u32]],
    ) -> Result<Vec<SamplingDistribution>> {
        let dims = logits.shape();
        let dims = dims.as_slice();
        anyhow::ensure!(
            dims.len() == 2 && dims[0] as usize == histories.len(),
            "sampling distributions require [B, vocab] logits and B histories, got {dims:?} and {} histories",
            histories.len()
        );
        let samplers = vec![self; histories.len()];
        configured_distributions(&samplers, logits, histories)
    }
}

/// Device-side position-keyed Gumbel-max sampling.
///
/// Every output token is a pure function of `(seed, absolute_position,
/// token_id, filtered_logits)`. The distribution filters are built with the
/// same MLX pipeline as ordinary sampling, then a Metal kernel applies keyed
/// Gumbel noise to every retained token and returns a lazy `[B]` argmax.
pub fn sample_position_keyed_v1_batch(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    absolute_positions: &[u32],
) -> Result<Array> {
    let shape = logits.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(
        dims.len() == 2,
        "position-keyed sampling requires [B,V] logits, got {dims:?}"
    );
    let rows = dims[0] as usize;
    let vocab = dims[1];
    anyhow::ensure!(
        samplers.len() == rows && histories.len() == rows && absolute_positions.len() == rows,
        "position-keyed sampling row metadata does not match batch {rows}"
    );
    anyhow::ensure!(
        samplers
            .iter()
            .all(|sampler| sampler.temperature > 0.0 && sampler.uses_position_keyed_v1()),
        "position-keyed sampling requires positive temperature and PositionKeyedV1 on every row"
    );
    let configs = collect_per_row_configs(samplers, vocab)?;
    let history_count = if configs.need_history {
        Some(build_history_count(histories, vocab as usize)?)
    } else {
        None
    };
    let filtered = apply_penalties(logits, history_count.as_ref(), &configs)?;
    let filtered = apply_temperature(&filtered, &configs.temp)?;
    let filtered = apply_top_k_batched(&filtered, &configs.top_k)?;
    let probabilities = apply_softmax(&filtered)?;
    let probabilities = apply_top_p_batched(&probabilities, &configs.top_p)?;
    let probabilities = apply_min_p_batched(&probabilities, &configs.min_p)?;
    let probabilities = renormalize(&probabilities)?;

    let mut seed_words = Vec::with_capacity(rows * 2);
    for sampler in samplers {
        seed_words.push(sampler.seed as u32);
        seed_words.push((sampler.seed >> 32) as u32);
    }
    let seeds: Array = (&seed_words[..], &[dims[0], 2_i32][..]).try_into()?;
    let positions: Array = (absolute_positions, &[dims[0]][..]).try_into()?;
    let kernel = position_keyed_gumbel_kernel()?;
    let mut outputs = kernel
        .dispatch_builder()
        .inputs(&[&probabilities, &seeds, &positions])
        .output_shapes(&[Shape::from((dims[0], vocab))])
        .output_dtypes(&[Dtype::Float32])
        .grid(dims[0] * vocab, 1, 1)
        .threadgroup(256.min(dims[0] * vocab), 1, 1)
        .template_int("VOCAB", vocab)
        .dispatch()?;
    let scores = outputs.take_at(0)?;
    reduction::argmax(&scores, -1_i32, false).map_err(Into::into)
}

fn position_keyed_gumbel_kernel() -> Result<&'static MetalKernel> {
    static CELL: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(kernel) = CELL.get() {
        return Ok(kernel);
    }
    let source = r#"
        uint elem = thread_position_in_grid.x;
        uint total = uint(probs_shape[0]) * uint(VOCAB);
        if (elem >= total) return;
        uint row = elem / uint(VOCAB);
        uint token = elem - row * uint(VOCAB);
        float p = float(probs[elem]);
        if (!(p > 0.0f)) {
            scores[elem] = -INFINITY;
            return;
        }
        ulong seed = ulong(seeds[row * 2]) | (ulong(seeds[row * 2 + 1]) << 32);
        ulong x = seed + 0x9e3779b97f4a7c15ul;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ul;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebul;
        x ^= x >> 31;
        x ^= ulong(positions[row]) * 0xd1b54a32d192ed03ul;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ul;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebul;
        x ^= x >> 31;
        x ^= ulong(token);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ul;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebul;
        x ^= x >> 31;
        float u = (float((x >> 40) & 0xfffffful) + 0.5f) * (1.0f / 16777216.0f);
        scores[elem] = log(p) - log(-log(u));
    "#;
    let kernel = MetalKernel::builder("ironmlx_position_keyed_gumbel_v1")
        .inputs(&["probs", "seeds", "positions"])
        .outputs(&["scores"])
        .source(source)
        .ensure_row_contiguous(true)
        .atomic_outputs(false)
        .build()?;
    Ok(CELL.get_or_init(|| kernel))
}

pub fn sample_target_tokens_with_uniforms_batch(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    uniforms: &[f32],
) -> Result<Vec<u32>> {
    if let Some(tokens) = sample_compact_top_k_rows(samplers, logits, histories, uniforms)? {
        return Ok(tokens);
    }
    prepare_target_tokens_with_uniforms_batch(samplers, logits, histories)?.sample(uniforms)
}

/// One token from a draft's candidate scores under `sampler`'s temperature,
/// top-k, top-p and min-p, picked with `uniform` in token order as
/// [`sample_target_tokens_with_uniforms_batch`] picks the target's token.
/// `scores[i]` belongs to token `ids[i]`. `None` when the sampler reads the
/// token history (penalties) or the scores are not finite numbers; the
/// caller then drafts another way.
pub fn sample_candidates_with_uniform(
    sampler: &Sampler,
    scores: &[f32],
    ids: &[u32],
    uniform: f32,
) -> Result<Option<u32>> {
    anyhow::ensure!(
        scores.len() == ids.len() && uniform.is_finite() && (0.0..1.0).contains(&uniform),
        "candidate sampling needs one id per score and a [0, 1) uniform"
    );
    if scores.is_empty() || sampler.temperature <= 0.0 || sampler.requires_sampling_history() {
        return Ok(None);
    }
    if scores.iter().any(|score| score.is_nan()) {
        return Ok(None);
    }
    let k = sampler
        .top_k
        .and_then(|k| usize::try_from(k).ok())
        .filter(|&k| k > 0)
        .unwrap_or(scores.len())
        .min(scores.len());
    let cutoff = if k < scores.len() {
        let mut ranked = scores.to_vec();
        *ranked
            .select_nth_unstable_by(k - 1, |left, right| right.total_cmp(left))
            .1
    } else {
        f32::NEG_INFINITY
    };
    let mut kept: Vec<(u32, f32)> = scores
        .iter()
        .zip(ids)
        .filter(|(&score, _)| score >= cutoff)
        .map(|(&score, &id)| (id, score))
        .collect();
    let top = kept
        .iter()
        .map(|&(_, score)| score)
        .fold(f32::NEG_INFINITY, f32::max);
    if !top.is_finite() {
        return Ok(None);
    }
    kept.sort_unstable_by_key(|&(id, _)| id);
    let weights: Vec<f64> = kept
        .iter()
        .map(|&(_, score)| f64::from((score - top) / sampler.temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let probabilities: Vec<f32> = weights.iter().map(|w| (w / total) as f32).collect();
    let mut support = filter_sampling_support(
        &probabilities,
        sampler.top_p.unwrap_or(1.0),
        sampler.min_p.unwrap_or(0.0),
    );
    for (token, _) in &mut support {
        *token = kept[*token as usize].0;
    }
    if support.is_empty() {
        return Ok(None);
    }
    Ok(Some(sample_unnormalized_support(&support, uniform)?))
}

/// Most rows [`CompactTopKRows`] settles in one transfer.
const COMPACT_TOP_K_ROWS: usize = 8;

/// The candidates of a few rows that all sample with a small top-k: each
/// row's come from [`compact_top_k_payload`] and all of them reach the host
/// in one transfer, so nothing sorts or scans the vocabulary per row on the
/// host. The payload is lazy, so a caller can evaluate it together with
/// whatever else the same step reads back.
pub struct CompactTopKRows {
    payload: Array,
    /// Each row's top-k, top-p and min-p.
    rows: Vec<(i32, f32, f32)>,
}

impl CompactTopKRows {
    /// `None` when a row does not qualify: more than
    /// [`COMPACT_TOP_K_ROWS`] rows, or a row without a top-k of at most 64
    /// over a vocabulary the tiles cover.
    pub fn prepare(
        samplers: &[&Sampler],
        logits: &Array,
        histories: &[&[u32]],
    ) -> Result<Option<Self>> {
        let &[rows, vocab] = logits.shape().as_slice() else {
            return Ok(None);
        };
        if samplers.is_empty()
            || samplers.len() > COMPACT_TOP_K_ROWS
            || rows as usize != samplers.len()
            || histories.len() != samplers.len()
            || samplers
                .iter()
                .any(|sampler| compact_top_k(sampler, vocab).is_none())
        {
            return Ok(None);
        }
        let configs = collect_per_row_configs(samplers, vocab)?;
        let history_count = if configs.need_history {
            Some(build_history_count(histories, vocab as usize)?)
        } else {
            None
        };
        let tempered = apply_penalties(logits, history_count.as_ref(), &configs)?;
        let tempered = apply_temperature(&tempered, &configs.temp)?;
        let mut payloads = Vec::with_capacity(samplers.len());
        let mut settings = Vec::with_capacity(samplers.len());
        for (row, sampler) in samplers.iter().enumerate() {
            let row = i32::try_from(row)?;
            let one = indexing::slice(&tempered, &[row, 0][..], &[row + 1, vocab][..])?;
            let k = compact_top_k(sampler, vocab).expect("checked above");
            payloads.push(compact_top_k_payload(&one, k)?);
            settings.push((k, sampler.top_p.unwrap_or(1.), sampler.min_p.unwrap_or(0.)));
        }
        let refs: Vec<&Array> = payloads.iter().collect();
        Ok(Some(Self {
            payload: mlx::ops::shape::concatenate(&refs, 0)?,
            rows: settings,
        }))
    }

    /// The lazy array [`Self::sample`] reads.
    pub fn payload(&self) -> &Array {
        &self.payload
    }

    /// One token per row, picked with that row's uniform. `None` when a
    /// row's candidates are not certain to hold its whole top-k (ties, NaN);
    /// the caller then takes the batched pipeline.
    pub fn sample(&self, uniforms: &[f32]) -> Result<Option<Vec<u32>>> {
        anyhow::ensure!(
            uniforms.len() == self.rows.len()
                && uniforms
                    .iter()
                    .all(|uniform| uniform.is_finite() && (0.0..1.0).contains(uniform)),
            "target token sampling requires one finite [0, 1) uniform per row"
        );
        let host = self.payload.to_vec::<f32>()?;
        let mut tokens = Vec::with_capacity(self.rows.len());
        let mut start = 0;
        for (&(k, top_p, min_p), &uniform) in self.rows.iter().zip(uniforms) {
            let len = compact_top_k_payload_len(k);
            let Some(support) = compact_top_k_support(&host[start..start + len], k, top_p, min_p)
            else {
                return Ok(None);
            };
            start += len;
            tokens.push(sample_unnormalized_support(&support, uniform)?);
        }
        Ok(Some(tokens))
    }
}

fn sample_compact_top_k_rows(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    uniforms: &[f32],
) -> Result<Option<Vec<u32>>> {
    if uniforms.len() != samplers.len() {
        return Ok(None);
    }
    match CompactTopKRows::prepare(samplers, logits, histories)? {
        Some(rows) => rows.sample(uniforms),
        None => Ok(None),
    }
}

pub struct PreparedTargetTokenSampling {
    probabilities: Array,
    compact_probabilities: Option<Array>,
    compact_indices: Option<Array>,
    top_p: Vec<f32>,
    min_p: Vec<f32>,
    rows: usize,
    vocab: usize,
}

impl PreparedTargetTokenSampling {
    pub fn probabilities(&self) -> &Array {
        &self.probabilities
    }

    pub fn compact_probabilities(&self) -> Option<&Array> {
        self.compact_probabilities.as_ref()
    }

    pub fn compact_indices(&self) -> Option<&Array> {
        self.compact_indices.as_ref()
    }

    /// The tokens [`Self::sample`] draws, computed on the device when every
    /// row samples its whole distribution (no top-p, min-p or compact
    /// candidates): the first token whose cumulative probability exceeds
    /// `uniform * total`, in token order, as on the host. Only the `[rows]`
    /// token ids then reach the host instead of `rows * vocab` probabilities.
    /// The f32 cumulative sum moves each boundary by about 1e-7 of the mass.
    pub fn sample_on_device(&self, uniforms: &Array) -> Result<Option<Array>> {
        if self.compact_probabilities.is_some()
            || self.top_p.iter().any(|top_p| *top_p < 1.0)
            || self.min_p.iter().any(|min_p| *min_p > 0.0)
        {
            return Ok(None);
        }
        anyhow::ensure!(
            uniforms.size() == self.rows,
            "target token sampling requires one uniform per row"
        );
        let rows = i32::try_from(self.rows)?;
        let vocab = i32::try_from(self.vocab)?;
        let probabilities = self.probabilities.astype(Dtype::Float32)?;
        let cumulative = mlx::ops::cumulative::cumsum(&probabilities, -1, false, true)?;
        let total = indexing::slice(&cumulative, &[0, vocab - 1][..], &[rows, vocab][..])?;
        let threshold = &uniforms.reshape(&[rows, 1][..])? * &total;
        let below = cumulative.less_equal(&threshold)?.astype(Dtype::Uint32)?;
        let index = reduction::sum(&below, &[-1_i32][..], false)?;
        let last: Array = (&[u32::try_from(self.vocab - 1)?][..], ()).try_into()?;
        Ok(Some(index.minimum(&last)?))
    }

    pub fn sample(self, uniforms: &[f32]) -> Result<Vec<u32>> {
        anyhow::ensure!(
            uniforms.len() == self.rows
                && uniforms
                    .iter()
                    .all(|uniform| uniform.is_finite() && (0.0..1.0).contains(uniform)),
            "target token sampling requires one finite [0, 1) uniform per row"
        );
        let mut compact_supports = if let (Some(probabilities), Some(indices)) =
            (self.compact_probabilities, self.compact_indices)
        {
            let candidate_shape = probabilities.shape();
            let candidate_width = candidate_shape.as_slice()[1] as usize;
            let probabilities = probabilities.to_vec::<f32>()?;
            let indices = indices.to_vec::<u32>()?;
            (0..self.rows)
                .map(|row| {
                    let start = row * candidate_width;
                    let end = start + candidate_width;
                    filter_sampling_support_compact(
                        &probabilities[start..end],
                        &indices[start..end],
                        self.top_p[row],
                        self.min_p[row],
                        self.vocab,
                    )
                })
                .collect::<Vec<_>>()
        } else {
            vec![None; self.rows]
        };
        let needs_full_probabilities = compact_supports.iter().any(Option::is_none);
        let probs_flat = needs_full_probabilities
            .then(|| self.probabilities.to_vec::<f32>())
            .transpose()?;
        std::thread::scope(|scope| {
            let handles = (0..self.rows)
                .map(|row| {
                    let compact_support = compact_supports[row].take();
                    let probs = probs_flat
                        .as_ref()
                        .map(|probs| &probs[row * self.vocab..(row + 1) * self.vocab]);
                    let top_p = self.top_p[row];
                    let min_p = self.min_p[row];
                    let uniform = uniforms[row];
                    scope.spawn(move || {
                        let support = if let Some(support) = compact_support {
                            support
                        } else {
                            let probs = probs.ok_or_else(|| {
                                anyhow::anyhow!(
                                    "full probabilities missing for compact sampling fallback"
                                )
                            })?;
                            filter_sampling_support(probs, top_p, min_p)
                        };
                        sample_unnormalized_support(&support, uniform)
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("target token sampling worker panicked"))?
                })
                .collect()
        })
    }
}

pub fn prepare_target_tokens_with_uniforms_batch(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
) -> Result<PreparedTargetTokenSampling> {
    let dims_owned = logits.shape();
    let dims = dims_owned.as_slice();
    anyhow::ensure!(
        dims.len() == 2,
        "target token sampling requires [B, vocab] logits, got {dims:?}"
    );
    let b = dims[0] as usize;
    let vocab_i32 = dims[1];
    let vocab = vocab_i32 as usize;
    anyhow::ensure!(
        samplers.len() == b && histories.len() == b,
        "target token sampling rows do not match batch {b}: {} samplers, {} histories",
        samplers.len(),
        histories.len()
    );
    anyhow::ensure!(
        samplers.iter().all(|sampler| sampler.temperature > 0.0),
        "target token sampling requires temperature > 0"
    );
    let configs = collect_per_row_configs(samplers, vocab_i32)?;
    let history_count = if configs.need_history {
        Some(build_history_count(histories, vocab)?)
    } else {
        None
    };
    let logits = apply_penalties(logits, history_count.as_ref(), &configs)?;
    let logits = apply_temperature(&logits, &configs.temp)?;
    let logits = apply_top_k_batched(&logits, &configs.top_k)?;
    let probabilities = apply_softmax(&logits)?;
    let (compact_probabilities, compact_indices) = prepare_compact_sampling_candidates(
        &probabilities,
        samplers
            .iter()
            .all(|sampler| sampler.top_p.is_some_and(|top_p| top_p < 1.0)),
    )?;
    Ok(PreparedTargetTokenSampling {
        probabilities,
        compact_probabilities,
        compact_indices,
        top_p: samplers
            .iter()
            .map(|sampler| sampler.top_p.unwrap_or(1.0))
            .collect(),
        min_p: samplers
            .iter()
            .map(|sampler| sampler.min_p.unwrap_or(0.0))
            .collect(),
        rows: b,
        vocab,
    })
}

const COMPACT_SAMPLING_CANDIDATES: usize = 512;

fn prepare_compact_sampling_candidates(
    probabilities: &Array,
    all_rows_use_top_p: bool,
) -> Result<(Option<Array>, Option<Array>)> {
    if !all_rows_use_top_p {
        return Ok((None, None));
    }
    let shape = probabilities.shape();
    let dims = shape.as_slice();
    let rows = dims[0];
    let vocab = dims[1] as usize;
    let width = COMPACT_SAMPLING_CANDIDATES + 1;
    if vocab <= width {
        return Ok((None, None));
    }
    let indices = mlx::ops::sort::argpartition(probabilities, -(width as i32), -1)?;
    let indices = indexing::slice_strided(
        &indices,
        &[0_i32, i32::try_from(vocab - width)?][..],
        &[rows, i32::try_from(vocab)?][..],
        &[1_i32, 1][..],
    )?;
    let candidate_probabilities = indexing::take_along_axis(probabilities, &indices, -1)?;
    Ok((Some(candidate_probabilities), Some(indices)))
}

/// Batched per-row sampling for `Scheduler::step` and
/// `Scheduler::prefill_admitted_inner` (B1-p2.3e.1a).
///
/// `logits` shape: `[B, vocab]` (caller already collapsed the
/// `[B, 1, vocab]` step output to drop the seq=1 dim).
/// `samplers` and `histories` must be length `B`, indexed in row
/// order. Each row's sampler is cloned per-request at admit time
/// (`RequestState::sampler`) so this borrow does not contend with
/// concurrent admits.
///
/// Returns `[B]` `Vec<u32>` of sampled token ids, one per row.
///
/// # Routing (spec §4.1 + 3e.1b §4.1)
/// - **All-greedy fast path** (every `samplers[b].is_greedy()`):
///   single `argmax(logits, axis=-1)` GPU dispatch → one
///   `.to_vec::<u32>()` host transfer for the whole batch.
/// - **Mixed / configured pipeline** (3e.1b): batched per-row
///   penalty/temp/top-k/softmax/top-p/min-p/renorm + batched
///   categorical sample. See `configured_pipeline` for details.
///
/// # Errors
/// - `samplers.len() != B` or `histories.len() != B` (`B` is
///   `logits.shape()[0]`).
/// - `logits` is not 2-D `[B, vocab]`.
/// - Underlying MLX argmax / `.to_vec` failures bubble up.
pub fn sample_batch(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    prng_state: &mut Array,
) -> Result<Vec<u32>> {
    let shape = logits.shape();
    let dims = shape.as_slice();
    if dims.len() != 2 {
        anyhow::bail!(
            "sample_batch: logits must be 2-D [B, vocab]; got shape {:?}",
            dims
        );
    }
    let b = dims[0] as usize;
    if samplers.len() != b {
        anyhow::bail!("sample_batch: samplers.len()={} != B={}", samplers.len(), b);
    }
    if histories.len() != b {
        anyhow::bail!(
            "sample_batch: histories.len()={} != B={}",
            histories.len(),
            b
        );
    }

    // All-greedy fast path (no PRNG needed).
    if samplers.iter().all(|s| s.is_greedy()) {
        // `argmax(logits, axis=-1, keepdims=false)` over [B, vocab]
        // returns [B] u32 indices. One GPU dispatch, one host sync.
        let ids = reduction::argmax(logits, -1, false)?;
        let tokens: Vec<u32> = ids.to_vec()?;
        if tokens.len() != b {
            anyhow::bail!(
                "sample_batch: argmax returned {} tokens, expected B={}",
                tokens.len(),
                b
            );
        }
        return Ok(tokens);
    }

    // Mixed / configured pipeline (3e.1b).
    configured_pipeline(samplers, logits, histories, prng_state)
}

/// Per-row config tensors used by [`configured_pipeline`]. Each
/// field is shape `[B]`; no-op defaults make the corresponding op
/// behave as identity for rows that don't need it.
struct PerRowConfigs {
    /// `[B] f32`. None → 1.0 (identity divisor).
    temp: Array,
    /// `[B] i32`. None → `vocab_size` (no clip).
    top_k: Array,
    /// `[B] f32`. None → 1.0 (no nucleus truncation).
    top_p: Array,
    /// `[B] f32`. None → 0.0 (no relative floor).
    min_p: Array,
    /// `[B] f32`. None → 1.0 (no repetition penalty).
    rep_pen: Array,
    /// `[B] f32`. None → 0.0 (no frequency penalty).
    freq_pen: Array,
    /// `[B] f32`. None → 0.0 (no presence penalty).
    pres_pen: Array,
    /// True if any row has rep_pen / freq_pen / pres_pen set —
    /// drives the history-bincount short-circuit.
    need_history: bool,
}

fn collect_per_row_configs(samplers: &[&Sampler], vocab: i32) -> Result<PerRowConfigs> {
    let b = samplers.len();
    let mut temp = Vec::with_capacity(b);
    let mut top_k = Vec::with_capacity(b);
    let mut top_p = Vec::with_capacity(b);
    let mut min_p = Vec::with_capacity(b);
    let mut rep_pen = Vec::with_capacity(b);
    let mut freq_pen = Vec::with_capacity(b);
    let mut pres_pen = Vec::with_capacity(b);
    let mut need_history = false;
    for s in samplers {
        // temperature: <=0 means greedy in per-row Sampler::sample, but
        // configured_pipeline is only entered when batch is mixed.
        // Greedy rows in a mixed batch use temp=1.0 (no-op).
        temp.push(if s.temperature > 0.0 {
            s.temperature
        } else {
            1.0
        });
        top_k.push(s.top_k.unwrap_or(vocab));
        top_p.push(s.top_p.unwrap_or(1.0));
        min_p.push(s.min_p.unwrap_or(0.0));
        rep_pen.push(s.repetition_penalty.unwrap_or(1.0));
        freq_pen.push(s.frequency_penalty.unwrap_or(0.0));
        pres_pen.push(s.presence_penalty.unwrap_or(0.0));
        if s.repetition_penalty.is_some()
            || s.frequency_penalty.is_some()
            || s.presence_penalty.is_some()
        {
            need_history = true;
        }
    }
    let dim = &[b as i32][..];
    Ok(PerRowConfigs {
        temp: (&temp[..], dim).try_into()?,
        top_k: (&top_k[..], dim).try_into()?,
        top_p: (&top_p[..], dim).try_into()?,
        min_p: (&min_p[..], dim).try_into()?,
        rep_pen: (&rep_pen[..], dim).try_into()?,
        freq_pen: (&freq_pen[..], dim).try_into()?,
        pres_pen: (&pres_pen[..], dim).try_into()?,
        need_history,
    })
}

/// Build `[B, vocab] u32` count tensor from per-row histories. CPU
/// bincount → device upload.
fn build_history_count(histories: &[&[u32]], vocab: usize) -> Result<Array> {
    let b = histories.len();
    let mut flat = vec![0_u32; b * vocab];
    for (row, hist) in histories.iter().enumerate() {
        let offset = row * vocab;
        for &tok in *hist {
            let idx = tok as usize;
            if idx < vocab {
                flat[offset + idx] = flat[offset + idx].saturating_add(1);
            }
        }
    }
    let arr: Array = (&flat[..], &[b as i32, vocab as i32][..]).try_into()?;
    Ok(arr)
}

/// Apply repetition + frequency + presence penalties as a single
/// fused op over `[B, vocab]` logits. Returns updated logits (or
/// `logits.clone()` if `history_count.is_none()`).
fn apply_penalties(
    logits: &Array,
    history_count: Option<&Array>,
    configs: &PerRowConfigs,
) -> Result<Array> {
    let Some(history_count) = history_count else {
        return Ok(logits.clone());
    };
    let history_count_f32 = history_count.astype(mlx::Dtype::Float32)?;
    let zero_u32: Array = (&[0_u32][..], ()).try_into()?;
    let history_mask_bool = mlx::ops::binary::greater(history_count, &zero_u32)?;
    let history_mask_f32 = history_mask_bool.astype(mlx::Dtype::Float32)?;

    let b = logits.shape().as_slice()[0];
    let rep_pen_bv = configs.rep_pen.reshape(&[b, 1][..])?;
    let freq_pen_bv = configs.freq_pen.reshape(&[b, 1][..])?;
    let pres_pen_bv = configs.pres_pen.reshape(&[b, 1][..])?;

    // Repetition: where(logit > 0, logit / rep_pen, logit * rep_pen) for seen tokens
    let one_f32: Array = (&[1.0_f32][..], ()).try_into()?;
    let rep_inv_bv = &one_f32 / &rep_pen_bv;
    let zero_f32: Array = (&[0.0_f32][..], ()).try_into()?;
    let positive_logit_mask = mlx::ops::binary::greater(logits, &zero_f32)?;
    let rep_factor = indexing::where_(&positive_logit_mask, &rep_inv_bv, &rep_pen_bv)?;
    let logits_rep_full = logits * &rep_factor;
    let logits_rep = indexing::where_(&history_mask_bool, &logits_rep_full, logits)?;

    // Frequency: logit -= freq_pen * count
    let freq_term = &freq_pen_bv * &history_count_f32;
    let logits_freq = &logits_rep - &freq_term;

    // Presence: logit -= pres_pen * (history_mask as f32)
    let pres_term = &pres_pen_bv * &history_mask_f32;
    let logits_pres = &logits_freq - &pres_term;

    Ok(logits_pres)
}

/// Configured-sampler vectorized pipeline. Called by [`sample_batch`]
/// when not all rows are greedy.
///
/// **Architecture (GPU → CPU handoff):**
///
/// GPU side (lazy, fused into one eval):
///   1. apply_penalties   ([B, vocab] fused rep/freq/pres penalty)
///   2. apply_temperature ([B, vocab] broadcast divide)
///   3. apply_top_k_batched ([B, vocab] partition/sort mask)
///   4. apply_softmax     ([B, vocab] numerically stable softmax)
///   5. (single `to_vec::<f32>()` materialises [B * vocab] f32 on CPU)
///
/// CPU side (per-row, ~O(vocab log vocab)):
///   6. top_p nucleus filter  (sort + cumsum + threshold per row)
///   7. min_p floor           (relative to max_prob per row)
///   8. renormalize           (L1 per row)
///   9. categorical sampling  (CPU random draw from CDF)
///
/// Motivation: GPU argsort([B, vocab]) × 2 + mlx categorical
/// ([B, vocab] Gumbel-max) triggered per-call JIT recompiles and
/// large Metal buffer allocations (measured 0.4–18 s/step at B=4,
/// vocab=151936). CPU-side top_p+categorical is O(vocab) per row
/// (sort: ~3ms/row; CDF sample: µs) — reliably under 20 ms at
/// vocab=151936, within the 250ms budget.
fn configured_pipeline(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    prng_state: &mut Array,
) -> Result<Vec<u32>> {
    let b = samplers.len();
    if let [sampler] = samplers {
        if sampler.temperature > 0.0 && sampler.top_p.is_some_and(|p| p < 1.0) {
            let token = sampler.sample(&logits.reshape([-1])?, histories[0], prng_state)?;
            return Ok(vec![token]);
        }
    }
    if let Some(tokens) = sample_rows_on_device(samplers, logits, histories, |row| {
        indexing::slice(
            prng_state,
            &[i32::try_from(row)?, 0][..],
            &[i32::try_from(row + 1)?, 2][..],
        )?
        .reshape(&[2_i32][..])
        .map_err(Into::into)
    })?
    .map(|(tokens, keys)| -> Result<Vec<u32>> {
        let refs: Vec<&Array> = keys.iter().collect();
        *prng_state = mlx::ops::shape::stack(&refs, 0)?;
        Ok(tokens)
    })
    .transpose()?
    {
        return Ok(tokens);
    }
    let distributions = configured_distributions(samplers, logits, histories)?;
    // Read all prng_state rows to host ONCE (cheap: B*2 u32 scalars).
    let prng_host: Vec<u32> = prng_state.to_vec()?;

    let mut tokens = Vec::with_capacity(b);
    let mut row_keys_after: Vec<Array> = Vec::with_capacity(b);

    for (row, distribution) in distributions.iter().enumerate() {
        // Build row_key Array from host slice [2] u32.
        let row_key_bytes = &prng_host[row * 2..(row + 1) * 2];
        let mut row_key: Array = (row_key_bytes, &[2_i32][..]).try_into()?;
        let token = distribution.sample(&mut row_key)?;
        row_keys_after.push(row_key);
        tokens.push(token);
    }

    // Batch-end stack: 1 GPU op vs B slice_updates (T0: slice_update is 274 ms/call).
    let refs: Vec<&Array> = row_keys_after.iter().collect();
    *prng_state = mlx::ops::shape::stack(&refs, 0)?;

    Ok(tokens)
}

/// Samples every row on the device when each one draws from its whole
/// tempered distribution (temperature > 0, no top-p or min-p): penalties,
/// temperature, top-k and softmax as in [`configured_distributions`], one
/// uniform per row from that row's key as [`SamplingDistribution::sample`]
/// draws it, and the token picked on the device. Only the `[B]` token ids
/// reach the host instead of `B * vocab` probabilities. Returns the tokens
/// and each row's advanced key, or `None` when a row needs the host path.
fn sample_rows_on_device(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
    key_of: impl Fn(usize) -> Result<Array>,
) -> Result<Option<(Vec<u32>, Vec<Array>)>> {
    if samplers.iter().any(|sampler| {
        sampler.temperature <= 0.0
            || sampler.top_p.is_some_and(|top_p| top_p < 1.0)
            || sampler.min_p.is_some_and(|min_p| min_p > 0.0)
    }) {
        return Ok(None);
    }
    let prepared = prepare_target_tokens_with_uniforms_batch(samplers, logits, histories)?;
    let mut keys = Vec::with_capacity(samplers.len());
    let mut uniforms = Vec::with_capacity(samplers.len());
    for row in 0..samplers.len() {
        let mut key = key_of(row)?;
        uniforms.push(prepare_uniform(&mut key)?);
        keys.push(key);
    }
    let refs: Vec<&Array> = uniforms.iter().collect();
    let uniforms = mlx::ops::shape::concatenate(&refs, 0)?;
    let Some(tokens) = prepared.sample_on_device(&uniforms)? else {
        return Ok(None);
    };
    Ok(Some((tokens.to_vec::<u32>()?, keys)))
}

/// Resolve zero-temperature rows using the same penalty arithmetic and tie
/// breaking as the ordinary scheduler, without advancing a random key.
pub fn greedy_penalized_batch(
    sampler: &Sampler,
    logits: &Array,
    histories: &[&[u32]],
) -> Result<Vec<u32>> {
    anyhow::ensure!(
        sampler.temperature <= 0.0 && !sampler.is_pipelinable(),
        "greedy_penalized_batch requires zero temperature and configured penalties"
    );
    let samplers = vec![sampler; histories.len()];
    configured_distributions(&samplers, logits, histories)?
        .into_iter()
        .map(|row| match row.support.as_slice() {
            [(token, _)] => Ok(*token),
            _ => anyhow::bail!("expected a deterministic target token"),
        })
        .collect()
}

fn configured_distributions(
    samplers: &[&Sampler],
    logits: &Array,
    histories: &[&[u32]],
) -> Result<Vec<SamplingDistribution>> {
    let dims_owned = logits.shape();
    let dims = dims_owned.as_slice();
    anyhow::ensure!(
        dims.len() == 2,
        "configured distributions require [B, vocab] logits, got {dims:?}"
    );
    let vocab_i32 = dims[1];
    let vocab = vocab_i32 as usize;
    let b = dims[0] as usize;
    anyhow::ensure!(
        samplers.len() == b && histories.len() == b,
        "configured distribution rows do not match batch {b}"
    );
    // Plain greedy rows take the token an all-greedy batch gives them: of
    // equal logits the first, whoever shares the batch.
    let greedy = if samplers.iter().any(|sampler| sampler.is_pipelinable()) {
        let ids = reduction::argmax(logits, -1, false)?;
        mlx::transforms::async_eval(&[&ids])?;
        Some(ids)
    } else {
        None
    };
    let configs = collect_per_row_configs(samplers, vocab_i32)?;
    let history_count = if configs.need_history {
        Some(build_history_count(histories, vocab)?)
    } else {
        None
    };
    let logits = apply_penalties(logits, history_count.as_ref(), &configs)?;
    let logits = apply_temperature(&logits, &configs.temp)?;
    if let [sampler] = samplers {
        if let Some(distribution) = compact_topk_distribution(&logits, sampler)? {
            return Ok(vec![distribution]);
        }
    }
    let logits = apply_top_k_batched(&logits, &configs.top_k)?;
    let probs_gpu = apply_softmax(&logits)?;
    let top_p_host = samplers
        .iter()
        .map(|sampler| sampler.top_p.unwrap_or(1.0))
        .collect::<Vec<_>>();
    let min_p_host = samplers
        .iter()
        .map(|sampler| sampler.min_p.unwrap_or(0.0))
        .collect::<Vec<_>>();
    let probs_flat: Vec<f32> = probs_gpu.to_vec()?;
    let greedy = greedy.map(|ids| ids.to_vec::<u32>()).transpose()?;

    (0..b)
        .map(|row| {
            if let Some(ids) = greedy.as_ref().filter(|_| samplers[row].is_pipelinable()) {
                return SamplingDistribution::point_mass(vocab, ids[row]);
            }
            let probs = &probs_flat[row * vocab..(row + 1) * vocab];
            if samplers[row].temperature <= 0.0 {
                let token = probs
                    .iter()
                    .enumerate()
                    .max_by(|(_, left), (_, right)| {
                        left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(token, _)| token as u32)
                    .ok_or_else(|| {
                        anyhow::anyhow!("greedy sampling row has an empty vocabulary")
                    })?;
                return SamplingDistribution::point_mass(vocab, token);
            }
            SamplingDistribution::from_unnormalized_support(
                vocab,
                filter_sampling_support(probs, top_p_host[row], min_p_host[row]),
            )
        })
        .collect()
}

const COMPACT_TOP_K_TILE: i32 = 128;

/// The top-k of a sampler whose candidates [`compact_top_k_payload`] can
/// extract from a `vocab`-wide row.
fn compact_top_k(sampler: &Sampler, vocab: i32) -> Option<i32> {
    let k = sampler.top_k.filter(|k| (1..=64).contains(k))?;
    let tiles = vocab / COMPACT_TOP_K_TILE;
    (vocab >= 65536 && vocab % COMPACT_TOP_K_TILE == 0 && tiles > 2 * k && sampler.temperature > 0.)
        .then_some(k)
}

fn compact_top_k_payload_len(k: i32) -> usize {
    let kept = 2 * k;
    (kept * COMPACT_TOP_K_TILE + kept + 1) as usize
}

/// One `[1, vocab]` row of tempered logits as a lazy f32 payload: the
/// probabilities of the `2 * k` tiles with the largest maxima, those tiles'
/// indices, and whether the tiles are certain to hold every logit at or
/// above the k-th largest. `k` such tiles already hold `k` values at least
/// as large as any outside value; the extra tiles cover ties at the cutoff.
/// The softmax keeps the full vocabulary shape and reduction order, so the
/// probabilities are the batched pipeline's bit for bit.
fn compact_top_k_payload(logits: &Array, k: i32) -> Result<Array> {
    const TILE: i32 = COMPACT_TOP_K_TILE;
    let vocab = logits.shape().as_slice()[1];
    let kept = 2 * k;
    let tiles = vocab / TILE;
    let tiled = logits.reshape([tiles, TILE])?;
    let maxima = reduction::max(&tiled, -1, false)?;
    let order = sort::argsort(&maxima, -1)?;
    let chosen = sort::sort(&order.slice([tiles - kept], [tiles])?, -1)?;
    let rows = indexing::take(&tiled, &chosen, 0)?;
    let width = kept * TILE;
    let sorted = sort::partition(&rows.reshape([width])?, width - k, -1)?;
    let cutoff = sorted.slice([width - k], [width - k + 1])?;
    let outside = indexing::take(
        &maxima,
        &order.slice([tiles - kept - 1], [tiles - kept])?,
        0,
    )?;
    let has_nan = reduction::max(&logits.isnan()?.reshape([vocab])?, 0, false)?;
    let safe = mlx::ops::binary::minimum(&outside.less(&cutoff)?, &has_nan.logical_not()?)?;
    let neg = Array::try_from((&[f32::NEG_INFINITY][..], ()))?;
    let masked = indexing::where_(&logits.greater_equal(&cutoff)?, logits, &neg)?;
    let probabilities = apply_softmax(&masked)?;
    let compact =
        indexing::take(&probabilities.reshape([tiles, TILE])?, &chosen, 0)?.reshape([width])?;
    Ok(mlx::ops::shape::concatenate(
        &[
            &compact.astype(Dtype::Float32)?,
            &chosen.astype(Dtype::Float32)?,
            &safe.astype(Dtype::Float32)?,
        ],
        0,
    )?)
}

/// The sampling support a [`compact_top_k_payload`] holds, or `None` when
/// its tiles may miss a candidate.
fn compact_top_k_support(
    payload: &[f32],
    k: i32,
    top_p: f32,
    min_p: f32,
) -> Option<Vec<(u32, f32)>> {
    let tile = COMPACT_TOP_K_TILE as u32;
    let width = (2 * k * COMPACT_TOP_K_TILE) as usize;
    if payload.last() != Some(&1.) || payload[..width].iter().any(|p| !p.is_finite()) {
        return None;
    }
    let (probs, ids) = payload.split_at(width);
    let mut support = filter_sampling_support(probs, top_p, min_p);
    for (token, _) in &mut support {
        *token = ids[(*token / tile) as usize] as u32 * tile + *token % tile;
    }
    Some(support)
}

fn compact_topk_distribution(
    logits: &Array,
    sampler: &Sampler,
) -> Result<Option<SamplingDistribution>> {
    let &[1, vocab] = logits.shape().as_slice() else {
        return Ok(None);
    };
    let Some(k) = compact_top_k(sampler, vocab) else {
        return Ok(None);
    };
    let payload = compact_top_k_payload(logits, k)?.to_vec::<f32>()?;
    let Some(support) = compact_top_k_support(
        &payload,
        k,
        sampler.top_p.unwrap_or(1.),
        sampler.min_p.unwrap_or(0.),
    ) else {
        return Ok(None);
    };
    Ok(Some(SamplingDistribution::from_unnormalized_support(
        vocab as usize,
        support,
    )?))
}

const INITIAL_SAMPLING_CANDIDATES: usize = 32;

/// Total order for nucleus selection: probability descending, then token id
/// ascending. Ties at the top-p boundary are common with BF16 logits; a total
/// order keeps the retained support identical across the full-vocabulary and
/// compact-candidate paths, so speculative and ordinary sampling draw from
/// the same distribution.
fn nucleus_order(left: &(f32, u32), right: &(f32, u32)) -> std::cmp::Ordering {
    right
        .0
        .partial_cmp(&left.0)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(left.1.cmp(&right.1))
}

fn filter_sampling_support_compact(
    probabilities: &[f32],
    indices: &[u32],
    top_p: f32,
    min_p: f32,
    vocab: usize,
) -> Option<Vec<(u32, f32)>> {
    if probabilities.len() != indices.len() || probabilities.len() < 2 {
        return None;
    }
    let mut indexed = probabilities
        .iter()
        .copied()
        .zip(indices.iter().copied())
        .collect::<Vec<_>>();
    if indexed
        .iter()
        .any(|&(probability, token)| !probability.is_finite() || token as usize >= vocab)
    {
        return None;
    }
    indexed.sort_unstable_by(nucleus_order);
    let candidate_limit = indexed.len() - 1;
    let outside_upper_bound = indexed[candidate_limit].0;
    let candidates = &indexed[..candidate_limit];
    let mut cumulative = 0.0_f32;
    let mut keep_count = candidate_limit;
    for (index, &(probability, _)) in candidates.iter().enumerate() {
        if cumulative >= top_p {
            keep_count = index;
            break;
        }
        cumulative += probability;
    }
    if cumulative < top_p || keep_count == 0 || outside_upper_bound >= candidates[keep_count - 1].0
    {
        return None;
    }
    let nucleus = &candidates[..keep_count];
    let min_p_threshold = min_p * nucleus[0].0;
    let mut support = nucleus
        .iter()
        .filter_map(|&(probability, token)| {
            (probability > 0.0 && probability >= min_p_threshold).then_some((token, probability))
        })
        .collect::<Vec<_>>();
    if support.is_empty() {
        support.push((nucleus[0].1, 1.0));
    }
    support.sort_unstable_by_key(|&(token, _)| token);
    Some(support)
}

fn filter_sampling_support(probs: &[f32], top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let vocab = probs.len();
    if top_p >= 1.0 {
        let max_prob = probs.iter().copied().fold(0.0_f32, f32::max);
        let min_p_thresh = min_p * max_prob;
        let mut support = probs
            .iter()
            .enumerate()
            .filter_map(|(token, &prob)| {
                (prob > 0.0 && prob >= min_p_thresh).then_some((token as u32, prob))
            })
            .collect::<Vec<_>>();
        if support.is_empty() {
            let (max_token, max_prob) = probs
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| {
                    left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(token, &prob)| (token, prob))
                .unwrap_or((0, 1.0));
            support.push((max_token as u32, max_prob.max(f32::MIN_POSITIVE)));
        }
        return support;
    }

    let mut indexed: Vec<(f32, u32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (p, i as u32))
        .collect();
    let descending = nucleus_order;
    let mut candidate_limit = INITIAL_SAMPLING_CANDIDATES.min(vocab);
    loop {
        let outside_upper_bound = if candidate_limit < vocab {
            indexed.select_nth_unstable_by(candidate_limit, descending);
            indexed[..=candidate_limit].sort_unstable_by(descending);
            indexed[candidate_limit].0
        } else {
            indexed.sort_unstable_by(descending);
            f32::NEG_INFINITY
        };
        let candidates = &indexed[..candidate_limit];
        let mut cum = 0.0_f32;
        let mut keep_count = candidate_limit;
        for (k, &(p, _)) in candidates.iter().enumerate() {
            if cum >= top_p {
                keep_count = k;
                break;
            }
            cum += p;
        }
        if (cum >= top_p || candidate_limit == vocab)
            && keep_count > 0
            && outside_upper_bound < candidates[keep_count - 1].0
        {
            let nucleus = &candidates[..keep_count];
            let max_prob = nucleus[0].0;
            let min_p_thresh = min_p * max_prob;
            let mut support = nucleus
                .iter()
                .filter_map(|&(prob, token)| {
                    (prob > 0.0 && prob >= min_p_thresh).then_some((token, prob))
                })
                .collect::<Vec<_>>();
            if support.is_empty() {
                support.push((nucleus[0].1, 1.0));
            }
            support.sort_unstable_by_key(|&(token, _)| token);
            return support;
        }
        let next_limit = candidate_limit.saturating_mul(2).min(vocab);
        if next_limit == candidate_limit {
            // Invalid probabilities can make the cutoff unordered even
            // after sorting the full vocabulary. Let the caller report
            // the invalid distribution instead of sorting it again.
            return Vec::new();
        }
        if next_limit == vocab {
            indexed = probs
                .iter()
                .enumerate()
                .map(|(token, &prob)| (prob, token as u32))
                .collect();
        }
        candidate_limit = next_limit;
    }
}

fn sample_unnormalized_support(support: &[(u32, f32)], uniform: f32) -> Result<u32> {
    let total = support
        .iter()
        .map(|&(_, probability)| f64::from(probability))
        .sum::<f64>();
    anyhow::ensure!(
        total.is_finite() && total > 0.0,
        "sampling support has no finite positive mass"
    );
    let threshold = f64::from(uniform) * total;
    let mut cumulative = 0.0_f64;
    for &(token, probability) in support {
        cumulative += f64::from(probability);
        if cumulative > threshold {
            return Ok(token);
        }
    }
    support
        .last()
        .map(|&(token, _)| token)
        .ok_or_else(|| anyhow::anyhow!("cannot sample an empty support"))
}

#[cfg(test)]
fn filter_sampling_probs(probs: &[f32], top_p: f32, min_p: f32) -> Vec<f32> {
    let mut filtered = vec![0.0; probs.len()];
    for (token, prob) in filter_sampling_support(probs, top_p, min_p) {
        filtered[token as usize] = prob;
    }
    filtered
}

pub(crate) fn draw_uniform(prng_state_row: &mut Array) -> Result<f32> {
    draw_uniforms(prng_state_row, 1)?
        .pop()
        .ok_or_else(|| anyhow::anyhow!("uniform draw returned no samples"))
}

/// The uniforms of the next `count` tokens; see [`TokenDraws`].
pub fn draw_uniforms(prng_state_row: &mut Array, count: usize) -> Result<Vec<f32>> {
    let draws = TokenDraws::peek(prng_state_row, count)?;
    draws.commit(prng_state_row, count)?;
    Ok(draws.uniforms)
}

/// What the next tokens of a request draw from its key: one uniform for each
/// output position, and the key each token leaves. Every token takes one split
/// of the key, whether it is decoded alone or in a window, and a window leaves
/// the key after the tokens it commits. The text under a seed therefore does
/// not depend on how the windows fall.
#[derive(Debug, Clone)]
pub struct TokenDraws {
    uniforms: Vec<f32>,
    /// The key after each draw.
    keys: Vec<[u32; 2]>,
}

impl TokenDraws {
    /// The draws of the next `count` tokens from `prng_state_row`, which stays
    /// where it is. They are computed on the host, with the values of
    /// [`prepare_uniform`].
    pub fn peek(prng_state_row: &Array, count: usize) -> Result<Self> {
        let state = prng_state_row.to_vec::<u32>()?;
        let &[first, second] = state.as_slice() else {
            anyhow::bail!(
                "uniform PRNG state must contain one two-word key, got shape {:?}",
                prng_state_row.shape().as_slice()
            );
        };
        let mut key = [first, second];
        let mut draws = Self {
            uniforms: Vec::with_capacity(count),
            keys: Vec::with_capacity(count),
        };
        for _ in 0..count {
            // `random::split`: two hashes, whose first words are the next key
            // and whose second words the key drawn from.
            let ([next_0, draw_0], [next_1, draw_1]) =
                (threefry2x32(key, [0, 2]), threefry2x32(key, [1, 3]));
            key = [next_0, next_1];
            let [bits, _] = threefry2x32([draw_0, draw_1], [0, 0]);
            draws
                .uniforms
                .push((bits as f32 / u32::MAX as f32).min(1.0_f32.next_down()));
            draws.keys.push(key);
        }
        Ok(draws)
    }

    pub fn uniforms(&self) -> &[f32] {
        &self.uniforms
    }

    /// [`Self::uniforms`] as the `[count]` array a device sampler reads.
    pub fn array(&self) -> Result<Array> {
        Ok((
            &self.uniforms[..],
            &[i32::try_from(self.uniforms.len())?][..],
        )
            .try_into()?)
    }

    /// Leaves `prng_state_row` after the first `tokens` draws.
    pub fn commit(&self, prng_state_row: &mut Array, tokens: usize) -> Result<()> {
        let Some(last) = tokens.checked_sub(1) else {
            return Ok(());
        };
        let key = self.keys.get(last).ok_or_else(|| {
            anyhow::anyhow!("{tokens} tokens committed of {} draws", self.keys.len())
        })?;
        *prng_state_row = (&key[..], prng_state_row.shape().as_slice()).try_into()?;
        Ok(())
    }
}

/// The hash behind `mlx::random`.
fn threefry2x32(key: [u32; 2], count: [u32; 2]) -> [u32; 2] {
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA];
    let mut x = count[0].wrapping_add(ks[0]);
    let mut y = count[1].wrapping_add(ks[1]);
    for round in 0..5 {
        for rotation in ROTATIONS[round % 2] {
            x = x.wrapping_add(y);
            y = y.rotate_left(rotation) ^ x;
        }
        x = x.wrapping_add(ks[(round + 1) % 3]);
        y = y
            .wrapping_add(ks[(round + 2) % 3])
            .wrapping_add(round as u32 + 1);
    }
    [x, y]
}

/// The uniform of the next token, `[1]`, left on the device.
fn prepare_uniform(prng_state_row: &mut Array) -> Result<Array> {
    anyhow::ensure!(
        prng_state_row.size() == 2,
        "uniform PRNG state must contain one two-word key, got shape {:?}",
        prng_state_row.shape().as_slice()
    );
    let original_shape = prng_state_row.shape().as_slice().to_vec();
    let flat_key = prng_state_row.reshape(&[2_i32][..])?;
    let (next_key, sample_key) = random::split(&flat_key)?;
    let u_arr = random::uniform()
        .shape(1)
        .dtype(mlx::Dtype::Float32)
        .key(&sample_key)
        .sample()?;
    *prng_state_row = next_key.reshape(original_shape.as_slice())?;
    Ok(u_arr)
}

// ── T2: batched ops over [B, vocab] ─────────────────────────────────────────

/// Scale logits by per-row temperature: `logits / temp[:, None]`.
/// No-op when `temp == 1.0`.
fn apply_temperature(logits: &Array, temp_per_row: &Array) -> Result<Array> {
    let b = logits.shape().as_slice()[0];
    let temp_bv = temp_per_row.reshape(&[b, 1][..])?;
    Ok(logits / &temp_bv)
}

/// Mask logits below per-row top-k threshold with NEG_INFINITY.
///
/// Hybrid path:
/// - **Uniform top_k** (all rows same value): single `partition(kth=vocab-top_k)`
///   places the threshold at index `vocab-top_k` in sorted position.
///   T0 §0.1 bench: 1.15ms at vocab=151k.
/// - **Mixed top_k** (rare): fallback to `sort(logits)` for correct per-row
///   threshold extraction. T0 §0.1 bench: 11.84ms at vocab=151k.
///
/// Reason for hybrid: `partition` leaves elements at indices > kth in
/// *unsorted* order (only guaranteeing they're >= arr[kth]). For mixed
/// top_k, per-row threshold at index `vocab - top_k[i] > kth` would
/// land in the unsorted region — wrong value.
///
/// Per-row `top_k_per_row[i]` = `vocab_size` → no-op (mask passes
/// everything).
fn apply_top_k_batched(logits: &Array, top_k_per_row: &Array) -> Result<Array> {
    use mlx::ops::{
        binary,
        indexing::{take_along_axis, where_},
        sort,
    };
    let dims_owned = logits.shape();
    let dims = dims_owned.as_slice();
    let b = dims[0];
    let vocab = dims[1];

    let top_k_host: Vec<i32> = top_k_per_row.to_vec()?;
    let max_top_k = top_k_host.iter().copied().max().unwrap_or(vocab).min(vocab);
    let min_top_k = top_k_host.iter().copied().min().unwrap_or(vocab).min(vocab);
    if min_top_k == vocab {
        return Ok(logits.clone());
    }

    // Pre-compute per-row threshold index: vocab - top_k[i].
    let vocab_arr: Array = (&[vocab][..], ()).try_into()?;
    let thresh_idx = &vocab_arr - top_k_per_row; // [B] i32
    let thresh_idx_bv = thresh_idx.reshape(&[b, 1][..])?;

    let sorted_or_parted = if max_top_k == min_top_k {
        // Uniform top_k: partition with kth = vocab - max_top_k (fast).
        let kth = (vocab - max_top_k).max(0);
        sort::partition(logits, kth, -1)?
    } else {
        // Mixed top_k: full sort for correct per-row threshold (slower
        // but correct; rare production case).
        sort::sort(logits, -1)?
    };

    // Per-row threshold value at vocab - top_k[i] in (partially) sorted order.
    let threshold = take_along_axis(&sorted_or_parted, &thresh_idx_bv, -1)?; // [B, 1]
    let mask = binary::greater_equal(logits, &threshold)?;
    let neg_inf: Array = (&[f32::NEG_INFINITY][..], ()).try_into()?;
    Ok(where_(&mask, logits, &neg_inf)?)
}

/// Numerically stable softmax over axis=-1.
fn apply_softmax(logits: &Array) -> Result<Array> {
    Ok(unary::softmax(logits, &[-1_i32][..], false)?)
}

/// Nucleus filter: zero out probs that fall outside the smallest
/// set summing to `top_p[i]`. The first token whose inclusion crosses
/// `top_p` is RETAINED (matches HF semantics).
///
/// GPU-only version retained for unit-test verification. Production path
/// uses `sample_row_cpu` which avoids the double `argsort` overhead on
/// large vocab (measured 0.4–18 s/step at vocab=151936).
fn apply_top_p_batched(probs: &Array, top_p_per_row: &Array) -> Result<Array> {
    use mlx::ops::cumulative::cumsum;
    let b = probs.shape().as_slice()[0];

    // Negate to make argsort give descending order indices.
    let neg_one: Array = (&[-1.0_f32][..], ()).try_into()?;
    let neg_probs = probs * &neg_one;
    let sort_idx_desc = sort::argsort(&neg_probs, -1)?; // [B, vocab] u32

    // Gather probs in descending order.
    let sorted_probs = indexing::take_along_axis(probs, &sort_idx_desc, -1)?;
    // cumsum(axis=-1, reverse=false, inclusive=true) then subtract self → exclusive cumsum
    let csum = cumsum(&sorted_probs, -1, false, true)?;
    // mask_sorted[i, j] = (csum[i, j] - sorted[i, j]) < top_p[i]
    //   (keep first token whose inclusion crosses threshold)
    let csum_excl = &csum - &sorted_probs;
    let top_p_bv = top_p_per_row.reshape(&[b, 1][..])?;
    let mask_sorted = mlx::ops::binary::less(&csum_excl, &top_p_bv)?;
    let zero_f32: Array = (&[0.0_f32][..], ()).try_into()?;
    let sorted_masked = indexing::where_(&mask_sorted, &sorted_probs, &zero_f32)?;

    // Scatter sorted_masked back to vocab order via put_along_axis.
    // out[sort_idx_desc[i, j]] = sorted_masked[i, j]
    // Replaces the double-argsort inverse-permutation workaround from 3e.1b T4.
    let zeros: Array = (&vec![0_f32; probs.size()][..], probs.shape().as_slice()).try_into()?;
    Ok(mlx::ops::indexing::put_along_axis(
        &zeros,
        &sort_idx_desc,
        &sorted_masked,
        -1,
    )?)
}

/// min_p floor: keep probs >= min_p[i] * max_prob[i]. Sets others to 0.
///
/// GPU-only version retained for unit-test verification. Production path
/// uses `sample_row_cpu` which applies min_p on CPU.
fn apply_min_p_batched(probs: &Array, min_p_per_row: &Array) -> Result<Array> {
    let b = probs.shape().as_slice()[0];
    let max_per_row = reduction::max(probs, &[-1_i32][..], true)?; // [B, 1] keepdims
    let min_p_bv = min_p_per_row.reshape(&[b, 1][..])?;
    let threshold = &min_p_bv * &max_per_row;
    let mask = mlx::ops::binary::greater_equal(probs, &threshold)?;
    let zero_f32: Array = (&[0.0_f32][..], ()).try_into()?;
    Ok(indexing::where_(&mask, probs, &zero_f32)?)
}

/// Renormalize per-row probs so each row sums to 1.0. Used after
/// top_p / min_p possibly zero out tokens.
///
/// GPU-only version retained for unit-test verification. Production host
/// configured sampling normalizes sparse support directly.
fn renormalize(probs: &Array) -> Result<Array> {
    let row_sum = reduction::sum(probs, &[-1_i32][..], true)?; // [B, 1] keepdims
    Ok(probs / &row_sum)
}

fn apply_repetition_penalty(logits: &Array, history: &[u32], p: f32) -> Result<Array> {
    // For each token id in history, scale `logits[id]` by `1/p` if the
    // logit is positive, by `p` if negative — this matches the HF
    // canonical implementation. We materialise a multiplier vector on
    // the host because MLX's scatter coverage is not yet strong
    // enough to do this fully on-device. Acceptable for P1 (vocab is
    // O(150k); cost ≪ a forward pass).
    let v: Vec<f32> = logits.astype(Dtype::Float32)?.to_vec()?;
    let mut mul = vec![1.0_f32; v.len()];
    for &t in history {
        let i = t as usize;
        if i >= v.len() {
            continue;
        }
        mul[i] = if v[i] > 0.0 { 1.0 / p } else { p };
    }
    let mul_arr: Array = (&mul[..], (mul.len() as i32,)).try_into()?;
    Ok(logits * &mul_arr)
}

fn apply_freq_presence_penalty(
    logits: &Array,
    history: &[u32],
    freq: f32,
    presence: f32,
) -> Result<Array> {
    // Only token counts are needed on the host. In particular, do not read
    // BF16/F16 model logits as F32 when a greedy request enables penalties.
    let mut counts = vec![0_u32; logits.size()];
    for &t in history {
        if (t as usize) < counts.len() {
            counts[t as usize] += 1;
        }
    }
    let mut sub = vec![0.0_f32; counts.len()];
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            sub[i] = c as f32 * freq + presence;
        }
    }
    let sub_arr: Array = (&sub[..], (sub.len() as i32,)).try_into()?;
    Ok(logits - &sub_arr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::Dtype;
    use serial_test::serial;

    #[test]
    fn position_keyed_sampling_is_explicit_and_versioned() {
        let stable = Sampler::greedy().with_temperature(0.8).with_seed(42);
        assert!(!stable.uses_position_keyed_v1());
        assert!(stable.with_position_keyed_v1().uses_position_keyed_v1());
    }

    #[test]
    #[serial(mlx_metal)]
    fn position_keyed_sampling_is_batch_shape_independent() {
        let sampler = Sampler::greedy()
            .with_temperature(0.8)
            .with_top_p(0.9)
            .with_min_p(0.01)
            .with_seed(0x1234_5678_9abc_def0)
            .with_position_keyed_v1();
        let row = [0.1_f32, 0.3, 1.2, -0.4, 0.8, 0.0];
        let one: Array = (&row[..], &[1_i32, 6][..]).try_into().expect("B1 logits");
        let two_values = row.into_iter().chain(row).collect::<Vec<_>>();
        let two: Array = (&two_values[..], &[2_i32, 6][..])
            .try_into()
            .expect("B2 logits");
        let b1 = sample_position_keyed_v1_batch(&[&sampler], &one, &[&[]], &[37])
            .expect("B1 sample")
            .to_vec::<u32>()
            .expect("B1 token");
        let b2 =
            sample_position_keyed_v1_batch(&[&sampler, &sampler], &two, &[&[], &[]], &[37, 37])
                .expect("B2 sample")
                .to_vec::<u32>()
                .expect("B2 tokens");
        assert_eq!(b2, vec![b1[0], b1[0]]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn position_keyed_sampling_honors_filters_and_position_key() {
        let forced = Sampler::greedy()
            .with_temperature(1.0)
            .with_top_k(1)
            .with_top_p(0.5)
            .with_min_p(0.5)
            .with_seed(7)
            .with_position_keyed_v1();
        let logits: Array = (&[0.0_f32, 4.0, 1.0, -2.0][..], &[1_i32, 4][..])
            .try_into()
            .expect("logits");
        let token = sample_position_keyed_v1_batch(&[&forced], &logits, &[&[]], &[9])
            .expect("filtered sample")
            .to_vec::<u32>()
            .expect("token");
        assert_eq!(token, vec![1]);

        let varied = Sampler::greedy()
            .with_temperature(1.0)
            .with_seed(99)
            .with_position_keyed_v1();
        let flat: Array = (&[0.0_f32; 8][..], &[1_i32, 8][..])
            .try_into()
            .expect("flat logits");
        let mut observed = std::collections::BTreeSet::new();
        for position in 0..16 {
            let token = sample_position_keyed_v1_batch(&[&varied], &flat, &[&[]], &[position])
                .expect("position sample")
                .item::<u32>()
                .expect("position token");
            observed.insert(token);
        }
        assert!(
            observed.len() > 1,
            "absolute position must affect the keyed draw"
        );
    }

    #[test]
    fn greedy_picks_argmax() {
        let logits: Array = (&[0.1_f32, 5.0, 2.0, -1.0][..], (4,)).try_into().unwrap();
        let s = Sampler::greedy();
        // Greedy: PRNG unused, but API requires &mut Array.
        let mut prng = mlx::random::key(0).unwrap();
        let id = s.sample(&logits, &[], &mut prng).unwrap();
        assert_eq!(id, 1);
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let logits: Array = (&[0.1_f32, 5.0, 2.0][..], (3,)).try_into().unwrap();
        let s = Sampler::greedy().with_temperature(0.0);
        let mut prng = mlx::random::key(0).unwrap();
        assert_eq!(s.sample(&logits, &[], &mut prng).unwrap(), 1);
    }

    #[test]
    fn repetition_penalty_demotes_history_tokens() {
        // Token 0 has the highest logit; with high repetition penalty,
        // picking 0 again should be suppressed in favour of token 1.
        let logits: Array = (&[5.0_f32, 4.0, 3.0][..], (3,)).try_into().unwrap();
        let s = Sampler::greedy().with_repetition_penalty(10.0);
        let mut prng = mlx::random::key(0).unwrap();
        let id = s.sample(&logits, &[0], &mut prng).unwrap();
        assert_eq!(id, 1);
    }

    #[test]
    fn temperature_sample_runs() {
        let logits = Array::zeros((10,), Dtype::Float32).unwrap();
        let s = Sampler::greedy()
            .with_temperature(1.0)
            .with_top_p(0.9)
            .with_seed(42);
        let mut prng = mlx::random::key(42).unwrap();
        let id = s.sample(&logits, &[], &mut prng).unwrap();
        assert!((id as i32) < 10);
    }

    /// `[rows, vocab]` logits with a few clear leaders per row.
    fn peaked_logits(rows: usize, vocab: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut values: Vec<f32> = (0..rows * vocab).map(|_| next() * 4.0 - 8.0).collect();
        for row in 0..rows {
            for leader in 0..40 {
                let token = (next() * vocab as f32) as usize % vocab;
                values[row * vocab + token] = 6.0 - 0.3 * leader as f32 + next();
            }
        }
        values
    }

    #[test]
    #[serial(mlx_metal)]
    fn compact_rows_pick_the_tokens_of_the_batched_pipeline() {
        let (rows, vocab) = (3_usize, 131_072_usize);
        let sampler = Sampler::greedy()
            .with_temperature(0.8)
            .with_top_k(20)
            .with_top_p(0.9);
        let samplers = vec![&sampler; rows];
        let histories: Vec<&[u32]> = vec![&[]; rows];
        for seed in 1..=6_u64 {
            let values = peaked_logits(rows, vocab, seed);
            let logits: Array = (&values[..], &[rows as i32, vocab as i32][..])
                .try_into()
                .expect("logits");
            for step in 0..8 {
                let uniforms: Vec<f32> = (0..rows)
                    .map(|row| ((seed as usize * 7 + step * 3 + row * 5) % 16) as f32 / 16.0 + 0.03)
                    .collect();
                let compact = sample_compact_top_k_rows(&samplers, &logits, &histories, &uniforms)
                    .expect("compact rows")
                    .expect("small top-k qualifies");
                let batched =
                    prepare_target_tokens_with_uniforms_batch(&samplers, &logits, &histories)
                        .expect("batched pipeline")
                        .sample(&uniforms)
                        .expect("batched tokens");
                assert_eq!(compact, batched, "seed {seed} step {step}");
            }
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn compact_rows_keep_cutoff_ties_and_refuse_rows_they_cannot_settle() {
        let (rows, vocab) = (1_usize, 131_072_usize);
        let sampler = Sampler::greedy().with_temperature(1.0).with_top_k(2);
        // Three tokens tie at the cutoff of a top-2 row: all of them stay.
        let mut values = vec![-9.0_f32; vocab];
        for token in [17, 40_000, 99_999] {
            values[token] = 3.0;
        }
        let logits: Array = (&values[..], &[rows as i32, vocab as i32][..])
            .try_into()
            .expect("logits");
        let picked: std::collections::BTreeSet<u32> = (0..12)
            .map(|step| {
                sample_compact_top_k_rows(&[&sampler], &logits, &[&[]], &[step as f32 / 12.0])
                    .expect("compact rows")
                    .expect("ties fit the kept tiles")[0]
            })
            .collect();
        assert_eq!(picked.into_iter().collect::<Vec<_>>(), [17, 40_000, 99_999]);

        // A NaN anywhere sends the row to the batched pipeline.
        values[5] = f32::NAN;
        let logits: Array = (&values[..], &[rows as i32, vocab as i32][..])
            .try_into()
            .expect("logits");
        assert!(
            sample_compact_top_k_rows(&[&sampler], &logits, &[&[]], &[0.5])
                .expect("compact rows")
                .is_none()
        );
        // So does a sampler without a small top-k.
        let nucleus = Sampler::greedy().with_temperature(1.0).with_top_p(0.9);
        assert!(
            sample_compact_top_k_rows(&[&nucleus], &logits, &[&[]], &[0.5])
                .expect("compact rows")
                .is_none()
        );
    }

    #[test]
    #[serial(mlx_metal)]
    fn candidate_sampling_picks_the_target_token_for_the_same_scores() {
        let vocab = 131_072_usize;
        let sampler = Sampler::greedy()
            .with_temperature(0.7)
            .with_top_k(20)
            .with_top_p(0.95);
        let values = peaked_logits(1, vocab, 11);
        let logits: Array = (&values[..], &[1_i32, vocab as i32][..])
            .try_into()
            .expect("logits");
        // The candidates arrive in any order.
        let ids: Vec<u32> = (0..vocab as u32).rev().collect();
        let scores: Vec<f32> = ids.iter().map(|&id| values[id as usize]).collect();
        for step in 0..32 {
            let uniform = step as f32 / 32.0 + 0.01;
            let target =
                sample_target_tokens_with_uniforms_batch(&[&sampler], &logits, &[&[]], &[uniform])
                    .expect("target token")[0];
            let draft = sample_candidates_with_uniform(&sampler, &scores, &ids, uniform)
                .expect("candidate sampling")
                .expect("sampler qualifies");
            assert_eq!(draft, target, "uniform {uniform}");
        }
        let penalized = sampler.with_repetition_penalty(1.2);
        assert!(
            sample_candidates_with_uniform(&penalized, &scores, &ids, 0.5)
                .expect("candidate sampling")
                .is_none()
        );
    }

    #[test]
    fn partial_top_p_filter_matches_full_sort() {
        let vocab = 1024;
        let raw = (0..vocab)
            .map(|token| (-0.04_f32 * token as f32).exp())
            .collect::<Vec<_>>();
        let total = raw.iter().sum::<f32>();
        let probs = raw.iter().map(|prob| prob / total).collect::<Vec<_>>();
        assert_eq!(
            filter_sampling_probs(&probs, 0.9, 0.0),
            full_sort_sampling_probs(&probs, 0.9, 0.0)
        );
    }

    #[test]
    fn partial_top_p_filter_matches_full_sort_on_boundary_tie() {
        let vocab = 512;
        let probs = vec![1.0 / vocab as f32; vocab];
        assert_eq!(
            filter_sampling_probs(&probs, 0.5, 0.0),
            full_sort_sampling_probs(&probs, 0.5, 0.0)
        );
    }

    #[test]
    fn top_p_filter_rejects_a_nonfinite_vocabulary() {
        let probabilities = vec![f32::NAN; INITIAL_SAMPLING_CANDIDATES + 1];
        let support = filter_sampling_support(&probabilities, 0.95, 0.0);
        assert!(sample_unnormalized_support(&support, 0.5).is_err());
    }

    fn full_sort_sampling_probs(probs: &[f32], top_p: f32, min_p: f32) -> Vec<f32> {
        let mut indexed = probs
            .iter()
            .enumerate()
            .map(|(token, &prob)| (prob, token as u32))
            .collect::<Vec<_>>();
        indexed.sort_unstable_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cumulative = 0.0_f32;
        let mut keep_count = probs.len();
        if top_p < 1.0 {
            for (idx, &(prob, _)) in indexed.iter().enumerate() {
                if cumulative >= top_p {
                    keep_count = idx;
                    break;
                }
                cumulative += prob;
            }
        }
        let nucleus = &indexed[..keep_count.max(1)];
        let min_p_threshold = min_p * nucleus[0].0;
        let mut filtered = vec![0.0_f32; probs.len()];
        for &(prob, token) in nucleus {
            if prob >= min_p_threshold {
                filtered[token as usize] = prob;
            }
        }
        filtered
    }

    /// A window's draws are those its tokens take one at a time, and a
    /// window leaves the key where its committed tokens leave it.
    #[test]
    fn window_draws_are_those_of_single_tokens() {
        for seed in 0..2_000_u64 {
            for shape in [&[2_i32][..], &[1_i32, 2][..]] {
                let state = mlx::random::key(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .unwrap()
                    .reshape(shape)
                    .unwrap();
                let draws = TokenDraws::peek(&state, 4).unwrap();
                let mut single = state.clone();
                for (at, &uniform) in draws.uniforms().iter().enumerate() {
                    let alone = prepare_uniform(&mut single).unwrap().item::<f32>().unwrap();
                    assert!((0.0..1.0).contains(&uniform));
                    assert_eq!(uniform.to_bits(), alone.to_bits(), "seed {seed} token {at}");
                    let mut committed = state.clone();
                    draws.commit(&mut committed, at + 1).unwrap();
                    assert_eq!(committed.shape().as_slice(), shape);
                    assert_eq!(
                        committed.to_vec::<u32>().unwrap(),
                        single.to_vec::<u32>().unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn configured_mixed_batch_keeps_greedy_row_deterministic() {
        let greedy = Sampler::greedy();
        let sampled = Sampler::greedy().with_temperature(0.8);
        let logits: Array = (&[0.0_f32, 0.1, 2.0, 0.0, 0.1, 2.0][..], &[2_i32, 3_i32][..])
            .try_into()
            .unwrap();
        let mut prng: Array = (&[1_u32, 2, 3, 4][..], &[2_i32, 2_i32][..])
            .try_into()
            .unwrap();
        let tokens = sample_batch(&[&greedy, &sampled], &logits, &[&[], &[]], &mut prng).unwrap();

        assert_eq!(tokens[0], 2);
    }

    #[test]
    fn greedy_rows_break_ties_alike_in_any_batch() {
        let greedy = Sampler::greedy();
        let raw = [1.0_f32, 7.0, 0.5, 7.0, 7.0, 2.0];
        let row: Array = (&raw[..], &[1_i32, 6][..]).try_into().unwrap();
        let pair = mlx::ops::shape::concatenate(&[&row, &row], 0).unwrap();
        let mut key = mlx::random::key(1)
            .unwrap()
            .reshape(&[1_i32, 2][..])
            .unwrap();
        let alone = sample_batch(&[&greedy], &row, &[&[]], &mut key).unwrap();
        for other in [
            Sampler::greedy().with_temperature(0.8),
            Sampler::greedy().with_temperature(0.8).with_top_p(0.9),
            Sampler::greedy().with_repetition_penalty(1.1),
        ] {
            let mut keys = mlx::ops::shape::concatenate(&[&key, &key], 0).unwrap();
            let mixed = sample_batch(&[&greedy, &other], &pair, &[&[], &[2]], &mut keys).unwrap();
            assert_eq!(mixed[0], alone[0], "{other:?}");
        }
    }

    #[test]
    fn is_pipelinable_accepts_greedy() {
        assert!(Sampler::greedy().is_pipelinable());
    }

    #[test]
    fn is_pipelinable_rejects_temperature() {
        assert!(!Sampler::greedy().with_temperature(0.7).is_pipelinable());
    }

    #[test]
    fn is_pipelinable_rejects_repetition_penalty() {
        assert!(!Sampler::greedy()
            .with_repetition_penalty(1.1)
            .is_pipelinable());
    }

    #[test]
    fn is_pipelinable_rejects_frequency_penalty() {
        assert!(!Sampler::greedy()
            .with_frequency_penalty(0.5)
            .is_pipelinable());
    }

    #[test]
    fn is_pipelinable_rejects_presence_penalty() {
        assert!(!Sampler::greedy()
            .with_presence_penalty(0.5)
            .is_pipelinable());
    }

    #[test]
    fn sample_async_greedy_returns_lazy_array_with_correct_token() {
        // Construct a [vocab=8] f32 Array with the max at index 3.
        let logits_data: Vec<f32> = vec![0.1, 0.2, 0.3, 5.0, 0.4, 0.5, 0.6, 0.7];
        let logits: mlx::Array = (logits_data.as_slice(), &[8_i32][..])
            .try_into()
            .expect("build logits array");

        let s = Sampler::greedy();
        let result = s.sample_async_greedy(&logits).expect("sample_async_greedy");

        // Pin the shape contract: argmax with keepdims=false returns either
        // 0-D scalar or [1]. Either is fine for the pipeline (Task 3 will
        // .reshape((1,1)) which accepts both), but the test asserts the
        // actual shape to surface any future MLX wrapper changes.
        let shape = result.shape();
        let shape_slice = shape.as_slice();
        assert!(
            shape_slice.is_empty() || shape_slice == [1_i32],
            "unexpected shape from argmax(All, keepdims=false): {shape_slice:?}"
        );

        // Materialise to confirm correct value.
        let token: u32 = result.item().expect("item");
        assert_eq!(token, 3, "expected argmax index 3, got {token}");
    }

    #[test]
    fn sample_async_greedy_rejects_temperature() {
        let logits_data: Vec<f32> = vec![0.1_f32; 4];
        let logits: mlx::Array = (logits_data.as_slice(), &[4_i32][..])
            .try_into()
            .expect("build logits array");

        let s = Sampler::greedy().with_temperature(0.7);
        let r = s.sample_async_greedy(&logits);
        assert!(
            r.is_err(),
            "non-greedy temperature must reject async-greedy path"
        );
    }

    #[test]
    fn sample_async_greedy_rejects_penalty() {
        let logits_data: Vec<f32> = vec![0.1_f32; 4];
        let logits: mlx::Array = (logits_data.as_slice(), &[4_i32][..])
            .try_into()
            .expect("build logits array");

        let s = Sampler::greedy().with_repetition_penalty(1.1);
        let r = s.sample_async_greedy(&logits);
        assert!(
            r.is_err(),
            "repetition_penalty must reject async-greedy path"
        );
    }

    // ── is_greedy tests ──────────────────────────────────────────────

    #[test]
    fn is_greedy_true_for_default() {
        let s = Sampler::greedy();
        assert!(s.is_greedy());
    }

    #[test]
    fn is_greedy_false_when_temperature_set() {
        let s = Sampler::greedy().with_temperature(0.7);
        assert!(!s.is_greedy());
    }

    #[test]
    fn is_greedy_ignores_sampling_filters_at_zero_temperature() {
        let s = Sampler::greedy()
            .with_top_k(2)
            .with_top_p(0.9)
            .with_min_p(0.1);
        assert!(s.is_greedy());
    }

    #[test]
    fn is_greedy_false_when_repetition_penalty_set() {
        let s = Sampler::greedy().with_repetition_penalty(1.1);
        assert!(!s.is_greedy());
    }

    // ── sample_batch tests ───────────────────────────────────────────

    fn make_logits_b_vocab(b: usize, vocab: usize, max_at_per_row: &[usize]) -> Array {
        // Build a [B, vocab] f32 Array with row i's argmax at column max_at_per_row[i].
        assert_eq!(b, max_at_per_row.len(), "max indices must match B");
        let mut flat: Vec<f32> = vec![0.0; b * vocab];
        for (i, &max_col) in max_at_per_row.iter().enumerate() {
            flat[i * vocab + max_col] = 100.0;
        }
        let arr: Array = (&flat[..], &[b as i32, vocab as i32][..])
            .try_into()
            .expect("logits Array");
        arr
    }

    #[test]
    fn sample_batch_all_greedy_returns_per_row_argmax() {
        let samplers_owned: Vec<Sampler> = (0..4).map(|_| Sampler::greedy()).collect();
        let samplers: Vec<&Sampler> = samplers_owned.iter().collect();
        let logits = make_logits_b_vocab(4, 64, &[3, 7, 17, 63]);
        let histories: Vec<&[u32]> = vec![&[], &[], &[], &[]];
        // All-greedy fast path: PRNG unused, but API requires &mut Array [4, 2].
        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let tokens =
            sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch greedy");
        assert_eq!(tokens, vec![3, 7, 17, 63]);
    }

    #[test]
    fn sample_batch_b1_greedy() {
        // B=1 edge case.
        let s = Sampler::greedy();
        let samplers = vec![&s];
        let logits = make_logits_b_vocab(1, 32, &[15]);
        let histories: Vec<&[u32]> = vec![&[]];
        let mut prng: Array = (&[0_u32; 2][..], &[1_i32, 2_i32][..]).try_into().unwrap();
        let tokens =
            sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch B=1");
        assert_eq!(tokens, vec![15]);
    }

    #[test]
    fn sample_batch_zero_temperature_with_http_filters_returns_argmax() {
        let s = Sampler::greedy().with_top_p(1.0).with_top_k(8);
        let samplers = vec![&s];
        let logits: Array = (&[0.1_f32, 1.5, 7.0, 3.0][..], &[1_i32, 4_i32][..])
            .try_into()
            .unwrap();
        let histories: Vec<&[u32]> = vec![&[]];
        let mut prng: Array = (&[0_u32; 2][..], &[1_i32, 2_i32][..]).try_into().unwrap();

        let tokens = sample_batch(&samplers, &logits, &histories, &mut prng)
            .expect("zero-temperature HTTP filters must retain greedy semantics");

        assert_eq!(tokens, vec![2]);
    }

    #[test]
    fn sample_batch_mismatched_samplers_errs() {
        let s = Sampler::greedy();
        let samplers = vec![&s, &s]; // 2 samplers
        let logits = make_logits_b_vocab(4, 32, &[0, 1, 2, 3]); // B=4
        let histories: Vec<&[u32]> = vec![&[]; 2];
        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let r = sample_batch(&samplers, &logits, &histories, &mut prng);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("samplers.len()"), "msg: {msg}");
    }

    #[test]
    fn sample_batch_mismatched_histories_errs() {
        let s = Sampler::greedy();
        let samplers = vec![&s, &s, &s, &s];
        let logits = make_logits_b_vocab(4, 32, &[0, 1, 2, 3]);
        let histories: Vec<&[u32]> = vec![&[], &[]]; // 2 histories
        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let r = sample_batch(&samplers, &logits, &histories, &mut prng);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("histories.len()"), "msg: {msg}");
    }

    #[test]
    fn sample_batch_3d_logits_errs() {
        let s = Sampler::greedy();
        let samplers = vec![&s];
        // 3D logits [1, 1, 32] — caller should slice to 2D first.
        let flat: Vec<f32> = vec![0.0; 32];
        let logits: Array = (&flat[..], &[1_i32, 1_i32, 32_i32][..]).try_into().unwrap();
        let histories: Vec<&[u32]> = vec![&[]];
        let mut prng: Array = (&[0_u32; 2][..], &[1_i32, 2_i32][..]).try_into().unwrap();
        let r = sample_batch(&samplers, &logits, &histories, &mut prng);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("2-D"), "msg: {msg}");
    }

    #[test]
    fn probe_categorical_batched_single_key_independent_rows() {
        use mlx::random;
        // Build [B=4, vocab=8] logits where each row has its argmax at a different col.
        let mut data: Vec<f32> = vec![0.0; 32];
        for i in 0..4 {
            data[i * 8 + i] = 100.0;
        } // row i argmax at col i
        let logits: Array = (&data[..], &[4_i32, 8_i32][..]).try_into().expect("logits");
        let key = random::key(42).expect("key");
        let tokens = random::categorical(&logits)
            .key(&key)
            .sample()
            .expect("sample");
        assert_eq!(
            tokens.shape().as_slice(),
            &[4],
            "categorical([B,vocab]) → [B]"
        );
        let v: Vec<u32> = tokens.to_vec().expect("to_vec");
        // Each row's argmax dominates → categorical concentrates on that col.
        assert_eq!(
            v,
            vec![0, 1, 2, 3],
            "row i should sample col i (skewed logits)"
        );
    }

    #[test]
    #[ignore] // bench-mode, run on demand
    fn probe_sort_vs_partition_vocab_151k() {
        use mlx::ops::sort;
        use std::time::Instant;
        let b = 4usize;
        let vocab = 151936usize;
        let data: Vec<f32> = (0..b * vocab).map(|i| (i as f32).sin()).collect();
        let arr: Array = (&data[..], &[b as i32, vocab as i32][..])
            .try_into()
            .unwrap();
        arr.eval().unwrap();

        let t0 = Instant::now();
        let sorted = sort::sort(&arr, -1).unwrap();
        sorted.eval().unwrap();
        let dt_sort = t0.elapsed();

        let t1 = Instant::now();
        let parted = sort::partition(&arr, (vocab - 50) as i32, -1).unwrap();
        parted.eval().unwrap();
        let dt_part = t1.elapsed();

        eprintln!(
            "[T0 bench] sort=[B=4,vocab=151936] {dt_sort:?} | partition(kth=151886) {dt_part:?}"
        );
    }

    #[test]
    fn probe_argsort_inverse_permutation_identity() {
        use mlx::ops::{indexing, sort};
        let b = 2usize;
        let vocab = 8usize;
        let data: Vec<f32> = vec![
            0.1, 0.05, 0.2, 0.3, 0.05, 0.1, 0.1, 0.1, // row 0
            0.2, 0.15, 0.1, 0.05, 0.1, 0.15, 0.15, 0.1, // row 1
        ];
        let probs: Array = (&data[..], &[b as i32, vocab as i32][..])
            .try_into()
            .unwrap();
        let idx = sort::argsort(&probs, -1).unwrap();
        let inv = sort::argsort(&idx, -1).unwrap();
        // For each row: take_along_axis(idx, inv, -1) should produce arange(vocab) per row
        let got = indexing::take_along_axis(&idx, &inv, -1).unwrap();
        let got_v: Vec<u32> = got.to_vec().unwrap();
        let expected: Vec<u32> = (0..vocab as u32).chain(0..vocab as u32).collect();
        assert_eq!(got_v, expected, "inverse permutation identity failed");
    }

    #[test]
    fn sample_batch_configured_fallback_no_panic_in_range() {
        // B=4 where ONE row has temperature → mixed batch → configured_pipeline (3e.1b).
        // Per-row PRNG reproducibility is NOT preserved (spec NG6); test verifies
        // no panic + all tokens in vocab range. PRNG drift accepted per NG6.
        let s_greedy = Sampler::greedy();
        let s_temp = Sampler::greedy().with_temperature(0.7).with_seed(42);
        let samplers: Vec<&Sampler> = vec![&s_greedy, &s_temp, &s_greedy, &s_greedy];
        let logits = make_logits_b_vocab(4, 32, &[5, 10, 15, 20]);
        let histories: Vec<&[u32]> = vec![&[], &[], &[], &[]];

        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let tokens_batch =
            sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch mixed");

        assert_eq!(tokens_batch.len(), 4);
        for (i, &t) in tokens_batch.iter().enumerate() {
            assert!((t as usize) < 32, "row {i} token {t} out of range");
        }
    }

    // ── PerRowConfigs / collect_per_row_configs tests ─────────────────

    #[test]
    fn collect_per_row_configs_defaults_and_overrides() {
        let s1 = Sampler::greedy().with_temperature(0.7);
        let s2 = Sampler::greedy()
            .with_top_p(0.9)
            .with_repetition_penalty(1.1);
        let s3 = Sampler::greedy();
        let samplers: Vec<&Sampler> = vec![&s1, &s2, &s3];
        let cfg = collect_per_row_configs(&samplers, 32000).expect("collect");
        let temp: Vec<f32> = cfg.temp.to_vec().expect("temp vec");
        assert_eq!(temp, vec![0.7, 1.0, 1.0]);
        let rep: Vec<f32> = cfg.rep_pen.to_vec().expect("rep vec");
        assert_eq!(rep, vec![1.0, 1.1, 1.0]);
        let top_k: Vec<i32> = cfg.top_k.to_vec().expect("top_k vec");
        assert_eq!(top_k, vec![32000, 32000, 32000]);
        assert!(cfg.need_history);
    }

    // ── build_history_count tests ────────────────────────────────────

    #[test]
    fn build_history_count_per_row_bincount() {
        let h0: &[u32] = &[3, 3, 5];
        let h1: &[u32] = &[7];
        let h2: &[u32] = &[];
        let histories: Vec<&[u32]> = vec![h0, h1, h2];
        let counts = build_history_count(&histories, 8).expect("counts");
        let v: Vec<u32> = counts.to_vec().expect("to_vec");
        assert_eq!(&v[0..8], &[0, 0, 0, 2, 0, 1, 0, 0]);
        assert_eq!(&v[8..16], &[0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(&v[16..24], &[0; 8]);
    }

    // ── apply_penalties tests ────────────────────────────────────────

    fn make_logits(b: usize, vocab: usize, fill: f32) -> Array {
        let v: Vec<f32> = vec![fill; b * vocab];
        (&v[..], &[b as i32, vocab as i32][..])
            .try_into()
            .expect("logits")
    }

    #[test]
    fn apply_penalties_repetition_divides_seen_when_positive() {
        let logits = make_logits(1, 8, 2.0);
        let h0: &[u32] = &[5];
        let s = Sampler::greedy().with_repetition_penalty(2.0);
        let samplers: Vec<&Sampler> = vec![&s];
        let cfg = collect_per_row_configs(&samplers, 8).expect("cfg");
        let history_count = build_history_count(&[h0], 8).expect("hc");
        let out = apply_penalties(&logits, Some(&history_count), &cfg).expect("out");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!(
            (v[5] - 1.0).abs() < 1e-5,
            "row 0 token 5 should be 2.0/2.0=1.0; got {}",
            v[5]
        );
        assert!(
            (v[0] - 2.0).abs() < 1e-5,
            "row 0 token 0 unseen → unchanged"
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn greedy_penalties_accept_model_logit_dtypes() {
        let logits: Array = (&[2.0_f32, 1.5, 0.0][..], &[3_i32][..]).try_into().unwrap();
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let logits = logits.astype(dtype).unwrap();
            let mut key = mlx::random::key(0).unwrap();
            assert_eq!(
                Sampler::greedy()
                    .sample(&logits, &[0, 0], &mut key)
                    .unwrap(),
                0
            );
            for sampler in [
                Sampler::greedy().with_repetition_penalty(2.0),
                Sampler::greedy().with_frequency_penalty(1.0),
                Sampler::greedy().with_presence_penalty(1.0),
                Sampler::greedy()
                    .with_frequency_penalty(1.0)
                    .with_presence_penalty(1.0),
            ] {
                assert_eq!(
                    sampler.sample(&logits, &[0, 0], &mut key).unwrap(),
                    1,
                    "dtype={dtype:?}, sampler={sampler:?}"
                );
            }
        }
    }

    #[test]
    fn apply_penalties_frequency_subtracts_count_times_penalty() {
        let logits = make_logits(1, 8, 5.0);
        let h0: &[u32] = &[3, 3, 3];
        let s = Sampler::greedy().with_frequency_penalty(1.5);
        let samplers: Vec<&Sampler> = vec![&s];
        let cfg = collect_per_row_configs(&samplers, 8).expect("cfg");
        let history_count = build_history_count(&[h0], 8).expect("hc");
        let out = apply_penalties(&logits, Some(&history_count), &cfg).expect("out");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!(
            (v[3] - 0.5).abs() < 1e-4,
            "row 0 token 3 should be 5.0-4.5=0.5; got {}",
            v[3]
        );
        assert!((v[0] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn apply_penalties_presence_subtracts_once_per_token() {
        let logits = make_logits(1, 8, 5.0);
        let h0: &[u32] = &[3, 3, 3];
        let s = Sampler::greedy().with_presence_penalty(1.5);
        let samplers: Vec<&Sampler> = vec![&s];
        let cfg = collect_per_row_configs(&samplers, 8).expect("cfg");
        let history_count = build_history_count(&[h0], 8).expect("hc");
        let out = apply_penalties(&logits, Some(&history_count), &cfg).expect("out");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!(
            (v[3] - 3.5).abs() < 1e-4,
            "row 0 token 3 should be 5.0-1.5=3.5; got {}",
            v[3]
        );
        assert!((v[0] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn apply_penalties_short_circuit_when_no_history_needed() {
        let logits = make_logits(2, 8, 5.0);
        let s1 = Sampler::greedy().with_temperature(0.7);
        let s2 = Sampler::greedy().with_top_p(0.9);
        let samplers: Vec<&Sampler> = vec![&s1, &s2];
        let cfg = collect_per_row_configs(&samplers, 8).expect("cfg");
        assert!(!cfg.need_history);
        let out = apply_penalties(&logits, None, &cfg).expect("out");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!(v.iter().all(|&x| (x - 5.0).abs() < 1e-5));
    }

    // ── T2 batched ops unit tests ────────────────────────────────────────

    #[test]
    fn apply_temperature_scales_per_row() {
        let data: Vec<f32> = vec![2.0, 4.0, 3.0, 6.0];
        let logits: Array = (&data[..], &[2_i32, 2_i32][..]).try_into().unwrap();
        let temp: Array = (&[2.0_f32, 3.0][..], &[2_i32][..]).try_into().unwrap();
        let out = apply_temperature(&logits, &temp).expect("scaled");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!((v[0] - 1.0).abs() < 1e-5);
        assert!((v[1] - 2.0).abs() < 1e-5);
        assert!((v[2] - 1.0).abs() < 1e-5);
        assert!((v[3] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn tile_sampling_preserves_the_dense_distribution_and_cutoff_ties() -> Result<()> {
        const V: i32 = 65536;
        let mut raw = vec![-5.0; V as usize];
        for (rank, tile) in [17, 43, 61, 144, 220, 301, 390, 495]
            .into_iter()
            .enumerate()
        {
            raw[tile * 128 + 17] = 5.0 - (rank / 2) as f32;
        }
        let sampler = Sampler::greedy()
            .with_temperature(1.0)
            .with_top_k(5)
            .with_top_p(0.95);
        let logits = Array::try_from((raw.as_slice(), [1, V]))?;
        let actual =
            compact_topk_distribution(&logits, &sampler)?.expect("distinct selected tiles");
        let k = Array::try_from((&[5i32][..], [1]))?;
        let dense = apply_softmax(&apply_top_k_batched(&logits, &k)?)?.to_vec::<f32>()?;
        let expected = SamplingDistribution::from_unnormalized_support(
            V as usize,
            filter_sampling_support(&dense, 0.95, 0.0),
        )?;
        assert_eq!(actual.support, expected.support);
        for tile in 0..24 {
            raw[tile * 128 + 3] = 6.0;
        }
        let tied = Array::try_from((raw.as_slice(), [1, V]))?;
        assert!(compact_topk_distribution(&tied, &sampler)?.is_none());
        raw[51] = f32::NAN;
        let invalid = Array::try_from((raw.as_slice(), [1, V]))?;
        assert!(compact_topk_distribution(&invalid, &sampler)?.is_none());
        Ok(())
    }

    #[test]
    fn apply_top_k_batched_keeps_top_k_per_row() {
        let data: Vec<f32> = vec![1.0, 5.0, 3.0, 2.0, 1.0, 2.0, 3.0, 4.0];
        let logits: Array = (&data[..], &[2_i32, 4_i32][..]).try_into().unwrap();
        let topk: Array = (&[2_i32, 4_i32][..], &[2_i32][..]).try_into().unwrap();
        let out = apply_top_k_batched(&logits, &topk).expect("top_k");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        // Row 0 top-2: {5.0, 3.0} — indices 1 and 2; index 0 (1.0) and 3 (2.0) masked
        assert_eq!(v[0], f32::NEG_INFINITY);
        assert_eq!(v[1], 5.0);
        assert_eq!(v[2], 3.0);
        assert_eq!(v[3], f32::NEG_INFINITY);
        // Row 1 top-4 (all): all values kept
        assert_eq!(&v[4..8], &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn apply_top_k_batched_mixed_per_row() {
        // row 0: top_k=1 (keep max only); row 1: top_k=3 (keep top 3)
        // Forces mixed path (sort fallback).
        let data: Vec<f32> = vec![
            5.0, 1.0, 10.0, 2.0, // row 0: max is 10.0 at col 2
            4.0, 8.0, 3.0,
            7.0, // row 1: top 3 are 8.0, 7.0, 4.0 (cols 1, 3, 0); col 2 (3.0) → -inf
        ];
        let logits: Array = (&data[..], &[2_i32, 4_i32][..]).try_into().unwrap();
        let topk: Array = (&[1_i32, 3_i32][..], &[2_i32][..]).try_into().unwrap();
        let out = apply_top_k_batched(&logits, &topk).expect("top_k");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        // row 0: only col 2 (10.0) kept; others → -inf
        assert_eq!(v[0], f32::NEG_INFINITY, "row 0 col 0 (5.0) → -inf");
        assert_eq!(v[1], f32::NEG_INFINITY, "row 0 col 1 (1.0) → -inf");
        assert_eq!(v[2], 10.0, "row 0 col 2 (10.0) → kept");
        assert_eq!(v[3], f32::NEG_INFINITY, "row 0 col 3 (2.0) → -inf");
        // row 1: top 3 kept (col 0/1/3); col 2 (3.0) → -inf
        assert_eq!(v[4], 4.0, "row 1 col 0 (4.0) → kept (top 3)");
        assert_eq!(v[5], 8.0, "row 1 col 1 (8.0) → kept (max)");
        assert_eq!(v[6], f32::NEG_INFINITY, "row 1 col 2 (3.0) → -inf (rank 4)");
        assert_eq!(v[7], 7.0, "row 1 col 3 (7.0) → kept (top 3)");
    }

    #[test]
    fn apply_top_k_batched_uniform_per_row_uses_partition_fast_path() {
        // Uniform top_k=2 across batch → partition path. Verify correctness.
        let data: Vec<f32> = vec![1.0, 5.0, 3.0, 2.0, 4.0, 1.0, 6.0, 2.0];
        let logits: Array = (&data[..], &[2_i32, 4_i32][..]).try_into().unwrap();
        let topk: Array = (&[2_i32, 2_i32][..], &[2_i32][..]).try_into().unwrap();
        let out = apply_top_k_batched(&logits, &topk).expect("top_k");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        // row 0: top 2 are 5.0, 3.0 (cols 1, 2)
        assert_eq!(v[0], f32::NEG_INFINITY);
        assert_eq!(v[1], 5.0);
        assert_eq!(v[2], 3.0);
        assert_eq!(v[3], f32::NEG_INFINITY);
        // row 1: top 2 are 6.0, 4.0 (cols 2, 0)
        assert_eq!(v[4], 4.0);
        assert_eq!(v[5], f32::NEG_INFINITY);
        assert_eq!(v[6], 6.0);
        assert_eq!(v[7], f32::NEG_INFINITY);
    }

    #[test]
    fn apply_top_p_batched_keeps_nucleus_first_crossing_retained() {
        // probs row 0 (sorted desc by hand): 0.5, 0.3, 0.15, 0.05
        // top_p=0.6 → keep 0.5 + 0.3 (0.8 > 0.6, first crossing at 0.3 retained)
        let probs_row: Vec<f32> = vec![0.5, 0.05, 0.15, 0.3];
        let probs: Array = (&probs_row[..], &[1_i32, 4_i32][..]).try_into().unwrap();
        let tp: Array = (&[0.6_f32][..], &[1_i32][..]).try_into().unwrap();
        let out = apply_top_p_batched(&probs, &tp).expect("top_p");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        assert!((v[0] - 0.5).abs() < 1e-5, "col 0 (0.5) kept");
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2], 0.0);
        assert!(
            (v[3] - 0.3).abs() < 1e-5,
            "col 3 (0.3, first crossing) kept"
        );
    }

    #[test]
    fn apply_min_p_batched_filters_below_threshold() {
        let probs: Array = (&[0.5_f32, 0.3, 0.15, 0.05][..], &[1_i32, 4_i32][..])
            .try_into()
            .unwrap();
        let mp: Array = (&[0.4_f32][..], &[1_i32][..]).try_into().unwrap();
        let out = apply_min_p_batched(&probs, &mp).expect("min_p");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        // threshold = 0.4 * 0.5 = 0.2 → keep >= 0.2: {0.5, 0.3}; zero {0.15, 0.05}
        assert!((v[0] - 0.5).abs() < 1e-5);
        assert!((v[1] - 0.3).abs() < 1e-5);
        assert_eq!(v[2], 0.0);
        assert_eq!(v[3], 0.0);
    }

    #[test]
    fn renormalize_rows_sum_to_one() {
        let data: Vec<f32> = vec![0.5, 0.0, 0.0, 0.3, 0.2, 0.1, 0.0, 0.0];
        let probs: Array = (&data[..], &[2_i32, 4_i32][..]).try_into().unwrap();
        let out = renormalize(&probs).expect("renorm");
        let v: Vec<f32> = out.to_vec().expect("to_vec");
        let row0_sum = v[0] + v[1] + v[2] + v[3];
        let row1_sum = v[4] + v[5] + v[6] + v[7];
        assert!((row0_sum - 1.0).abs() < 1e-5);
        assert!((row1_sum - 1.0).abs() < 1e-5);
        // row0: 0.5 / (0.5+0.3) = 0.5/0.8 = 0.625
        assert!((v[0] - 0.625).abs() < 1e-5, "0.5 / 0.8 = 0.625");
    }

    // ── T3 integration tests ──────────────────────────────────────────────

    #[test]
    fn sample_batch_mixed_batch_uses_configured_pipeline_no_panic() {
        // B=4 mixed: row 0 greedy, row 1 temp=0.7, row 2 +top_p, row 3 +rep_pen
        let s0 = Sampler::greedy();
        let s1 = Sampler::greedy().with_temperature(0.7).with_seed(11);
        let s2 = Sampler::greedy()
            .with_temperature(0.8)
            .with_top_p(0.9)
            .with_seed(22);
        let s3 = Sampler::greedy()
            .with_temperature(0.5)
            .with_repetition_penalty(1.2)
            .with_seed(33);
        let samplers: Vec<&Sampler> = vec![&s0, &s1, &s2, &s3];

        let vocab = 16usize;
        let mut data = vec![0.0_f32; 4 * vocab];
        for i in 0..4 {
            data[i * vocab + i] = 10.0;
        }
        let logits: Array = (&data[..], &[4_i32, vocab as i32][..]).try_into().unwrap();
        let h0: &[u32] = &[];
        let h1: &[u32] = &[];
        let h2: &[u32] = &[];
        let h3: &[u32] = &[3, 3]; // exercises rep_pen on row 3
        let histories: Vec<&[u32]> = vec![h0, h1, h2, h3];

        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let tokens = sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch");
        assert_eq!(tokens.len(), 4);
        for (i, &t) in tokens.iter().enumerate() {
            assert!((t as usize) < vocab, "row {i} token {t} out of range");
        }
    }

    #[test]
    fn sample_batch_no_op_default_configured_pipeline_in_range() {
        // Peaked logits + only-temperature config → configured_pipeline invoked.
        // Verifies no panic + all tokens in vocab range; stochastic path
        // (temperature > 0) does not guarantee argmax even for peaked inputs.
        let s = Sampler::greedy().with_temperature(0.5).with_seed(7);
        let samplers: Vec<&Sampler> = vec![&s, &s, &s, &s];
        let vocab = 8usize;
        let mut data = vec![0.0_f32; 4 * vocab];
        for i in 0..4 {
            data[i * vocab + (i + 2) % vocab] = 100.0;
        }
        let logits: Array = (&data[..], &[4_i32, vocab as i32][..]).try_into().unwrap();
        let h: &[u32] = &[];
        let histories: Vec<&[u32]> = vec![h, h, h, h];
        let mut prng: Array = (&[0_u32; 8][..], &[4_i32, 2_i32][..]).try_into().unwrap();
        let tokens = sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch");
        assert_eq!(tokens.len(), 4);
        for (i, &t) in tokens.iter().enumerate() {
            assert!((t as usize) < vocab, "row {i} token {t} out of range");
        }
    }

    #[test]
    fn sample_batch_all_greedy_still_uses_fast_path() {
        // All rows greedy → must use 3e.1a argmax fast path (deterministic output).
        let s = Sampler::greedy();
        let samplers: Vec<&Sampler> = vec![&s, &s];
        let vocab = 4usize;
        let data: Vec<f32> = vec![1.0, 5.0, 2.0, 0.0, 9.0, 1.0, 0.0, 0.0];
        let logits: Array = (&data[..], &[2_i32, vocab as i32][..]).try_into().unwrap();
        let h: &[u32] = &[];
        let histories: Vec<&[u32]> = vec![h, h];
        let mut prng: Array = (&[0_u32; 4][..], &[2_i32, 2_i32][..]).try_into().unwrap();
        let tokens = sample_batch(&samplers, &logits, &histories, &mut prng).expect("sample_batch");
        assert_eq!(
            tokens,
            vec![1, 0],
            "argmax: row 0→col 1 (5.0), row 1→col 0 (9.0)"
        );
    }

    // ── slice_update probe tests (b1-p2.3e.2-t0) ────────────────────

    #[test]
    fn probe_slice_update_per_row_round_trip() {
        use mlx::ops::indexing::{slice, slice_update};
        let b_max = 4_usize;
        let zeros: Array =
            Array::zeros(&[b_max as i32, 2_i32][..], mlx::Dtype::Uint32).expect("zeros");
        // Write key [42, 43] into row 1.
        let key_row1: Array = (&[42_u32, 43_u32][..], &[1_i32, 2_i32][..])
            .try_into()
            .expect("key_row1");
        let after_write = slice_update(
            &zeros,
            &key_row1,
            &[1_i32, 0_i32][..],
            &[2_i32, 2_i32][..],
            &[1_i32, 1_i32][..],
        )
        .expect("slice_update");
        // Read row 1 back.
        let read_back =
            slice(&after_write, &[1_i32, 0_i32][..], &[2_i32, 2_i32][..]).expect("slice");
        let read_flat = read_back.reshape(&[2_i32][..]).expect("reshape");
        let v: Vec<u32> = read_flat.to_vec().expect("to_vec");
        assert_eq!(v, vec![42, 43], "round-trip slice_update + slice");
        // Row 0 should still be zeros.
        let row0 =
            slice(&after_write, &[0_i32, 0_i32][..], &[1_i32, 2_i32][..]).expect("slice row0");
        let row0_flat: Vec<u32> = row0
            .reshape(&[2_i32][..])
            .expect("reshape row0")
            .to_vec()
            .expect("to_vec row0");
        assert_eq!(row0_flat, vec![0, 0], "row 0 unmodified");
    }

    #[test]
    fn target_token_sampling_matches_distribution_sampling() {
        let vocab = 1021_i32;
        let rows = 3_i32;
        let logits_host = (0..rows * vocab)
            .map(|index| ((index * 37 % 509) as f32 - 254.0) * 0.017)
            .collect::<Vec<_>>();
        let logits: Array = (logits_host.as_slice(), &[rows, vocab][..])
            .try_into()
            .expect("logits");
        let first = Sampler::greedy().with_temperature(0.7).with_top_p(0.9);
        let second = Sampler::greedy()
            .with_temperature(0.8)
            .with_top_k(64)
            .with_top_p(0.85)
            .with_min_p(0.02);
        let third = Sampler::greedy()
            .with_temperature(1.1)
            .with_top_p(0.95)
            .with_repetition_penalty(1.05);
        let samplers = [&first, &second, &third];
        let histories = [&[][..], &[][..], &[2_u32, 2, 19, 31][..]];
        let uniforms = [0.0_f32, 0.38125, 0.999_999];

        let distributions =
            configured_distributions(&samplers, &logits, &histories).expect("distributions");
        let expected = distributions
            .iter()
            .zip(uniforms)
            .map(|(distribution, uniform)| distribution.sample_with_uniform(uniform))
            .collect::<Result<Vec<_>>>()
            .expect("sample distributions");
        let actual =
            sample_target_tokens_with_uniforms_batch(&samplers, &logits, &histories, &uniforms)
                .expect("sample target tokens");

        assert_eq!(actual, expected);
    }

    #[test]
    fn device_sampling_matches_host_sampling_on_whole_distributions() {
        let vocab = 1021_i32;
        let rows = 3_i32;
        let logits_host = (0..rows * vocab)
            .map(|index| ((index * 37 % 509) as f32 - 254.0) * 0.017)
            .collect::<Vec<_>>();
        let logits: Array = (logits_host.as_slice(), &[rows, vocab][..])
            .try_into()
            .expect("logits");
        let first = Sampler::greedy().with_temperature(1.0);
        let second = Sampler::greedy().with_temperature(0.6).with_top_k(64);
        let third = Sampler::greedy()
            .with_temperature(1.3)
            .with_repetition_penalty(1.05);
        let samplers = [&first, &second, &third];
        let histories = [&[][..], &[][..], &[2_u32, 2, 19, 31][..]];
        let distributions =
            configured_distributions(&samplers, &logits, &histories).expect("distributions");
        let prepared = prepare_target_tokens_with_uniforms_batch(&samplers, &logits, &histories)
            .expect("prepare");
        for step in 0..200 {
            let uniforms = [0, 1, 2].map(|row| ((step * 3 + row) as f32 * 0.618_034).fract());
            let expected = distributions
                .iter()
                .zip(uniforms)
                .map(|(distribution, uniform)| distribution.sample_with_uniform(uniform))
                .collect::<Result<Vec<_>>>()
                .expect("host samples");
            let uniforms_arr: Array = (&uniforms[..], &[rows][..]).try_into().expect("uniforms");
            let actual: Vec<u32> = prepared
                .sample_on_device(&uniforms_arr)
                .expect("device sample")
                .expect("whole distributions sample on the device")
                .to_vec()
                .expect("tokens");
            assert_eq!(actual, expected, "uniforms {uniforms:?}");
        }

        let nucleus = Sampler::greedy().with_temperature(1.0).with_top_p(0.9);
        let prepared = prepare_target_tokens_with_uniforms_batch(
            &[&nucleus],
            &indexing::slice(&logits, &[0_i32, 0][..], &[1, vocab][..]).expect("row"),
            &[&[][..]],
        )
        .expect("prepare nucleus");
        let uniform: Array = (&[0.5_f32][..], &[1_i32][..]).try_into().expect("uniform");
        assert!(prepared
            .sample_on_device(&uniform)
            .expect("check")
            .is_none());
    }

    #[test]
    fn device_sampled_rows_advance_each_key_like_host_sampling() {
        let vocab = 257_i32;
        let logits_host = (0..2 * vocab)
            .map(|index| ((index * 13 % 97) as f32 - 48.0) * 0.05)
            .collect::<Vec<_>>();
        let logits: Array = (logits_host.as_slice(), &[2, vocab][..])
            .try_into()
            .expect("logits");
        let sampler = Sampler::greedy().with_temperature(1.0);
        let samplers = [&sampler, &sampler];
        let histories = [&[][..], &[][..]];
        let keys: Vec<u32> = vec![1, 2, 3, 4];
        let mut device_state: Array = (&keys[..], &[2_i32, 2][..]).try_into().expect("keys");
        let mut host_state = device_state.clone();
        let device =
            configured_pipeline(&samplers, &logits, &histories, &mut device_state).expect("device");
        let distributions =
            configured_distributions(&samplers, &logits, &histories).expect("distributions");
        let mut host = Vec::new();
        let mut host_keys = Vec::new();
        for (row, distribution) in distributions.iter().enumerate() {
            let mut key =
                indexing::slice(&host_state, &[row as i32, 0][..], &[row as i32 + 1, 2][..])
                    .expect("row key")
                    .reshape(&[2_i32][..])
                    .expect("flat key");
            host.push(distribution.sample(&mut key).expect("host sample"));
            host_keys.push(key);
        }
        let refs: Vec<&Array> = host_keys.iter().collect();
        host_state = mlx::ops::shape::stack(&refs, 0).expect("stack");
        assert_eq!(device, host);
        assert_eq!(
            device_state.to_vec::<u32>().expect("device keys"),
            host_state.to_vec::<u32>().expect("host keys")
        );
    }

    #[test]
    fn sampling_history_is_required_only_for_effective_penalties() {
        let no_op = Sampler::greedy()
            .with_repetition_penalty(1.0)
            .with_frequency_penalty(0.0)
            .with_presence_penalty(0.0);
        assert!(!no_op.requires_sampling_history());
        assert!(Sampler::greedy()
            .with_repetition_penalty(1.01)
            .requires_sampling_history());
        assert!(Sampler::greedy()
            .with_frequency_penalty(-0.01)
            .requires_sampling_history());
        assert!(Sampler::greedy()
            .with_presence_penalty(0.01)
            .requires_sampling_history());
    }

    #[test]
    fn compact_sampling_support_matches_full_nucleus_when_boundary_is_strict() {
        let probabilities = [0.10_f32, 0.20, 0.30, 0.40, 0.0];
        let indices = [3_u32, 0, 4, 2, 1];
        let compact = filter_sampling_support_compact(
            &probabilities,
            &indices,
            0.8,
            0.0,
            probabilities.len(),
        )
        .expect("strict boundary should use compact support");
        let full = filter_sampling_support(&[0.20_f32, 0.0, 0.40, 0.10, 0.30], 0.8, 0.0);

        assert_eq!(compact, full);
    }

    #[test]
    fn compact_and_full_nucleus_break_boundary_ties_by_token_id() {
        // Tokens 5 and 1 tie at the top-p boundary; only one fits the
        // nucleus. Both paths must keep the lower token id regardless of the
        // candidate order they received.
        let full_probabilities = [0.5_f32, 0.1, 0.0, 0.3, 0.0, 0.1];
        let full = filter_sampling_support(&full_probabilities, 0.85, 0.0);
        assert_eq!(full, vec![(0, 0.5), (1, 0.1), (3, 0.3)]);
        for indices in [
            [5_u32, 3, 1, 0, 2, 4],
            [0_u32, 1, 2, 3, 4, 5],
            [4, 2, 0, 1, 3, 5],
        ] {
            let probabilities = indices.map(|token| full_probabilities[token as usize]);
            let compact = filter_sampling_support_compact(
                &probabilities,
                &indices,
                0.85,
                0.0,
                full_probabilities.len(),
            )
            .expect("tie inside the compact candidates");
            assert_eq!(compact, full, "candidate order {indices:?}");
        }
    }

    #[test]
    fn compact_sampling_support_falls_back_on_boundary_tie_or_missing_mass() {
        assert!(
            filter_sampling_support_compact(&[0.4_f32, 0.2, 0.2], &[0_u32, 1, 2], 0.5, 0.0, 3,)
                .is_none()
        );
        assert!(filter_sampling_support_compact(
            &[0.01_f32; 8],
            &[0_u32, 1, 2, 3, 4, 5, 6, 7],
            0.95,
            0.0,
            8,
        )
        .is_none());
    }

    #[test]
    #[ignore] // bench-mode
    fn probe_slice_update_per_row_bench() {
        use mlx::ops::indexing::slice_update;
        use std::time::Instant;
        let b_max = 4_usize;
        let mut prng_state: Array =
            Array::zeros(&[b_max as i32, 2_i32][..], mlx::Dtype::Uint32).expect("zeros");
        prng_state.eval().expect("eval");

        let key_new: Array = (&[1_u32, 2_u32][..], &[1_i32, 2_i32][..])
            .try_into()
            .expect("key");
        key_new.eval().expect("eval key");

        // Warm-up
        for _ in 0..3 {
            prng_state = slice_update(
                &prng_state,
                &key_new,
                &[0_i32, 0_i32][..],
                &[1_i32, 2_i32][..],
                &[1_i32, 1_i32][..],
            )
            .expect("warm");
            prng_state.eval().expect("eval");
        }

        // Bench: 100 iterations
        let t0 = Instant::now();
        for _ in 0..100 {
            prng_state = slice_update(
                &prng_state,
                &key_new,
                &[0_i32, 0_i32][..],
                &[1_i32, 2_i32][..],
                &[1_i32, 1_i32][..],
            )
            .expect("bench iter");
            prng_state.eval().expect("eval iter");
        }
        let elapsed = t0.elapsed();
        let per_call_us = elapsed.as_secs_f64() * 1e6 / 100.0;
        eprintln!("[T0 bench] slice_update [b_max=4, write row 0]: {per_call_us:.2} µs/call");
    }
}

/// Explicit test access to the same configured distribution pipeline used in production.
/// This module is not enabled by default and carries no model verification policy.
#[cfg(feature = "test-support")]
pub mod test_support {
    use super::*;
    #[derive(Debug, Clone)]
    pub struct Distribution(SamplingDistribution);
    impl Distribution {
        pub fn new(probabilities: Vec<f32>) -> Result<Self> {
            SamplingDistribution::new(probabilities).map(Self)
        }
        pub fn len(&self) -> usize {
            self.0.len()
        }
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }
        pub fn probability(&self, token: u32) -> f32 {
            self.0.probability(token)
        }
        pub fn probabilities(&self) -> Vec<f32> {
            self.0.probabilities()
        }
        pub fn sample_with_uniform(&self, uniform: f32) -> Result<u32> {
            self.0.sample_with_uniform(uniform)
        }
    }
    pub fn distributions(
        sampler: &Sampler,
        logits: &Array,
        histories: &[&[u32]],
    ) -> Result<Vec<Distribution>> {
        sampler
            .distributions(logits, histories)
            .map(|rows| rows.into_iter().map(Distribution).collect())
    }
}
