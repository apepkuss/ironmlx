//! A compact screening projection for unconstrained greedy MTP proposals.
//! The target and the final ranking of the proposed rows use the checkpoint head.
use crate::core::speculative_model::DraftSampling;
use crate::nn::Linear;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

const VOCAB: i32 = 248320;
const GROUP: i32 = 64;

/// The 32,768 token ids most frequent in greedy outputs for public prompt
/// sets (English and Chinese instructions, math, code), strictly ascending,
/// little-endian `u32`. Qwen4 keeps the token ids of the Qwen3.x vocabulary,
/// so this is the table measured for Qwen3.6 MoE.
const FREQUENT: &[u8] = include_bytes!("qwen4_draft_vocab.u32le");
/// The first ids (bytes and the shortest merges) always stay candidates.
const LOW: u32 = 4096;
/// Request-local candidates outside the base rows.
const EXTRA: usize = 16_384;

/// Candidate rows every request drafts from: the frequent tokens and the low
/// ids, gathered from the checkpoint head once per model.
pub(super) struct DraftBase {
    member: Vec<u64>,
    host: std::sync::Arc<[u32]>,
    ids: Array,
    rows: [Array; 3],
}

impl DraftBase {
    /// Bytes of the gathered rows of a `hidden`-wide six-bit head.
    pub(super) fn bytes(hidden: u64) -> u64 {
        (FREQUENT.len() as u64 / 4 + u64::from(LOW)) * (hidden * 6 / 8 + hidden / 64 * 4 + 4)
    }

    pub(super) fn new(head: &Linear, t: StreamOrDevice) -> Result<Self> {
        let mut ids: Vec<u32> = FREQUENT
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .filter(|&id| id < VOCAB as u32)
            .chain(0..LOW)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut member = vec![0u64; VOCAB as usize / 64 + 1];
        for &id in &ids {
            member[id as usize / 64] |= 1 << (id % 64);
        }
        let host: std::sync::Arc<[u32]> = ids.into();
        let ids = Array::try_from((&host[..], [i32::try_from(host.len())?]))?;
        let p = head.quantized_parts().expect("checked draft head");
        let gather = |a| mlx::ops::indexing::take_on(a, &ids, 0, t);
        let rows = [
            gather(p.weight)?,
            gather(p.scales)?,
            gather(p.biases.expect("checked affine biases"))?,
        ];
        mlx::transforms::eval(&[&rows[0], &rows[1], &rows[2]])?;
        Ok(Self {
            member,
            host,
            ids,
            rows,
        })
    }

    fn contains(&self, id: u32) -> bool {
        self.member
            .get(id as usize / 64)
            .is_some_and(|word| word >> (id % 64) & 1 == 1)
    }
}

/// The request's own candidates beyond [`DraftBase`]: prompt and generated
/// tokens the base lacks.
#[derive(Clone, Default)]
pub(super) struct ContextVocabulary {
    prompt: std::sync::Arc<std::collections::BTreeSet<u32>>,
    projected: Option<(Array, Array, Array, Array)>,
    /// The ids of [`Self::scores`] on the host, for the current candidates.
    host: Option<std::sync::Arc<[u32]>>,
}
impl ContextVocabulary {
    /// The recorded ids in ascending order; the projection is derived from them.
    pub(super) fn ids(&self) -> Vec<u32> {
        self.prompt.iter().copied().collect()
    }
    pub(super) fn from_ids(ids: impl IntoIterator<Item = u32>) -> Self {
        Self {
            prompt: std::sync::Arc::new(ids.into_iter().collect()),
            projected: None,
            host: None,
        }
    }
    pub(super) fn record(&mut self, base: &DraftBase, tokens: &Array) -> Result<()> {
        // Host token ids are read in place; casting would queue GPU work.
        let ids = if tokens.dtype() == Dtype::Uint32 {
            tokens.to_vec::<u32>()?
        } else {
            tokens.astype(Dtype::Uint32)?.to_vec::<u32>()?
        };
        // Only a new id changes the candidate rows, so accepted tokens can be
        // recorded every step without regathering the projection.
        let fresh: Vec<u32> = ids
            .into_iter()
            .filter(|&id| id < VOCAB as u32 && !base.contains(id) && !self.prompt.contains(&id))
            .collect();
        if fresh.is_empty() || self.prompt.len() >= EXTRA {
            return Ok(());
        }
        let known = std::sync::Arc::make_mut(&mut self.prompt);
        for id in fresh {
            if known.len() >= EXTRA {
                break;
            }
            known.insert(id);
        }
        self.projected = None;
        self.host = None;
        Ok(())
    }
    /// Every candidate's score for `h` and the token id of each score.
    pub(super) fn scores(
        &mut self,
        base: &DraftBase,
        head: &Linear,
        h: &Array,
        t: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        let project = |w: &Array, sc: &Array, b: &Array| {
            mlx::quantization::quantized_matmul_on(
                h,
                w,
                sc,
                Some(b),
                true,
                Some(GROUP),
                Some(6),
                "affine",
                t,
            )
        };
        let [w, sc, b] = &base.rows;
        let common = project(w, sc, b)?;
        // A state saved by an older layout may repeat base ids; they are
        // gathered again and lose every tie to the base row.
        if self.prompt.is_empty() {
            return Ok((common, base.ids.clone()));
        }
        if self.projected.is_none() {
            let extra: Vec<u32> = self.prompt.iter().copied().collect();
            let extra = Array::try_from((extra.as_slice(), [i32::try_from(extra.len())?]))?;
            let p = head.quantized_parts().expect("checked draft head");
            let gather = |a| mlx::ops::indexing::take_on(a, &extra, 0, t);
            let w = gather(p.weight)?;
            let sc = gather(p.scales)?;
            let b = gather(p.biases.expect("checked affine biases"))?;
            let ids = mlx::ops::shape::concatenate_on(&[&base.ids, &extra], 0, t)?;
            self.projected = Some((ids, w, sc, b));
        }
        let (ids, w, sc, b) = self.projected.as_ref().unwrap();
        let logits = mlx::ops::shape::concatenate_on(&[&common, &project(w, sc, b)?], -1, t)?;
        Ok((logits, ids.clone()))
    }

    /// The token id of each score [`Self::scores`] returns, in its order.
    pub(super) fn host_ids(&mut self, base: &DraftBase) -> std::sync::Arc<[u32]> {
        if self.prompt.is_empty() {
            return base.host.clone();
        }
        self.host
            .get_or_insert_with(|| {
                base.host
                    .iter()
                    .copied()
                    .chain(self.prompt.iter().copied())
                    .collect()
            })
            .clone()
    }

    /// The highest scoring candidate.
    pub(super) fn propose(
        &mut self,
        base: &DraftBase,
        head: &Linear,
        h: &Array,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let (scores, ids) = self.scores(base, head, h, t)?;
        rank(&scores, &ids, t)
    }

    /// One candidate sampled on the device as `sampling` describes with
    /// `uniform.0[uniform.1]`; the token stays there.
    pub(super) fn propose_sampled(
        &mut self,
        base: &DraftBase,
        head: &Linear,
        h: &Array,
        sampling: DraftSampling,
        uniform: (&Array, usize),
        t: StreamOrDevice,
    ) -> Result<Array> {
        let (scores, ids) = self.scores(base, head, h, t)?;
        sample(&scores, &ids, sampling, uniform, t)
    }
}
/// One of `ids` sampled from `scores` `[1, 1, C]` with element `uniform.1`
/// of the FP32 uniforms `uniform.0` (see the kernel source).
fn sample(
    scores: &Array,
    ids: &Array,
    sampling: DraftSampling,
    uniform: (&Array, usize),
    target: StreamOrDevice,
) -> Result<Array> {
    anyhow::ensure!(
        uniform.0.dtype() == Dtype::Float32 && uniform.1 < uniform.0.size(),
        "draft sampling needs FP32 uniforms holding position {}",
        uniform.1
    );
    static SAMPLE: OnceLock<MetalKernel> = OnceLock::new();
    if SAMPLE.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_draft_sample")
            .inputs(&["logits", "ids", "params", "uniforms"])
            .outputs(&["token"])
            .source(include_str!("qwen4_m5_draft_sample.metal"))
            .build()?;
        let _ = SAMPLE.set(kernel);
    }
    let params = [
        sampling.temperature.recip(),
        sampling.top_p,
        sampling.min_p,
        uniform.1 as f32,
        sampling.top_k as f32,
    ];
    let params = Array::try_from((&params[..], [5]))?;
    let mut out = SAMPLE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[scores, ids, &params, uniform.0])
        .output_shapes(&[Shape::from([1, 1])])
        .output_dtypes(&[Dtype::Uint32])
        // Room for the ties a BF16 cutoff keeps beyond the top-k.
        .template_int("CAP", 2 * DraftSampling::MAX_TOP_K as i32)
        .grid(256, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

fn rank(exact: &Array, ids: &Array, target: StreamOrDevice) -> Result<Array> {
    static RANK: OnceLock<MetalKernel> = OnceLock::new();
    if RANK.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qwen4_m5_draft_rank")
            .inputs(&["logits", "ids"])
            .outputs(&["token"])
            .source(include_str!("qwen4_m5_rank.metal"))
            .build()?;
        let _ = RANK.set(kernel);
    }
    let mut out = RANK
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[exact, ids])
        .output_shapes(&[Shape::from([1, 1])])
        .output_dtypes(&[Dtype::Uint32])
        .grid(256, 1, 1)
        .threadgroup(256, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironmlx_core::sampler::{sample_candidates_with_uniform, Sampler};
    use serial_test::serial;

    /// The device draft sampler picks the token the host picks from the same
    /// scores with the same uniform, away from the last-bit ties of a
    /// cumulative boundary.
    #[test]
    #[serial(mlx_metal)]
    fn device_sampling_follows_the_host_sampler() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        let count = 37_003_usize;
        // A few close leaders over a flat tail, with repeated values so the
        // top-k cutoff has ties; ids are not in ascending order.
        let scores: Vec<f32> = (0..count)
            .map(|i| {
                let noise = ((i * 2_654_435_761) % 1_000) as f32 / 1_000.0;
                match i % 1_571 {
                    0 => 9.0 + noise,
                    1..=3 => 8.0,
                    _ => noise * 4.0 - 6.0,
                }
            })
            .collect();
        let ids: Vec<u32> = (0..count as u32)
            .map(|i| (i * 7 + 3) % count as u32)
            .collect();
        let device_scores = mlx::ops::cast::astype(
            &Array::try_from((scores.as_slice(), [1, 1, count as i32]))?,
            Dtype::Bfloat16,
        )?;
        // The host reads the scores the device does.
        let scores: Vec<f32> = mlx::ops::cast::astype(&device_scores, Dtype::Float32)?.to_vec()?;
        let device_ids = Array::try_from((ids.as_slice(), [count as i32]))?;
        let target = StreamOrDevice::default();
        for sampler in [
            Sampler::greedy().with_temperature(1.0).with_top_k(20),
            Sampler::greedy()
                .with_temperature(0.7)
                .with_top_k(20)
                .with_top_p(0.95),
            Sampler::greedy()
                .with_temperature(1.3)
                .with_top_k(64)
                .with_top_p(0.8)
                .with_min_p(0.05),
            Sampler::greedy().with_temperature(1.0).with_top_k(1),
        ] {
            let mut differing = 0;
            let draws = 200;
            for step in 0..draws {
                let uniform = (step as f32 + 0.37) / draws as f32;
                let sampling = DraftSampling::new(&sampler).expect("device sampler");
                // The kernel reads its uniform from the second position.
                let uniforms = Array::try_from((&[0.5, uniform][..], [2]))?;
                let token: Vec<u32> = sample(
                    &device_scores,
                    &device_ids,
                    sampling,
                    (&uniforms, 1),
                    target,
                )?
                .to_vec()?;
                let host = sample_candidates_with_uniform(&sampler, &scores, &ids, uniform)?
                    .expect("host sampler");
                differing += usize::from(token != [host]);
            }
            assert!(
                differing <= draws / 100,
                "{differing} of {draws} draws differ under {sampler:?}"
            );
        }
        Ok(())
    }
}
