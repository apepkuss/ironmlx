//! A compact screening projection for unconstrained greedy MTP proposals.
//! The target and the final ranking of the proposed rows use the checkpoint head.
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
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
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
