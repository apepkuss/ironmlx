//! A compact screening projection for unconstrained greedy MTP proposals.
//! The target and the final ranking of the proposed rows use the checkpoint head.
use crate::nn::Linear;
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

const VOCAB: i32 = 248320;
const GROUP: i32 = 64;

#[derive(Clone, Default)]
pub(super) struct ContextVocabulary {
    prompt: std::sync::Arc<std::collections::BTreeSet<u32>>,
    projected: Option<(Array, Array, Array, Array)>,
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
        }
    }
    pub(super) fn record(&mut self, tokens: &Array) -> Result<()> {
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
            .filter(|id| (4096..VOCAB as u32).contains(id) && !self.prompt.contains(id))
            .collect();
        if fresh.is_empty() || self.prompt.len() >= 16_384 {
            return Ok(());
        }
        let known = std::sync::Arc::make_mut(&mut self.prompt);
        for id in fresh {
            if known.len() >= 16_384 {
                break;
            }
            known.insert(id);
        }
        self.projected = None;
        Ok(())
    }
    pub(super) fn propose(
        &mut self,
        head: &Linear,
        h: &Array,
        t: StreamOrDevice,
    ) -> Result<Option<Array>> {
        if self.prompt.is_empty() {
            return Ok(None);
        }
        if self.projected.is_none() {
            let base = 4096u32;
            let vocab: Vec<u32> = (0..base)
                .chain(self.prompt.range(base..).copied())
                .collect();
            let ids = Array::try_from((vocab.as_slice(), [i32::try_from(vocab.len())?]))?;
            let p = head.quantized_parts().expect("checked draft head");
            let gather = |a| mlx::ops::indexing::take_on(a, &ids, 0, t);
            let w = gather(p.weight)?;
            let sc = gather(p.scales)?;
            let b = gather(p.biases.expect("checked affine biases"))?;
            self.projected = Some((ids, w, sc, b));
        }
        let (ids, w, sc, b) = self.projected.as_ref().unwrap();
        let logits = mlx::quantization::quantized_matmul_on(
            h,
            w,
            sc,
            Some(b),
            true,
            Some(GROUP),
            Some(6),
            "affine",
            t,
        )?;
        Ok(Some(rank(&logits, ids, t)?))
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
