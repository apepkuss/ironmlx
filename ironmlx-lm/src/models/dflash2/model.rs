use std::collections::BTreeMap;

use anyhow::{anyhow, Context};
use mlx::{Array, Dtype, StreamOrDevice};

use crate::core::Loader;
use crate::nn::{Linear, RmsNorm};
use crate::Result;

use super::attention::{AttentionLane, DFlash2KvCache};
use super::config::{DFlash2Config, DFlash2TargetSpec};
use super::layer::DFlash2DecoderLayer;
use super::selector::DFlash2CandidateSelector;
use super::{load_linear, DFlash2DraftTree, DFlash2Target};

/// Precision of the draft projections as loaded, read from the projection
/// objects themselves rather than from the requested option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2DraftPrecision {
    /// Projection objects inspected (fused storage and its row views each count).
    pub projections: usize,
    /// Affine bits shared by every projection; `None` when all are unquantized.
    pub bits: Option<i32>,
}

#[derive(Clone)]
pub struct DFlash2DraftCache {
    pub(super) layers: Vec<DFlash2KvCache>,
    pub(super) last_draft_context: Option<Array>,
    /// Tokens of this request outside the target's draft vocabulary, in
    /// order of first appearance (prompt, then generated window anchors);
    /// greedy drafts may propose them too (see
    /// [`DFlash2Target::dflash2_draft_vocab_project_on`]).
    extra_vocab: Vec<u32>,
    extra_seen: std::collections::HashSet<u32>,
}

/// Most request tokens added to a draft vocabulary.
const MAX_EXTRA_VOCAB: usize = 4096;

impl DFlash2DraftCache {
    fn from_layers(layers: Vec<DFlash2KvCache>) -> Self {
        Self {
            layers,
            last_draft_context: None,
            extra_vocab: Vec::new(),
            extra_seen: std::collections::HashSet::new(),
        }
    }

    /// Request tokens the target's draft vocabulary lacks, in order of first
    /// appearance.
    pub fn extra_vocab(&self) -> &[u32] {
        &self.extra_vocab
    }

    /// Record request tokens (prompt or generated) that the target's draft
    /// vocabulary lacks, so later drafts can propose them.
    pub fn note_tokens<T: DFlash2Target>(
        &mut self,
        target_model: &T,
        tokens: &[u32],
    ) -> Result<()> {
        for &token in tokens {
            if self.extra_vocab.len() >= MAX_EXTRA_VOCAB {
                break;
            }
            if !self.extra_seen.contains(&token) && target_model.dflash2_draft_vocab_lacks(token)? {
                self.extra_seen.insert(token);
                self.extra_vocab.push(token);
            }
        }
        Ok(())
    }

    /// Forget the newest `rows` context rows of every layer.
    pub fn trim_newest(&mut self, rows: usize, target: StreamOrDevice) -> Result<()> {
        let rows = i32::try_from(rows)?;
        for layer in &mut self.layers {
            layer.trim_newest(rows, target)?;
        }
        Ok(())
    }

    pub fn position_signature(&self) -> Result<(i32, i32)> {
        let first = self
            .layers
            .first()
            .ok_or_else(|| anyhow!("DFlash2 draft cache has no layers"))?;
        let signature = (first.processed(), first.len());
        if self
            .layers
            .iter()
            .any(|layer| (layer.processed(), layer.len()) != signature)
        {
            return Err(anyhow!("DFlash2 draft cache layer positions diverged"));
        }
        Ok(signature)
    }

    pub fn stack_rows_on(rows: &[&Self], target: StreamOrDevice) -> Result<Self> {
        let layer_count = rows
            .first()
            .ok_or_else(|| anyhow!("DFlash2 draft cache row stack cannot be empty"))?
            .layers
            .len();
        if rows.iter().any(|row| row.layers.len() != layer_count) {
            return Err(anyhow!("DFlash2 draft cache layer count mismatch"));
        }
        let mut layers = Vec::with_capacity(layer_count);
        for layer_index in 0..layer_count {
            let layer_rows = rows
                .iter()
                .map(|row| &row.layers[layer_index])
                .collect::<Vec<_>>();
            layers.push(DFlash2KvCache::stack_rows_on(&layer_rows, target)?);
        }
        Ok(Self::from_layers(layers))
    }

    pub fn row_on(&self, row: usize, target: StreamOrDevice) -> Result<Self> {
        self.layers
            .iter()
            .map(|layer| layer.row_on(row, target))
            .collect::<Result<Vec<_>>>()
            .map(Self::from_layers)
    }
}

struct NativeDraft {
    artifact_identity: String,
    instance: super::DFlash2Instance,
    config: DFlash2Config,
    fc: Linear,
    hidden_norm: RmsNorm,
    layers: Vec<DFlash2DecoderLayer>,
    norm: RmsNorm,
    selector: DFlash2CandidateSelector,
    /// Projections live in single-resident M5 stores: every proposal arms
    /// the M5 route.
    m5_resident: bool,
    /// The checkpoint came quantized; it may leave single projections in BF16.
    quantized_checkpoint: bool,
}

/// Block draft used by the target verification runtime.
pub struct DFlash2DraftModel(DraftKind);

enum DraftKind {
    Native(Box<NativeDraft>),
    Inkling {
        draft: Box<super::dspark::DSparkDraft>,
        config: Box<DFlash2Config>,
        instance: super::DFlash2Instance,
        artifact_identity: String,
    },
}

impl DFlash2DraftModel {
    pub fn from_loader(
        loader: &Loader,
        target: impl Into<DFlash2TargetSpec>,
        bits: Option<i32>,
    ) -> Result<Self> {
        Ok(Self(DraftKind::Native(Box::new(NativeDraft::from_loader(
            loader, target, bits,
        )?))))
    }

    pub fn from_loader_for_target<T: DFlash2Target>(
        loader: &Loader,
        target: &T,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        Ok(Self(DraftKind::Native(Box::new(
            NativeDraft::from_loader_for_target(loader, target, draft_bits)?,
        ))))
    }

    pub fn from_loader_for_flash(
        loader: &Loader,
        target: &crate::models::flash_core::config::FlashTextConfig,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        Ok(Self(DraftKind::Native(Box::new(
            NativeDraft::from_loader_for_flash(loader, target, draft_bits)?,
        ))))
    }

    pub fn from_inkling_sidecar(loader: &Loader, path: &std::path::Path) -> Result<Self> {
        let target = crate::models::inkling2::Inkling2Config::from_loader(loader)?;
        let draft = super::dspark::DSparkDraft::load(path, &target, loader)?;
        let c = &draft.config;
        let config = DFlash2Config {
            architectures: vec!["Inkling2DSpark".to_owned()],
            attention_bias: false,
            dtype: "bfloat16".to_owned(),
            hidden_act: "silu".to_owned(),
            hidden_size: c.hidden_size,
            intermediate_size: c.intermediate_size,
            is_causal: false,
            head_dim: c.head_dim,
            layer_types: (0..c.num_hidden_layers)
                .map(|i| {
                    if c.local_layer_ids.contains(&i) {
                        "sliding_attention".into()
                    } else {
                        "full_attention".into()
                    }
                })
                .collect(),
            max_position_embeddings: c.max_position_embeddings,
            model_type: "inkling2_dspark".into(),
            num_attention_heads: c.num_attention_heads,
            num_hidden_layers: c.num_hidden_layers,
            num_key_value_heads: c.num_key_value_heads,
            num_target_layers: target.text_config.visits().len() as i32,
            rms_norm_eps: c.rms_norm_eps,
            rope_parameters: super::DFlash2RopeParameters {
                rope_theta: c.rope_theta,
                rope_type: "default".into(),
            },
            sliding_window: c.sliding_window_size,
            vocab_size: target.text_config.unpadded_vocab_size,
            dflash_config: super::DFlash2Parameters {
                block_size: c.block_size,
                conv_group_size: 0,
                conv_kernel_size: 0,
                mask_token_id: 0,
                selector_rank: c.markov_rank,
                selector_top_k: 1,
                target_layer_ids: c.target_layer_ids.clone(),
            },
        };
        let artifact_dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        Ok(Self(DraftKind::Inkling {
            draft: Box::new(draft),
            config: Box::new(config),
            instance: super::DFlash2Instance::new(),
            artifact_identity: crate::core::artifact_identity::artifact_identity(artifact_dir)?,
        }))
    }

    pub fn is_inkling_dspark(&self) -> bool {
        matches!(self.0, DraftKind::Inkling { .. })
    }

    /// The mask token a proposal never holds, when the drafter reserves one.
    /// The Inkling DSpark drafter reserves none: its configured mask id (0)
    /// only pads blocks and is an ordinary token ("!") the model may emit.
    pub fn reserved_mask_token(&self) -> Option<u32> {
        (!self.is_inkling_dspark()).then_some(self.config().dflash_config.mask_token_id)
    }

    pub fn config(&self) -> &DFlash2Config {
        match &self.0 {
            DraftKind::Native(d) => d.config(),
            DraftKind::Inkling { config, .. } => config,
        }
    }

    /// Identity of the checkpoint files the drafter was loaded from.
    pub fn artifact_identity(&self) -> &str {
        match &self.0 {
            DraftKind::Native(d) => d.artifact_identity(),
            DraftKind::Inkling {
                artifact_identity, ..
            } => artifact_identity,
        }
    }

    pub fn instance(&self) -> &super::DFlash2Instance {
        match &self.0 {
            DraftKind::Native(d) => d.instance(),
            DraftKind::Inkling { instance, .. } => instance,
        }
    }

    pub fn projection_precision(&self) -> Result<DFlash2DraftPrecision> {
        match &self.0 {
            DraftKind::Native(d) => d.projection_precision(),
            DraftKind::Inkling { config, .. } => Ok(DFlash2DraftPrecision {
                projections: 9 * config.num_hidden_layers as usize + 2,
                bits: None,
            }),
        }
    }

    pub fn share_weight_layout_if_requested(&mut self) -> Result<usize> {
        match &mut self.0 {
            DraftKind::Native(d) => d.share_weight_layout_if_requested(),
            DraftKind::Inkling { .. } => Ok(0),
        }
    }

    pub fn make_cache(&self, offset: i32) -> Result<DFlash2DraftCache> {
        match &self.0 {
            DraftKind::Native(d) => d.make_cache(offset),
            DraftKind::Inkling { config, .. } => Ok(DFlash2DraftCache::from_layers(
                (0..config.num_hidden_layers)
                    .map(|_| DFlash2KvCache::new(config.sliding_window - 1, offset))
                    .collect::<Result<Vec<_>>>()?,
            )),
        }
    }

    pub fn prewarm_on<T: DFlash2Target>(&self, model: &T) -> Result<()> {
        match &self.0 {
            DraftKind::Native(d) => d.prewarm_on(model),
            DraftKind::Inkling { draft, .. } => draft.prewarm(model, &mut self.make_cache(0)?),
        }
    }

    pub fn propose_greedy_on<T: DFlash2Target>(
        &self,
        model: &T,
        input: &Array,
        hidden: &Array,
        cache: &mut DFlash2DraftCache,
        t: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Ok(self
            .propose_greedy_with_confidence_on(model, input, hidden, cache, t, false)?
            .0)
    }

    pub fn propose_greedy_with_confidence_on<T: DFlash2Target>(
        &self,
        model: &T,
        input: &Array,
        hidden: &Array,
        cache: &mut DFlash2DraftCache,
        t: impl Into<StreamOrDevice>,
        confidence: bool,
    ) -> Result<(Array, Option<Array>)> {
        match &self.0 {
            DraftKind::Native(d) => {
                d.propose_greedy_with_confidence_on(model, input, hidden, cache, t, confidence)
            }
            DraftKind::Inkling { draft, .. } => {
                draft.propose(model, input, hidden, cache, t.into(), confidence)
            }
        }
    }

    /// See [`NativeDraft::propose_chained_on`]; `None` where the pair cannot
    /// chain drafts.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_chained_on<T: DFlash2Target>(
        &self,
        model: &T,
        anchor: &Array,
        proposals: usize,
        hidden: &Array,
        kept: &Array,
        cache: &mut DFlash2DraftCache,
        t: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        match &self.0 {
            DraftKind::Native(d) => {
                d.propose_chained_on(model, anchor, proposals, hidden, kept, cache, t)
            }
            DraftKind::Inkling { .. } => Ok(None),
        }
    }

    /// See [`NativeDraft::propose_rows_on`]; `None` where the pair has no
    /// kernels for it.
    pub fn propose_rows_on<T: DFlash2Target>(
        &self,
        model: &T,
        shape: [usize; 2],
        lanes: &mut [DFlash2DraftLane<'_>],
        t: StreamOrDevice,
    ) -> Result<Option<Vec<[Array; 4]>>> {
        match &self.0 {
            DraftKind::Native(d) => d.propose_rows_on(model, shape, lanes, t),
            DraftKind::Inkling { .. } => Ok(None),
        }
    }

    /// Start a DSpark proposal block of up to `limit` positions after
    /// `anchor` (`[1, 1]`); `None` for other drafters.
    pub fn dspark_begin<T: DFlash2Target>(
        &self,
        model: &T,
        anchor: &Array,
        hidden: &Array,
        cache: &mut DFlash2DraftCache,
        limit: usize,
        t: StreamOrDevice,
    ) -> Result<Option<super::dspark::DSparkBlock>> {
        match &self.0 {
            DraftKind::Native(_) => Ok(None),
            DraftKind::Inkling { draft, .. } => draft
                .begin(model, anchor, hidden, cache, limit, t)
                .map(Some),
        }
    }

    /// Project a DSpark block's proposals (with confidences) up to `count`.
    pub fn dspark_extend<T: DFlash2Target>(
        &self,
        model: &T,
        block: &mut super::dspark::DSparkBlock,
        count: usize,
        t: StreamOrDevice,
    ) -> Result<()> {
        match &self.0 {
            DraftKind::Native(_) => anyhow::bail!("not a DSpark drafter"),
            DraftKind::Inkling { draft, .. } => draft.extend(model, block, count, true, t),
        }
    }

    pub fn propose_greedy_ragged_on<T: DFlash2Target>(
        &self,
        model: &T,
        input: &Array,
        hidden: &[&Array],
        caches: &mut [&mut DFlash2DraftCache],
        t: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        match &self.0 {
            DraftKind::Native(d) => d.propose_greedy_ragged_on(model, input, hidden, caches, t),
            DraftKind::Inkling { draft, .. } => {
                anyhow::ensure!(
                    hidden.len() == 1 && caches.len() == 1,
                    "DSpark draft supports one row"
                );
                Ok(draft
                    .propose(model, input, hidden[0], caches[0], t.into(), false)?
                    .0)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_on<T: DFlash2Target>(
        &self,
        callback: &mut dyn FnMut() -> Result<()>,
        model: &T,
        input: &Array,
        hidden: &Array,
        cache: &mut DFlash2DraftCache,
        tree: DFlash2TreeSpec,
        t: impl Into<StreamOrDevice>,
    ) -> Result<DFlash2DraftTree> {
        match &self.0 {
            DraftKind::Native(d) => {
                d.propose_tree_on(callback, model, input, hidden, cache, tree, t)
            }
            DraftKind::Inkling { .. } => anyhow::bail!("DSpark uses linear block proposals"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2TreeSpec {
    pub max_nodes: usize,
    pub children_per_node: usize,
}

impl NativeDraft {
    pub fn from_loader_for_target<T: DFlash2Target>(
        loader: &Loader,
        target: &T,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        ensure_checkpoint_precision(loader, draft_bits)?;
        let config = DFlash2Config::from_loader(loader)?;
        target.dflash2_validate_draft_config(&config)?;
        let draft = Self::from_validated_config(loader, config, draft_bits)?;
        if target.dflash2_draft_window_kernels() {
            let mut projections = vec![&draft.fc, draft.selector.projection()];
            for layer in &draft.layers {
                projections.extend(layer.projections());
            }
            for projection in projections {
                projection.prepare_window_tiles(StreamOrDevice::default())?;
            }
        }
        Ok(draft)
    }
    pub fn from_loader(
        loader: &Loader,
        target: impl Into<DFlash2TargetSpec>,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        if loader.quant_meta().is_some() {
            return Err(anyhow!(
                "DFlash2 execution requires the official unquantized BF16 draft checkpoint"
            ));
        }
        let config = DFlash2Config::from_loader(loader)?;
        config.ensure_target_compatible(&target.into())?;
        Self::from_validated_config(loader, config, draft_bits)
    }

    pub fn from_loader_for_flash(
        loader: &Loader,
        target: &crate::models::flash_core::config::FlashTextConfig,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        if loader.quant_meta().is_some() {
            anyhow::bail!("Flash DFlash2 requires the original BF16 draft checkpoint");
        }
        let config = DFlash2Config::from_loader(loader)?;
        config.ensure_flash_next_compatible(target)?;
        Self::from_validated_config(loader, config, draft_bits)
    }

    fn from_validated_config(
        loader: &Loader,
        config: DFlash2Config,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        validate_tensor_manifest(loader, &config)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        for index in 0..config.num_hidden_layers {
            layers.push(DFlash2DecoderLayer::from_loader(
                loader, index, &config, draft_bits,
            )?);
        }
        Ok(Self {
            instance: super::DFlash2Instance::new(),
            artifact_identity: crate::core::artifact_identity::artifact_identity(
                loader.model_dir(),
            )?,
            fc: load_linear(loader, "fc", draft_bits)?,
            hidden_norm: RmsNorm::from_loader(loader, "hidden_norm", config.rms_norm_eps)?,
            norm: RmsNorm::from_loader(loader, "norm", config.rms_norm_eps)?,
            selector: DFlash2CandidateSelector::from_loader(loader, &config, draft_bits)?,
            layers,
            config,
            m5_resident: false,
            quantized_checkpoint: loader.quant_meta().is_some(),
        })
    }

    /// Profile setting `DFLASH2_DRAFT_M5_RESIDENT`: move the input, layer and
    /// MLP projections into single-resident M5 stores (call after any
    /// precision check: shared projections hide their quantized arrays).
    /// Returns the number of stores created.
    pub fn share_weight_layout_if_requested(&mut self) -> Result<usize> {
        if !super::m5_resident_requested() || self.m5_resident {
            return Ok(0);
        }
        let mut stores = usize::from(self.fc.share_whole()?.is_some());
        for layer in &mut self.layers {
            stores += layer.share_weight_layout()?;
        }
        self.m5_resident = stores > 0;
        tracing::info!(stores, "DFlash2 drafter projections in resident M5 layout");
        Ok(stores)
    }

    /// The window kernels for this drafter's blocks and contexts.
    fn window_scopes(&self) -> impl Drop {
        use crate::nn::product_stable_qmm::{
            proposals_scope, window_scope, SharedScope, WindowScope,
        };
        struct Scopes {
            _window: WindowScope,
            _wide: Option<SharedScope>,
        }
        impl Drop for Scopes {
            fn drop(&mut self) {}
        }
        Scopes {
            _window: window_scope(),
            _wide: (self.config.dflash_config.block_size > crate::nn::m5_window::ROWS)
                .then(proposals_scope),
        }
    }

    fn m5_scope(&self, requested: bool) -> Option<crate::nn::m5_affine4::Scope> {
        (self.m5_resident || requested).then(crate::nn::m5_affine4::scope)
    }

    pub fn artifact_identity(&self) -> &str {
        &self.artifact_identity
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Identity of this loaded drafter.
    pub fn instance(&self) -> &super::DFlash2Instance {
        &self.instance
    }

    /// Precision of every projection as loaded. Norms, convolution base
    /// kernels and selector codebooks are never quantized and are not counted.
    /// Mixed precision is an error: runtime quantization applies to all of
    /// them, and a quantized checkpoint counts the projections it quantized.
    pub fn projection_precision(&self) -> Result<DFlash2DraftPrecision> {
        let mut projections = vec![&self.fc, self.selector.projection()];
        for layer in &self.layers {
            projections.extend(layer.projections());
        }
        let bits: Vec<Option<i32>> = projections
            .iter()
            .map(|projection| projection.quantized_parts().map(|parts| parts.bits))
            .filter(|bits| bits.is_some() || !self.quantized_checkpoint)
            .collect();
        let first = bits[0];
        anyhow::ensure!(
            bits.iter().all(|value| *value == first),
            "DFlash2 draft projections have mixed precision: {bits:?}"
        );
        Ok(DFlash2DraftPrecision {
            projections: bits.len(),
            bits: first,
        })
    }

    pub fn make_cache(&self, initial_offset: i32) -> Result<DFlash2DraftCache> {
        let max_size = self.config.sliding_window - 1;
        let layers = (0..self.layers.len())
            .map(|_| DFlash2KvCache::new(max_size, initial_offset))
            .collect::<Result<Vec<_>>>()?;
        Ok(DFlash2DraftCache::from_layers(layers))
    }

    /// Before serving: one greedy proposal of every block length so the
    /// drafter's kernel libraries and compiled graphs exist before scored
    /// requests.
    pub fn prewarm_on<T: DFlash2Target>(&self, target_model: &T) -> Result<()> {
        let started = std::time::Instant::now();
        let target = StreamOrDevice::default();
        let context_dim = self.config.hidden_size
            * i32::try_from(self.config.dflash_config.target_layer_ids.len())?;
        let mask = self.config.dflash_config.mask_token_id;
        for length in 2..=self.config.dflash_config.block_size {
            let mut cache = self.make_cache(0)?;
            let mut block = vec![1000_u32];
            block.resize(length as usize, mask);
            let block: Array = (&block[..], &[1_i32, length][..]).try_into()?;
            let dtype = target_model.dflash2_embed_on(&block, target)?.dtype();
            let context = Array::zeros((1_i32, 4_i32, context_dim), dtype)?;
            let tokens =
                self.propose_greedy_on(target_model, &block, &context, &mut cache, target)?;
            mlx::transforms::eval(&[&tokens])?;
        }
        // Drafts chained behind a verify take every verified row as context.
        for rows in 1..=self.config.dflash_config.block_size {
            let mut cache = self.make_cache(0)?;
            let anchor = Array::try_from((&[1000_u32][..], [1, 1]))?;
            let dtype = target_model.dflash2_embed_on(&anchor, target)?.dtype();
            let context = Array::zeros((1_i32, rows, context_dim), dtype)?;
            let kept = Array::try_from((&[1_i32][..], [1]))?;
            let proposals = usize::try_from(self.config.dflash_config.block_size - 1)?;
            if let Some((tokens, path)) = self.propose_chained_on(
                target_model,
                &anchor,
                proposals,
                &context,
                &kept,
                &mut cache,
                target,
            )? {
                mlx::transforms::eval(&[&tokens, &path])?;
            }
            let drawn = target_model
                .dflash2_rejection_sampling()
                .then_some(super::chain::Draw {
                    seed: 0,
                    temperature: 1.0,
                });
            for (common, draw) in [(false, None), (true, None), (false, drawn), (true, drawn)] {
                let mut cache = self.make_cache(0)?;
                if let Some(rows) = self.propose_rows_on(
                    target_model,
                    [proposals, proposals],
                    &mut [DFlash2DraftLane {
                        anchor: anchor.clone(),
                        context: context.clone(),
                        kept: Some(kept.clone()),
                        common,
                        draw,
                        cache: &mut cache,
                    }],
                    target,
                )? {
                    mlx::transforms::eval(&rows.iter().flatten().collect::<Vec<_>>())?;
                }
            }
        }
        self.prewarm_joined_on(target_model, target)?;
        // Ragged multi-request proposals of every certified batch width.
        let max_batch = target_model
            .dflash2_verify_capabilities()
            .supported_shapes
            .iter()
            .map(|shape| shape.batch_width)
            .max()
            .unwrap_or(1);
        for batch in 2..=max_batch {
            let batch_i32 = i32::try_from(batch)?;
            for length in 2..=self.config.dflash_config.block_size {
                let mut caches = (0..batch)
                    .map(|_| self.make_cache(0))
                    .collect::<Result<Vec<_>>>()?;
                let mut block = Vec::new();
                for _ in 0..batch {
                    block.push(1000_u32);
                    block.resize(block.len() + length as usize - 1, mask);
                }
                let block: Array = (&block[..], &[batch_i32, length][..]).try_into()?;
                let dtype = target_model.dflash2_embed_on(&block, target)?.dtype();
                let contexts = (0..batch)
                    .map(|row| Array::zeros((1_i32, 3 + row as i32, context_dim), dtype))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let context_refs = contexts.iter().collect::<Vec<_>>();
                let mut cache_refs = caches.iter_mut().collect::<Vec<_>>();
                let tokens = self.propose_greedy_ragged_on(
                    target_model,
                    &block,
                    &context_refs,
                    &mut cache_refs,
                    target,
                )?;
                mlx::transforms::eval(&[&tokens])?;
            }
        }
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "DFlash2 drafter prewarmed"
        );
        Ok(())
    }

    /// Proposals of two to four requests in one pass, with contexts that fill
    /// each width of the window products and with one or both vocabularies.
    fn prewarm_joined_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        target: StreamOrDevice,
    ) -> Result<()> {
        if target_model.dflash2_shared_window_rows() == 0 {
            return Ok(());
        }
        let context_dim = self.config.hidden_size
            * i32::try_from(self.config.dflash_config.target_layer_ids.len())?;
        let proposals = usize::try_from(self.config.dflash_config.block_size - 1)?;
        let anchor = Array::try_from((&[1000_u32][..], [1, 1]))?;
        let dtype = target_model.dflash2_embed_on(&anchor, target)?.dtype();
        let kept = Array::try_from((&[1_i32][..], [1]))?;
        let sampled = target_model
            .dflash2_rejection_sampling()
            .then_some(super::chain::Draw {
                seed: 0,
                temperature: 1.0,
            });
        for lanes in 2..=4_usize {
            for rows in 1..=self.config.dflash_config.block_size {
                for draw in [None, sampled] {
                    let mut caches = (0..lanes)
                        .map(|_| self.make_cache(0))
                        .collect::<Result<Vec<_>>>()?;
                    let mut of = caches
                        .iter_mut()
                        .enumerate()
                        .map(|(at, cache)| {
                            Ok(DFlash2DraftLane {
                                anchor: anchor.clone(),
                                context: Array::zeros((1_i32, rows, context_dim), dtype)?,
                                kept: (rows > 1).then(|| kept.clone()),
                                common: rows % 2 == 0 || at > 0,
                                draw,
                                cache,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if let Some(rows) =
                        self.propose_rows_on(target_model, [proposals, proposals], &mut of, target)?
                    {
                        mlx::transforms::eval(&rows.iter().flatten().collect::<Vec<_>>())?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn propose_greedy_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        input_ids: &Array,
        target_hidden: &Array,
        cache: &mut DFlash2DraftCache,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Ok(self
            .propose_greedy_with_confidence_on(
                target_model,
                input_ids,
                target_hidden,
                cache,
                target,
                false,
            )?
            .0)
    }

    /// [`Self::propose_greedy_on`] that also returns, when `with_confidence`,
    /// the drafter's log-probability of its most likely token at every draft
    /// position (`[L]`, f32; the selector's lattice walk may pick a different
    /// token, so this is a confidence in the position, not in the chosen
    /// token). `None` otherwise.
    pub fn propose_greedy_with_confidence_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        input_ids: &Array,
        target_hidden: &Array,
        cache: &mut DFlash2DraftCache,
        target: impl Into<StreamOrDevice>,
        with_confidence: bool,
    ) -> Result<(Array, Option<Array>)> {
        let target = target.into();
        // Single-request drafts take the M5 route when the projections live
        // in the resident M5 layout.
        let _m5_draft = self.m5_scope(false);
        let _window = target_model
            .dflash2_draft_window_kernels()
            .then(|| self.window_scopes());
        let _native_walk = target_model
            .dflash2_draft_fast_paths()
            .then(super::selector::native_walk_scope);
        self.validate_proposal(input_ids, target_hidden, cache, false)?;
        // The window anchor (the last committed token) joins the request's
        // draft vocabulary before this projection when the target restricts it.
        if input_ids.shape().as_slice()[0] == 1 && target_model.dflash2_draft_vocab_enabled()? {
            let anchor = input_ids.to_vec::<u32>()?;
            cache.note_tokens(target_model, &anchor[..1])?;
        }
        let (proposal_hidden, logits, vocab_ids, anchor) = self.proposal_lattice_on(
            target_model,
            input_ids,
            target_hidden,
            cache,
            target,
            false,
            None,
            false,
        )?;
        if target_model.dflash2_draft_window_kernels() && vocab_ids.is_none() {
            if let Some((tokens, confidence)) =
                self.selector
                    .select_path_on(&proposal_hidden, &logits, &anchor, target)?
            {
                let confidence = with_confidence
                    .then(|| confidence.reshape_on((-1,), target))
                    .transpose()?;
                return Ok((tokens, confidence));
            }
        }
        let confidence = if with_confidence {
            let logits = mlx::ops::cast::astype_on(&logits, mlx::Dtype::Float32, target)?;
            let top = mlx::ops::reduction::max_on(&logits, &[-1][..], false, target)?;
            let total = mlx::ops::reduction::logsumexp_on(&logits, &[-1][..], false, target)?;
            Some((&top - &total).reshape_on((-1,), target)?)
        } else {
            None
        };
        let tokens = self.selector.select_greedy_on(
            &proposal_hidden,
            &logits,
            vocab_ids.as_ref(),
            &anchor,
            target,
        )?;
        Ok((tokens, confidence))
    }

    /// The next window's greedy proposals and their path log-probabilities,
    /// drafted behind a verify the host has not read yet: `target_hidden`
    /// holds every verified row, of which the first `kept` (`[1]`) stay, and
    /// `anchor` (`[1, 1]`) is the token after them. The caller then settles
    /// the cache with [`DFlash2DraftCache::trim_newest`].
    #[allow(clippy::too_many_arguments)]
    fn propose_chained_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        anchor: &Array,
        proposals: usize,
        target_hidden: &Array,
        kept: &Array,
        cache: &mut DFlash2DraftCache,
        target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        if !target_model.dflash2_draft_window_kernels() {
            return Ok(None);
        }
        let _window = self.window_scopes();
        let masks = vec![self.config.dflash_config.mask_token_id; proposals];
        let masks = Array::try_from((masks.as_slice(), [1, i32::try_from(proposals)?]))?;
        let input = mlx::ops::shape::concatenate_on(&[anchor, &masks], 1, target)?;
        let (hidden, logits, _, anchor) = self.proposal_lattice_on(
            target_model,
            &input,
            target_hidden,
            cache,
            target,
            false,
            Some(kept),
            false,
        )?;
        let path = self
            .selector
            .select_path_on(&hidden, &logits, &anchor, target)?
            .ok_or_else(|| anyhow!("DFlash2 chained draft needs the path kernels"))?;
        Ok(Some((path.0, path.1.reshape_on((-1,), target)?)))
    }

    /// The next window's proposals as a tree of `nodes` nodes over `proposals`
    /// positions after `anchor` (`[1, 1]`): tokens, the row each follows and
    /// its log-probability (see [`selector::DFlash2CandidateSelector::select_rows_on`]).
    /// `target_hidden` is the context to take in; with `kept` (`[1]`) only
    /// its first rows stay, as in [`Self::propose_chained_on`]. `common`
    /// proposes from [`DFlash2Target::dflash2_common_vocab`] alone. With
    /// `draw` a row's children are draws from its candidates, and the fourth
    /// array is what [`super::chain::reject_window_on`] reads.
    #[allow(clippy::too_many_arguments)]
    fn propose_rows_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        [proposals, nodes]: [usize; 2],
        lanes: &mut [DFlash2DraftLane<'_>],
        target: StreamOrDevice,
    ) -> Result<Option<Vec<[Array; 4]>>> {
        if !target_model.dflash2_draft_window_kernels() {
            return Ok(None);
        }
        let _window = self.window_scopes();
        let mask = self.config.dflash_config.mask_token_id;
        let masks = vec![mask; proposals];
        let masks = Array::try_from((masks.as_slice(), [1, i32::try_from(proposals)?]))?;
        let inputs = lanes
            .iter()
            .map(|lane| mlx::ops::shape::concatenate_on(&[&lane.anchor, &masks], 1, target))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let draws: Vec<_> = lanes.iter_mut().map(|lane| lane.draw.take()).collect();
        let mut lattices: Vec<LatticeLane<'_>> = lanes
            .iter_mut()
            .zip(&inputs)
            .map(|(lane, input_ids)| LatticeLane {
                input_ids,
                target_hidden: &lane.context,
                kept: lane.kept.as_ref(),
                common: lane.common,
                cache: lane.cache,
            })
            .collect();
        let mut proposed = Vec::with_capacity(draws.len());
        for ((hidden, logits, _, anchor), draw) in self
            .proposal_lattices_on(target_model, &mut lattices, target, false)?
            .into_iter()
            .zip(draws)
        {
            let Some(rows) = self.selector.select_rows_on(
                &hidden,
                &logits,
                &anchor,
                nodes,
                mask,
                target_model.dflash2_tree_chances(),
                draw,
                target,
            )?
            else {
                return Ok(None);
            };
            proposed.push(rows);
        }
        Ok(Some(proposed))
    }

    /// Greedy proposals for rows at different draft-cache positions (each
    /// with its own context hidden and cache). Weight-bound work (input and
    /// output projections, MLP, LM head, selector) runs once for all rows;
    /// each row's context projection and attention keep the single-row path.
    /// Returns `[B, L - 1]`.
    pub fn propose_greedy_ragged_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        input_ids: &Array,
        target_hiddens: &[&Array],
        caches: &mut [&mut DFlash2DraftCache],
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        // The draft's affine4 projections on the M5 route (profile setting).
        let _m5_draft = self.m5_scope(ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_DRAFT_M5,
        ));
        let input_shape = input_ids.shape();
        let input_dims = input_shape.as_slice();
        if input_dims.len() != 2
            || input_dims[1] < 2
            || input_dims[1] > self.config.dflash_config.block_size
        {
            return Err(anyhow!(
                "DFlash2 ragged proposal input must be [B,L] with 2<=L<={}, got {input_dims:?}",
                self.config.dflash_config.block_size
            ));
        }
        let batch = input_dims[0];
        let rows = usize::try_from(batch)?;
        if rows < 2 || target_hiddens.len() != rows || caches.len() != rows {
            return Err(anyhow!(
                "DFlash2 ragged proposal needs >=2 rows, one context and cache each"
            ));
        }
        let expected_context = self.config.hidden_size
            * i32::try_from(self.config.dflash_config.target_layer_ids.len())?;
        for (row, (hidden, cache)) in target_hiddens.iter().zip(caches.iter()).enumerate() {
            let dims = hidden.shape();
            let dims = dims.as_slice();
            if dims.len() != 3 || dims[0] != 1 || dims[1] <= 0 || dims[2] != expected_context {
                return Err(anyhow!(
                    "DFlash2 ragged row {row} target hidden must be [1,S,{expected_context}], got {dims:?}"
                ));
            }
            if cache.layers.len() != self.layers.len() {
                return Err(anyhow!(
                    "DFlash2 ragged row {row} cache layer count mismatch"
                ));
            }
            let processed = cache.layers[0].processed();
            if cache
                .layers
                .iter()
                .any(|layer| layer.processed() != processed)
            {
                return Err(anyhow!(
                    "DFlash2 ragged row {row} cache layer offsets diverged"
                ));
            }
        }
        // The projections run flattened over all rows (weights read once);
        // their rounding may differ from a single-row draft, which changes
        // at most the proposal, never the verified tokens.
        let _drafter_fusion = crate::nn::dflash2_drafter_fusion::scope();

        let mut hidden = target_model.dflash2_embed_on(input_ids, target)?;
        let mut contexts = Vec::with_capacity(rows);
        let mut masks = Vec::with_capacity(rows);
        // One context projection for every row's new context
        // (rows are independent), split back per row.
        let batched_contexts = if ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_DRAFT_BATCHED,
        ) {
            let refs = target_hiddens.to_vec();
            let all = mlx::ops::shape::concatenate_on(&refs, 1, target)?;
            let projected = self
                .hidden_norm
                .forward_on(&self.fc.forward_on(&all, target)?, target)?;
            let mut start = 0_i32;
            let mut parts = Vec::with_capacity(rows);
            for hidden in target_hiddens {
                let len = hidden.shape().as_slice()[1];
                parts.push(mlx::ops::indexing::slice_strided_on(
                    &projected,
                    &[0_i32, start, 0][..],
                    &[1_i32, start + len, self.config.hidden_size][..],
                    &[1_i32, 1, 1][..],
                    target,
                )?);
                start += len;
            }
            Some(parts)
        } else {
            None
        };
        for (row, (target_hidden, cache)) in target_hiddens.iter().zip(caches.iter()).enumerate() {
            // The context projection keeps its single-row shape (B=1, S rows).
            contexts.push(match &batched_contexts {
                Some(parts) => parts[row].clone(),
                None => self
                    .hidden_norm
                    .forward_on(&self.fc.forward_on(target_hidden, target)?, target)?,
            });
            let context_after =
                cache.layers[0].len_after_append(target_hidden.shape().as_slice()[1]);
            masks.push(proposal_mask(
                self.config.is_causal,
                input_dims[1],
                context_after,
                self.config.sliding_window,
                hidden.dtype(),
                target,
            )?);
        }
        for (index, layer) in self.layers.iter().enumerate() {
            let mut layer_caches = caches
                .iter_mut()
                .map(|cache| &mut cache.layers[index])
                .collect::<Vec<_>>();
            hidden =
                layer.forward_ragged_on(&hidden, &contexts, &masks, &mut layer_caches, target)?;
        }
        hidden = self.norm.forward_on(&hidden, target)?;
        let proposal_hidden = mlx::ops::indexing::slice_strided_on(
            &hidden,
            &[0_i32, 1, 0][..],
            &[batch, input_dims[1], self.config.hidden_size][..],
            &[1_i32, 1, 1][..],
            target,
        )?;
        let (logits, vocab_ids) =
            draft_logits_on(target_model, &proposal_hidden, true, &[], false, target)?;
        let anchor = mlx::ops::indexing::slice_strided_on(
            input_ids,
            &[0_i32, 0][..],
            &[batch, 1][..],
            &[1_i32, 1][..],
            target,
        )?;
        let _native_walk = target_model
            .dflash2_draft_fast_paths()
            .then(super::selector::native_walk_scope);
        self.selector.select_greedy_on(
            &proposal_hidden,
            &logits,
            vocab_ids.as_ref(),
            &anchor,
            target,
        )
    }

    /// `before_readback` runs once the draft lattice is submitted and before
    /// the host reads it back (work queued there runs behind the draft).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_on<T: DFlash2Target>(
        &self,
        before_readback: &mut dyn FnMut() -> Result<()>,
        target_model: &T,
        input_ids: &Array,
        target_hidden: &Array,
        cache: &mut DFlash2DraftCache,
        tree: DFlash2TreeSpec,
        target: impl Into<StreamOrDevice>,
    ) -> Result<DFlash2DraftTree> {
        let target = target.into();
        let _m5_draft = self.m5_scope(false);
        // As greedy proposals: the anchor joins the request's draft vocabulary
        // before the projection when the target restricts it.
        if input_ids.shape().as_slice()[0] == 1 && target_model.dflash2_draft_vocab_enabled()? {
            let anchor = input_ids.to_vec::<u32>()?;
            cache.note_tokens(target_model, &anchor[..1])?;
        }
        let (proposal_hidden, logits, vocab_ids, anchor) = self.proposal_lattice_on(
            target_model,
            input_ids,
            target_hidden,
            cache,
            target,
            true,
            None,
            false,
        )?;
        self.selector.select_tree_on(
            before_readback,
            &proposal_hidden,
            &logits,
            vocab_ids.as_ref(),
            &anchor,
            tree.max_nodes,
            tree.children_per_node,
            target,
        )
    }

    /// Shape checks of a proposal input, before anything reads or changes the
    /// cache.
    fn validate_proposal(
        &self,
        input_ids: &Array,
        target_hidden: &Array,
        cache: &DFlash2DraftCache,
        tree: bool,
    ) -> Result<()> {
        let input_shape = input_ids.shape();
        let input_dims = input_shape.as_slice();
        let maximum = if tree && super::experimental_tree_profile() {
            16
        } else {
            self.config.dflash_config.block_size
        };
        if input_dims.len() != 2
            || input_dims[0] <= 0
            || input_dims[1] < 2
            || input_dims[1] > maximum
        {
            return Err(anyhow!(
                "DFlash2 proposal input must be [B,L] with B>0 and 2<=L<={}, got {input_dims:?}",
                maximum
            ));
        }
        let batch = input_dims[0];
        let hidden_shape = target_hidden.shape();
        let hidden_dims = hidden_shape.as_slice();
        let expected_context = self.config.hidden_size
            * i32::try_from(self.config.dflash_config.target_layer_ids.len())?;
        if hidden_dims.len() != 3
            || hidden_dims[0] != batch
            || hidden_dims[1] <= 0
            || hidden_dims[2] != expected_context
        {
            return Err(anyhow!(
                "DFlash2 target hidden must be [B,S,{expected_context}] with B={batch}, got {hidden_dims:?}"
            ));
        }
        if cache.layers.is_empty() || cache.layers.len() != self.layers.len() {
            return Err(anyhow!(
                "DFlash2 cache layer count {} != model layer count {}",
                cache.layers.len(),
                self.layers.len()
            ));
        }
        let processed = cache.layers[0].processed();
        if cache
            .layers
            .iter()
            .any(|layer| layer.processed() != processed)
        {
            return Err(anyhow!("DFlash2 draft cache layer offsets diverged"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn proposal_lattice_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        input_ids: &Array,
        target_hidden: &Array,
        cache: &mut DFlash2DraftCache,
        target: StreamOrDevice,
        tree: bool,
        kept: Option<&Array>,
        common: bool,
    ) -> Result<Lattice> {
        let mut lane = [LatticeLane {
            input_ids,
            target_hidden,
            kept,
            common,
            cache,
        }];
        self.proposal_lattices_on(target_model, &mut lane, target, tree)?
            .pop()
            .context("missing DFlash2 proposals")
    }

    /// The proposals of several requests, each with the arithmetic of its
    /// own draft: the device takes one layer of all of them at a time.
    fn proposal_lattices_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        lanes: &mut [LatticeLane<'_>],
        target: StreamOrDevice,
        tree: bool,
    ) -> Result<Vec<Lattice>> {
        let _drafter_fusion = crate::nn::dflash2_drafter_fusion::scope();
        // Hand the context projection and every layer to the GPU as soon as
        // it is built: drafting starts while the rest of its graph is encoded.
        let staged = target_model.dflash2_draft_fast_paths();
        if self.blocks_join(lanes) {
            return self.joined_lattices_on(target_model, lanes, target);
        }
        let mut hiddens = Vec::with_capacity(lanes.len());
        let mut contexts = Vec::with_capacity(lanes.len());
        let mut masks = Vec::with_capacity(lanes.len());
        for lane in lanes.iter() {
            self.validate_proposal(lane.input_ids, lane.target_hidden, lane.cache, tree)?;
            let _batch_stable_qmm =
                (lane.input_ids.shape_at(0) > 1).then(crate::nn::batch_stable_qmm::linear_scope);
            let hidden = target_model.dflash2_embed_on(lane.input_ids, target)?;
            let context = self
                .hidden_norm
                .forward_on(&self.fc.forward_on(lane.target_hidden, target)?, target)?;
            let added = lane.target_hidden.shape_at(1);
            let context_after = lane.cache.layers[0].len_after_append(added);
            let mask = proposal_mask(
                self.config.is_causal,
                lane.input_ids.shape_at(1),
                context_after,
                self.config.sliding_window,
                hidden.dtype(),
                target,
            )?;
            masks.push(match lane.kept {
                Some(kept) => hide_rejected_context(&mask, kept, context_after, added, target)?,
                None => mask,
            });
            hiddens.push(hidden);
            contexts.push(context);
        }
        if staged {
            mlx::transforms::async_eval(&contexts.iter().chain(&hiddens).collect::<Vec<_>>())?;
        }
        for (index, layer) in self.layers.iter().enumerate() {
            for (at, (lane, hidden)) in lanes.iter_mut().zip(&mut hiddens).enumerate() {
                let _batch_stable_qmm = (lane.input_ids.shape_at(0) > 1)
                    .then(crate::nn::batch_stable_qmm::linear_scope);
                *hidden = layer.forward_on(
                    hidden,
                    &contexts[at],
                    &masks[at],
                    &mut lane.cache.layers[index],
                    lane.kept,
                    target,
                )?;
            }
            if staged {
                mlx::transforms::async_eval(&hiddens.iter().collect::<Vec<_>>())?;
            }
        }
        lanes
            .iter()
            .zip(hiddens)
            .map(|(lane, hidden)| {
                let batch = lane.input_ids.shape_at(0);
                let _batch_stable_qmm = (batch > 1).then(crate::nn::batch_stable_qmm::linear_scope);
                let hidden = self.norm.forward_on(&hidden, target)?;
                let proposal_hidden = mlx::ops::indexing::slice_strided_on(
                    &hidden,
                    &[0_i32, 1, 0][..],
                    &[batch, lane.input_ids.shape_at(1), self.config.hidden_size][..],
                    &[1_i32, 1, 1][..],
                    target,
                )?;
                let extra = if batch == 1 {
                    lane.cache.extra_vocab.clone()
                } else {
                    Vec::new()
                };
                // Trees draft on the draft vocabulary too (when the target has one).
                let (logits, vocab_ids) = draft_logits_on(
                    target_model,
                    &proposal_hidden,
                    true,
                    &extra,
                    lane.common,
                    target,
                )?;
                let anchor = mlx::ops::indexing::slice_strided_on(
                    lane.input_ids,
                    &[0_i32, 0][..],
                    &[batch, 1][..],
                    &[1_i32, 1][..],
                    target,
                )?;
                Ok((proposal_hidden, logits, vocab_ids, anchor))
            })
            .collect()
    }

    /// Whether the window kernels take the lanes' blocks and contexts in one
    /// pass: up to four of each of at most eight rows.
    fn blocks_join(&self, lanes: &[LatticeLane<'_>]) -> bool {
        const ROWS: i32 = crate::nn::m5_window::ROWS;
        crate::nn::product_stable_qmm::window_armed()
            && self.config.is_causal
            && (2..=4).contains(&lanes.len())
            && lanes.iter().all(|lane| {
                lane.input_ids.shape() == lanes[0].input_ids.shape()
                    && lane.input_ids.shape_at(0) == 1
                    && lane.input_ids.shape_at(1) <= ROWS
                    && lane.target_hidden.shape_at(1) <= ROWS
                    && lane.cache.extra_vocab.is_empty()
            })
            && self.fc.window_tiles().is_some()
            && self
                .layers
                .iter()
                .flat_map(|layer| layer.projections())
                .all(|projection| projection.window_tiles().is_some())
    }

    /// [`Self::proposal_lattices_on`] with one pass over all blocks.
    fn joined_lattices_on<T: DFlash2Target>(
        &self,
        target_model: &T,
        lanes: &mut [LatticeLane<'_>],
        target: StreamOrDevice,
    ) -> Result<Vec<Lattice>> {
        let _rows = crate::nn::product_stable_qmm::proposals_scope();
        let join = |parts: &[&Array], axis| mlx::ops::shape::concatenate_on(parts, axis, target);
        for lane in lanes.iter() {
            self.validate_proposal(lane.input_ids, lane.target_hidden, lane.cache, false)?;
        }
        let ids: Vec<&Array> = lanes.iter().map(|lane| lane.input_ids).collect();
        let mut hidden = target_model.dflash2_embed_on(&join(&ids, 0)?, target)?;
        let context: Vec<&Array> = lanes.iter().map(|lane| lane.target_hidden).collect();
        let context = self
            .hidden_norm
            .forward_on(&self.fc.forward_on(&join(&context, 1)?, target)?, target)?;
        mlx::transforms::async_eval(&[&context, &hidden])?;
        let block = lanes[0].input_ids.shape_at(1);
        let masks = lanes
            .iter()
            .map(|lane| {
                let added = lane.target_hidden.shape_at(1);
                let after = lane.cache.layers[0].len_after_append(added);
                let mask = proposal_mask(
                    true,
                    block,
                    after,
                    self.config.sliding_window,
                    hidden.dtype(),
                    target,
                )?;
                match lane.kept {
                    Some(kept) => hide_rejected_context(&mask, kept, after, added, target),
                    None => Ok(mask),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        for (index, layer) in self.layers.iter().enumerate() {
            let mut of: Vec<_> = lanes
                .iter_mut()
                .zip(&masks)
                .map(|(lane, mask)| AttentionLane {
                    rows: lane.target_hidden.shape_at(1),
                    mask,
                    kept: lane.kept,
                    cache: &mut lane.cache.layers[index],
                })
                .collect();
            hidden = layer.forward_blocks_on(&hidden, &context, &mut of, target)?;
            mlx::transforms::async_eval(&[&hidden])?;
        }
        let hidden = self.norm.forward_on(&hidden, target)?;
        let cut = |x: &Array, from: [i32; 3], to: [i32; 3]| {
            mlx::ops::indexing::slice_on(x, from, to, target)
        };
        let width = self.config.hidden_size;
        let batch = i32::try_from(lanes.len())?;
        let proposals = cut(&hidden, [0, 1, 0], [batch, block, width])?;
        let own = |x: &Array, at: i32| cut(x, [at, 0, 0], [at + 1, block - 1, x.shape_at(2)]);
        // One product for every lane: over the whole vocabulary as soon as one
        // lane needs it, since a second pass would read the head again.
        let common = lanes.iter().all(|lane| lane.common);
        let rows = proposals.reshape_on((1, batch * (block - 1), width), target)?;
        let (logits, ids) = draft_logits_on(target_model, &rows, true, &[], common, target)?;
        let first = match (&ids, target_model.dflash2_common_vocab()) {
            (None, Some((first, _))) => i32::try_from(first)?.min(logits.shape_at(2)),
            _ => logits.shape_at(2),
        };
        let heads = (0..batch)
            .zip(lanes.iter())
            .map(|(at, lane)| {
                let from = at * (block - 1);
                let columns = if lane.common {
                    first
                } else {
                    logits.shape_at(2)
                };
                cut(&logits, [0, from, 0], [1, from + block - 1, columns])
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        (0..batch)
            .zip(lanes)
            .zip(heads)
            .map(|((at, lane), logits)| {
                let anchor = mlx::ops::indexing::slice_on(lane.input_ids, [0, 0], [1, 1], target)?;
                Ok((own(&proposals, at)?, logits, ids.clone(), anchor))
            })
            .collect()
    }
}

/// Proposal hidden states, their logits, the logits' token ids and the anchor.
type Lattice = (Array, Array, Option<Array>, Array);

/// One request's part of [`NativeDraft::proposal_lattices_on`].
struct LatticeLane<'a> {
    input_ids: &'a Array,
    target_hidden: &'a Array,
    kept: Option<&'a Array>,
    common: bool,
    cache: &'a mut DFlash2DraftCache,
}

/// One request's draft in [`DFlash2DraftModel::propose_rows_on`].
pub struct DFlash2DraftLane<'a> {
    /// The newest token, `[1, 1]`.
    pub anchor: Array,
    /// The target's features of the context the draft has not read.
    pub context: Array,
    /// How many of `context`'s rows count, where the device decides it.
    pub kept: Option<Array>,
    /// Whether to propose from the vocabulary's common tokens alone.
    pub common: bool,
    pub draw: Option<super::chain::Draw>,
    pub cache: &'a mut DFlash2DraftCache,
}

/// Draft logits of `proposal_hidden`: on the target's draft vocabulary when
/// `subset` and the target has one (with its token ids), else on the full
/// vocabulary.
fn draft_logits_on<T: DFlash2Target>(
    target_model: &T,
    proposal_hidden: &Array,
    subset: bool,
    extra: &[u32],
    common: bool,
    target: StreamOrDevice,
) -> Result<(Array, Option<Array>)> {
    let _row_stable = target_model
        .dflash2_draft_fast_paths()
        .then(crate::nn::rs4_qmm::scope);
    if subset {
        if let Some((logits, ids)) =
            target_model.dflash2_draft_vocab_project_on(proposal_hidden, extra, target)?
        {
            return Ok((logits, Some(ids)));
        }
    }
    let logits = if common {
        target_model.dflash2_project_common_on(proposal_hidden, target)?
    } else {
        target_model.dflash2_project_draft_on(proposal_hidden, target)?
    };
    Ok((logits, None))
}

pub(super) fn build_block_mask(
    query_len: i32,
    context_len: i32,
    sliding_window: i32,
    dtype: Dtype,
    target: StreamOrDevice,
) -> Result<Array> {
    proposal_mask(false, query_len, context_len, sliding_window, dtype, target)
}

fn proposal_mask(
    causal: bool,
    query_len: i32,
    context_len: i32,
    sliding_window: i32,
    dtype: Dtype,
    target: StreamOrDevice,
) -> Result<Array> {
    let key_len = context_len + query_len;
    let mut values = vec![0.0_f32; (query_len * key_len) as usize];
    for query in 0..query_len {
        if causal {
            let start = (query * key_len + context_len + query + 1) as usize;
            values[start..((query + 1) * key_len) as usize].fill(f32::NEG_INFINITY);
        }
        for key in 0..context_len {
            if context_len + query - key >= sliding_window {
                values[(query * key_len + key) as usize] = f32::NEG_INFINITY;
            }
        }
    }
    let mask: Array = (&values[..], &[1_i32, 1, query_len, key_len][..]).try_into()?;
    mlx::ops::cast::astype_on(&mask, dtype, target).map_err(Into::into)
}

/// `mask` with the context rows past the `kept` ones hidden. The context's
/// `rows` rows end at key `context_len`.
fn hide_rejected_context(
    mask: &Array,
    kept: &Array,
    context_len: i32,
    rows: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let total = *mask.shape().as_slice().last().expect("rank-4 mask");
    // Distance past the last context row that could stay; the proposals
    // after the context are never hidden.
    let order: Vec<i32> = (0..total)
        .map(|key| {
            if key < context_len {
                key - (context_len - rows)
            } else {
                -1
            }
        })
        .collect();
    let order = Array::try_from((order.as_slice(), [1, 1, 1, total]))?;
    let kept = kept.reshape_on([1, 1, 1, 1], target)?;
    let hidden = order.greater_equal(&kept)?;
    let never = Array::try_from((&[f32::NEG_INFINITY][..], ()))?.astype_on(mask.dtype(), target)?;
    Ok(mlx::ops::indexing::where_on(&hidden, &never, mask, target)?)
}

/// A draft checkpoint is either the original BF16 one, which `draft_bits`
/// may quantize at load, or already quantized, to affine 4 or 8 bits or as
/// packed 4-bit codes (`core::fractional_q4`), whose precision `draft_bits`
/// cannot change.
fn ensure_checkpoint_precision(loader: &Loader, draft_bits: Option<i32>) -> Result<()> {
    let Some(meta) = loader.quant_meta() else {
        return Ok(());
    };
    anyhow::ensure!(
        (meta.mode == crate::core::QuantMode::Affine
            && meta.group_size == super::DFLASH2_DRAFT_QUANT_GROUP_SIZE
            && matches!(meta.bits, 4 | 8))
            || packed_checkpoint(loader)?,
        "DFlash2 draft checkpoint quantization {meta:?} is not supported"
    );
    anyhow::ensure!(
        draft_bits.is_none_or(|bits| bits == meta.bits),
        "DFlash2 draft checkpoint is quantized to {} bits and cannot run at {}",
        meta.bits,
        draft_bits.unwrap_or_default()
    );
    Ok(())
}

/// Whether the checkpoint came in the packed `fractional_q4` format, whose
/// projections hold FP32 scales and biases over groups of 128.
fn packed_checkpoint(loader: &Loader) -> Result<bool> {
    crate::core::fractional_q4::declared(loader.config_raw_value())
}

fn validate_tensor_manifest(loader: &Loader, cfg: &DFlash2Config) -> Result<()> {
    let mut expected = BTreeMap::<String, Vec<i32>>::new();
    let h = cfg.hidden_size;
    let i = cfg.intermediate_size;
    let q = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let groups = h / cfg.dflash_config.conv_group_size;
    let kernel_projection = 2 * cfg.dflash_config.conv_kernel_size * groups;
    // `fc` consumes the concatenated target taps, not one vector per draft
    // layer.
    expected.insert("fc.weight".to_owned(), vec![h, cfg.context_width()?]);
    expected.insert("hidden_norm.weight".to_owned(), vec![h]);
    expected.insert("norm.weight".to_owned(), vec![h]);
    expected.insert(
        "candidate_selector.hidden_projection.weight".to_owned(),
        vec![cfg.dflash_config.selector_rank, h],
    );
    expected.insert(
        "candidate_selector.predecessor_codebook".to_owned(),
        vec![cfg.vocab_size, cfg.dflash_config.selector_rank],
    );
    expected.insert(
        "candidate_selector.successor_codebook".to_owned(),
        vec![cfg.vocab_size, cfg.dflash_config.selector_rank],
    );
    for layer in 0..cfg.num_hidden_layers {
        let prefix = format!("layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            expected.insert(format!("{prefix}.{norm}.weight"), vec![h]);
        }
        for (name, shape) in [
            ("q_proj", vec![q, h]),
            ("k_proj", vec![kv, h]),
            ("v_proj", vec![kv, h]),
            ("o_proj", vec![h, q]),
        ] {
            expected.insert(format!("{prefix}.self_attn.{name}.weight"), shape);
        }
        expected.insert(
            format!("{prefix}.self_attn.q_norm.weight"),
            vec![cfg.head_dim],
        );
        expected.insert(
            format!("{prefix}.self_attn.k_norm.weight"),
            vec![cfg.head_dim],
        );
        expected.insert(format!("{prefix}.mlp.gate_proj.weight"), vec![i, h]);
        expected.insert(format!("{prefix}.mlp.up_proj.weight"), vec![i, h]);
        expected.insert(format!("{prefix}.mlp.down_proj.weight"), vec![h, i]);
        for conv in ["attention_conv", "mlp_conv"] {
            expected.insert(
                format!("{prefix}.{conv}.base_kernel"),
                vec![2, cfg.dflash_config.conv_kernel_size, h],
            );
            expected.insert(
                format!("{prefix}.{conv}.kernel_projection.weight"),
                vec![kernel_projection, h],
            );
        }
    }

    // A quantized projection comes with its scales and biases; every other
    // tensor of a quantized checkpoint is as in the original.
    let mut dtypes = BTreeMap::new();
    let packed = packed_checkpoint(loader)?;
    if let Some(meta) = loader.quant_meta() {
        let quantized: Vec<String> = expected
            .keys()
            .filter_map(|key| key.strip_suffix(".weight"))
            .filter(|prefix| loader.contains(&format!("{prefix}.scales")))
            .map(str::to_owned)
            .collect();
        for prefix in quantized {
            let weight = format!("{prefix}.weight");
            let &[outputs, inputs] = expected[&weight].as_slice() else {
                return Err(anyhow!("DFlash2 tensor {weight} cannot be quantized"));
            };
            anyhow::ensure!(
                loader.quant_meta_for(&prefix) == Some(meta) && inputs % meta.group_size == 0,
                "DFlash2 draft projections have mixed precision at {prefix}"
            );
            dtypes.insert(weight.clone(), Dtype::Uint32);
            expected.insert(weight, vec![outputs, inputs * meta.bits / 32]);
            for part in ["scales", "biases"] {
                if packed {
                    dtypes.insert(format!("{prefix}.{part}"), Dtype::Float32);
                }
                expected.insert(
                    format!("{prefix}.{part}"),
                    vec![outputs, inputs / meta.group_size],
                );
            }
        }
    }
    let actual_keys = loader
        .keys()
        .map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    let expected_keys = expected
        .keys()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    if actual_keys != expected_keys {
        let missing = expected_keys.difference(&actual_keys).collect::<Vec<_>>();
        let unexpected = actual_keys.difference(&expected_keys).collect::<Vec<_>>();
        return Err(anyhow!(
            "DFlash2 tensor manifest mismatch: missing={missing:?} unexpected={unexpected:?}"
        ));
    }
    for (key, expected_shape) in expected {
        let tensor = loader.tensor(&key)?;
        let dtype = dtypes.get(&key).copied().unwrap_or(Dtype::Bfloat16);
        if tensor.dtype() != dtype {
            return Err(anyhow!(
                "DFlash2 tensor {key} must be {dtype:?}, got {:?}",
                tensor.dtype()
            ));
        }
        if tensor.shape().as_slice() != expected_shape.as_slice() {
            return Err(anyhow!(
                "DFlash2 tensor {key} shape mismatch: expected={expected_shape:?} actual={:?}",
                tensor.shape().as_slice()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::time::{Duration, Instant};

    fn median_duration(mut values: Vec<Duration>) -> Duration {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn measure_median(mut run: impl FnMut()) -> Duration {
        run();
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = Instant::now();
            run();
            samples.push(started.elapsed());
        }
        median_duration(samples)
    }

    fn repeat_batch(row: &Array, batch: i32) -> Array {
        let rows = std::iter::repeat_n(row, batch as usize).collect::<Vec<_>>();
        mlx::ops::shape::concatenate(&rows, 0).expect("repeat batch row")
    }

    fn slice_batch_row(array: &Array, row: i32) -> Array {
        let shape = array.shape();
        let dims = shape.as_slice();
        mlx::ops::indexing::slice_strided(
            array,
            &[row, 0_i32, 0][..],
            &[row + 1, dims[1], dims[2]][..],
            &[1_i32, 1, 1][..],
        )
        .expect("slice batch row")
    }

    fn assert_array_exact(reference: &Array, candidate: &Array, label: &str) {
        let reference = mlx::ops::cast::astype(reference, Dtype::Float32)
            .expect("cast reference")
            .to_vec::<f32>()
            .expect("read reference");
        let candidate = mlx::ops::cast::astype(candidate, Dtype::Float32)
            .expect("cast candidate")
            .to_vec::<f32>()
            .expect("read candidate");
        assert_eq!(reference, candidate, "{label}");
    }

    #[test]
    #[serial(mlx_metal)]
    fn qwen4_causal_draft_clips_both_window_edges() {
        let mask = proposal_mask(true, 3, 4, 4, Dtype::Float32, StreamOrDevice::default())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (i, v) in mask.into_iter().enumerate() {
            let (q, k) = (i / 7, i % 7);
            assert_eq!(
                v,
                if (q + 1..=q + 4).contains(&k) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn block_mask_preserves_noncausal_proposal_block_and_sliding_context() {
        let mask = build_block_mask(3, 4, 4, Dtype::Float32, StreamOrDevice::default())
            .expect("mask")
            .to_vec::<f32>()
            .expect("materialize");
        let row = |query: usize| &mask[query * 7..query * 7 + 7];
        assert_eq!(row(0), &[f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            row(1),
            &[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0
            ]
        );
        assert_eq!(
            row(2),
            &[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
                0.0
            ]
        );
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_b2_b4_kernel_spike_is_row_exact_and_reports_timings() {
        use crate::core::model_input::build_position_ids;
        use crate::core::Loader;
        use crate::models::dflash2::{DFlash2Target, DFlash2TargetForwardMode, DFlash2VerifyPlan};
        use crate::models::Qwen35Model;

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = NativeDraft::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load 4-bit runtime DFlash2 draft");

        let batch = 2_i32;
        let block = draft.config().dflash_config.block_size;
        let mask_token = draft.config().dflash_config.mask_token_id;
        let block_values = std::iter::once(100_u32)
            .chain(std::iter::repeat_n(mask_token, (block - 1) as usize))
            .collect::<Vec<_>>();
        let block_b1: Array = (&block_values[..], &[1_i32, block][..])
            .try_into()
            .expect("B1 proposal block");
        let block_b2 = repeat_batch(&block_b1, batch);
        let batch_b4 = 4_i32;
        let block_b4 = repeat_batch(&block_b1, batch_b4);
        let expected_context = draft.config().hidden_size
            * i32::try_from(draft.config().dflash_config.target_layer_ids.len())
                .expect("target layer count");
        let context_b1 = Array::zeros((1_i32, block, expected_context), target.hidden_dtype())
            .expect("B1 target context");
        let context_b2 = repeat_batch(&context_b1, batch);
        let context_b4 = repeat_batch(&context_b1, batch_b4);

        let run_draft_b1_pair = || {
            let mut first_cache = draft.make_cache(0).expect("first B1 draft cache");
            let first = draft
                .propose_greedy_on(
                    &target,
                    &block_b1,
                    &context_b1,
                    &mut first_cache,
                    StreamOrDevice::default(),
                )
                .expect("first B1 proposal");
            mlx::transforms::eval(&[&first]).expect("evaluate first B1 proposal");
            let mut second_cache = draft.make_cache(0).expect("second B1 draft cache");
            let second = draft
                .propose_greedy_on(
                    &target,
                    &block_b1,
                    &context_b1,
                    &mut second_cache,
                    StreamOrDevice::default(),
                )
                .expect("second B1 proposal");
            mlx::transforms::eval(&[&second]).expect("evaluate second B1 proposal");
            (first, second)
        };
        let run_draft_b2 = || {
            let first_cache = draft.make_cache(0).expect("first B2 draft cache row");
            let second_cache = draft.make_cache(0).expect("second B2 draft cache row");
            let mut cache = DFlash2DraftCache::stack_rows_on(
                &[&first_cache, &second_cache],
                StreamOrDevice::default(),
            )
            .expect("stack B2 draft cache rows");
            let output = draft
                .propose_greedy_on(
                    &target,
                    &block_b2,
                    &context_b2,
                    &mut cache,
                    StreamOrDevice::default(),
                )
                .expect("B2 proposal");
            mlx::transforms::eval(&[&output]).expect("evaluate B2 proposal");
            output
        };
        let run_draft_b4 = || {
            let cache_rows = (0..batch_b4)
                .map(|_| draft.make_cache(0).expect("B4 draft cache row"))
                .collect::<Vec<_>>();
            let cache_refs = cache_rows.iter().collect::<Vec<_>>();
            let mut cache =
                DFlash2DraftCache::stack_rows_on(&cache_refs, StreamOrDevice::default())
                    .expect("stack B4 draft cache rows");
            let output = draft
                .propose_greedy_on(
                    &target,
                    &block_b4,
                    &context_b4,
                    &mut cache,
                    StreamOrDevice::default(),
                )
                .expect("B4 proposal");
            mlx::transforms::eval(&[&output]).expect("evaluate B4 proposal");
            output
        };
        let (draft_reference, _) = run_draft_b1_pair();
        let draft_b2 = run_draft_b2();
        let proposal_len = (block - 1) as usize;
        assert_eq!(
            draft_reference.to_vec::<u32>().expect("B1 draft tokens"),
            draft_b2.to_vec::<u32>().expect("B2 draft tokens")[..proposal_len]
        );
        assert_eq!(
            draft_reference.to_vec::<u32>().expect("B1 draft tokens"),
            draft_b2.to_vec::<u32>().expect("B2 draft tokens")[proposal_len..]
        );

        let verify_values = [101_u32, 102, 103, 104];
        let verify_b1: Array = (&verify_values[..], &[1_i32, 4_i32][..])
            .try_into()
            .expect("B1 verify input");
        let verify_b2 = repeat_batch(&verify_b1, batch);
        let positions_b1 = build_position_ids(0, 4).expect("B1 verify positions");
        let positions_b2 = mlx::ops::shape::broadcast_to(&positions_b1, &[3_i32, batch, 4_i32][..])
            .expect("B2 verify positions");
        let target_layers = &draft.config().dflash_config.target_layer_ids;

        // Certify every production lane width advertised by the loaded target.
        // Q8 is expected for affine4; affine8 intentionally stops at Q4.
        let capabilities = target.dflash2_verify_capabilities();
        let verify_seed = [101_u32, 102, 103, 104, 105, 106, 107, 108];
        for verify_width in [2_usize, 4, 8] {
            if DFlash2VerifyPlan::build(&capabilities, batch_b4 as usize, verify_width - 1).is_err()
            {
                continue;
            }
            let verify_b1: Array = (
                &verify_seed[..verify_width],
                &[1_i32, verify_width as i32][..],
            )
                .try_into()
                .expect("B1 lane verify input");
            let verify_bn = repeat_batch(&verify_b1, batch_b4);
            let positions_b1 =
                build_position_ids(0, verify_width as i32).expect("B1 lane verify positions");
            let positions_bn = mlx::ops::shape::broadcast_to(
                &positions_b1,
                &[3_i32, batch_b4, verify_width as i32][..],
            )
            .expect("BN lane verify positions");
            for mode in [
                DFlash2TargetForwardMode::GreedyVerify,
                DFlash2TargetForwardMode::SampledVerify,
            ] {
                let reference = target
                    .dflash2_forward_target_on(
                        &verify_b1,
                        &positions_b1,
                        None,
                        target_layers,
                        mode,
                        StreamOrDevice::default(),
                    )
                    .expect("B1 lane target verify");
                let candidate = target
                    .dflash2_forward_target_on(
                        &verify_bn,
                        &positions_bn,
                        None,
                        target_layers,
                        mode,
                        StreamOrDevice::default(),
                    )
                    .expect("BN lane target verify");
                let reference_logits = target
                    .dflash2_project_hidden_on(&reference.hidden, StreamOrDevice::default())
                    .expect("B1 lane projection");
                let candidate_logits = target
                    .dflash2_project_hidden_on(&candidate.hidden, StreamOrDevice::default())
                    .expect("BN lane projection");
                mlx::transforms::eval(&[
                    &reference.hidden,
                    &reference.context_hidden,
                    &reference_logits,
                    &candidate.hidden,
                    &candidate.context_hidden,
                    &candidate_logits,
                ])
                .expect("evaluate lane certification");
                for row in 0..batch_b4 {
                    let label = format!("{mode:?} B{batch_b4}/Q{verify_width} row {row}");
                    assert_array_exact(
                        &reference.hidden,
                        &slice_batch_row(&candidate.hidden, row),
                        &format!("{label} hidden"),
                    );
                    assert_array_exact(
                        &reference.context_hidden,
                        &slice_batch_row(&candidate.context_hidden, row),
                        &format!("{label} context"),
                    );
                    assert_array_exact(
                        &reference_logits,
                        &slice_batch_row(&candidate_logits, row),
                        &format!("{label} logits"),
                    );
                }
            }
        }

        let run_target_b1_pair = |mode| {
            let first = target
                .dflash2_forward_target_on(
                    &verify_b1,
                    &positions_b1,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .and_then(|output| {
                    target.dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())
                })
                .expect("first B1 target verify");
            mlx::transforms::eval(&[&first]).expect("evaluate first B1 target verify");
            let second = target
                .dflash2_forward_target_on(
                    &verify_b1,
                    &positions_b1,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .and_then(|output| {
                    target.dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())
                })
                .expect("second B1 target verify");
            mlx::transforms::eval(&[&second]).expect("evaluate second B1 target verify");
            (first, second)
        };
        let run_target_b2 = |mode| {
            let output = target
                .dflash2_forward_target_on(
                    &verify_b2,
                    &positions_b2,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .and_then(|output| {
                    target.dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())
                })
                .expect("B2 target verify");
            mlx::transforms::eval(&[&output]).expect("evaluate B2 target verify");
            output
        };

        for mode in [
            DFlash2TargetForwardMode::GreedyVerify,
            DFlash2TargetForwardMode::SampledVerify,
        ] {
            let (reference, _) = run_target_b1_pair(mode);
            let candidate = run_target_b2(mode);
            for row in 0..batch {
                assert_array_exact(
                    &reference,
                    &slice_batch_row(&candidate, row),
                    &format!("{mode:?} B2 row {row} diverged from B1"),
                );
            }
        }

        let verify_b4 = repeat_batch(&verify_b1, batch_b4);
        let positions_b4 =
            mlx::ops::shape::broadcast_to(&positions_b1, &[3_i32, batch_b4, 4_i32][..])
                .expect("B4 verify positions");
        for mode in [
            DFlash2TargetForwardMode::GreedyVerify,
            DFlash2TargetForwardMode::SampledVerify,
        ] {
            let reference = target
                .dflash2_forward_target_on(
                    &verify_b1,
                    &positions_b1,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .expect("B1 target verify reference");
            let candidate = target
                .dflash2_forward_target_on(
                    &verify_b4,
                    &positions_b4,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .expect("B4 target verify");
            let reference_logits = target
                .dflash2_project_hidden_on(&reference.hidden, StreamOrDevice::default())
                .expect("B1 target projection");
            let candidate_logits = target
                .dflash2_project_hidden_on(&candidate.hidden, StreamOrDevice::default())
                .expect("B4 target projection");
            mlx::transforms::eval(&[
                &reference.hidden,
                &reference.context_hidden,
                &reference_logits,
                &candidate.hidden,
                &candidate.context_hidden,
                &candidate_logits,
            ])
            .expect("evaluate B1/B4 target verify");
            for row in 0..batch_b4 {
                assert_array_exact(
                    &reference.hidden,
                    &slice_batch_row(&candidate.hidden, row),
                    &format!("{mode:?} B4 row {row} hidden diverged from B1"),
                );
                assert_array_exact(
                    &reference.context_hidden,
                    &slice_batch_row(&candidate.context_hidden, row),
                    &format!("{mode:?} B4 row {row} context diverged from B1"),
                );
                assert_array_exact(
                    &reference_logits,
                    &slice_batch_row(&candidate_logits, row),
                    &format!("{mode:?} B4 row {row} logits diverged from B1"),
                );
            }
        }
        let run_target_b4 = |mode| {
            let output = target
                .dflash2_forward_target_on(
                    &verify_b4,
                    &positions_b4,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .and_then(|output| {
                    target.dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())
                })
                .expect("B4 target verify");
            mlx::transforms::eval(&[&output]).expect("evaluate B4 target verify");
            output
        };
        let run_target_forward_b1_pair = |mode| {
            let first = target
                .dflash2_forward_target_on(
                    &verify_b1,
                    &positions_b1,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .expect("first B1 target forward");
            mlx::transforms::eval(&[&first.hidden, &first.context_hidden])
                .expect("evaluate first B1 target forward");
            let second = target
                .dflash2_forward_target_on(
                    &verify_b1,
                    &positions_b1,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .expect("second B1 target forward");
            mlx::transforms::eval(&[&second.hidden, &second.context_hidden])
                .expect("evaluate second B1 target forward");
            (first, second)
        };
        let run_target_forward_b4 = |mode| {
            let output = target
                .dflash2_forward_target_on(
                    &verify_b4,
                    &positions_b4,
                    None,
                    target_layers,
                    mode,
                    StreamOrDevice::default(),
                )
                .expect("B4 target forward");
            mlx::transforms::eval(&[&output.hidden, &output.context_hidden])
                .expect("evaluate B4 target forward");
            output
        };
        let projection_hidden_b1 =
            run_target_forward_b1_pair(DFlash2TargetForwardMode::GreedyVerify).0;
        let projection_hidden_b4 = run_target_forward_b4(DFlash2TargetForwardMode::GreedyVerify);
        let run_projection_b1_pair = || {
            let first = target
                .dflash2_project_hidden_on(&projection_hidden_b1.hidden, StreamOrDevice::default())
                .expect("first B1 target projection");
            mlx::transforms::eval(&[&first]).expect("evaluate first B1 target projection");
            let second = target
                .dflash2_project_hidden_on(&projection_hidden_b1.hidden, StreamOrDevice::default())
                .expect("second B1 target projection");
            mlx::transforms::eval(&[&second]).expect("evaluate second B1 target projection");
        };
        let run_projection_b4 = || {
            let output = target
                .dflash2_project_hidden_on(&projection_hidden_b4.hidden, StreamOrDevice::default())
                .expect("B4 target projection");
            mlx::transforms::eval(&[&output]).expect("evaluate B4 target projection");
        };

        let draft_b1 = measure_median(|| {
            let _ = run_draft_b1_pair();
        });
        let draft_b2 = measure_median(|| {
            let _ = run_draft_b2();
        });
        let draft_b4 = measure_median(|| {
            let _ = run_draft_b4();
        });
        let target_greedy_b1 = measure_median(|| {
            let _ = run_target_b1_pair(DFlash2TargetForwardMode::GreedyVerify);
        });
        let target_greedy_b2 = measure_median(|| {
            let _ = run_target_b2(DFlash2TargetForwardMode::GreedyVerify);
        });
        let target_greedy_b4 = measure_median(|| {
            let _ = run_target_b4(DFlash2TargetForwardMode::GreedyVerify);
        });
        let target_sampled_b1 = measure_median(|| {
            let _ = run_target_b1_pair(DFlash2TargetForwardMode::SampledVerify);
        });
        let target_sampled_b2 = measure_median(|| {
            let _ = run_target_b2(DFlash2TargetForwardMode::SampledVerify);
        });
        let target_sampled_b4 = measure_median(|| {
            let _ = run_target_b4(DFlash2TargetForwardMode::SampledVerify);
        });
        let target_forward_greedy_b1 = measure_median(|| {
            let _ = run_target_forward_b1_pair(DFlash2TargetForwardMode::GreedyVerify);
        });
        let target_forward_greedy_b4 = measure_median(|| {
            let _ = run_target_forward_b4(DFlash2TargetForwardMode::GreedyVerify);
        });
        let projection_b1 = measure_median(run_projection_b1_pair);
        let projection_b4 = measure_median(run_projection_b4);
        let speedup =
            |serial: Duration, batched: Duration| serial.as_secs_f64() / batched.as_secs_f64();
        let b4_serial = |b1_pair: Duration| b1_pair.saturating_mul(2);
        eprintln!(
            "dflash2_b2_b4_spike draft_serial_b1_pair_us={} draft_b2_us={} draft_b2_speedup={:.3} draft_b4_us={} draft_b4_speedup={:.3} target_greedy_serial_b1_pair_us={} target_greedy_b2_us={} target_greedy_b2_speedup={:.3} target_greedy_b4_us={} target_greedy_b4_speedup={:.3} target_sampled_serial_b1_pair_us={} target_sampled_b2_us={} target_sampled_b2_speedup={:.3} target_sampled_b4_us={} target_sampled_b4_speedup={:.3} target_forward_greedy_serial_b1_pair_us={} target_forward_greedy_b4_us={} target_forward_greedy_b4_speedup={:.3} projection_serial_b1_pair_us={} projection_b4_us={} projection_b4_speedup={:.3}",
            draft_b1.as_micros(),
            draft_b2.as_micros(),
            speedup(draft_b1, draft_b2),
            draft_b4.as_micros(),
            speedup(b4_serial(draft_b1), draft_b4),
            target_greedy_b1.as_micros(),
            target_greedy_b2.as_micros(),
            speedup(target_greedy_b1, target_greedy_b2),
            target_greedy_b4.as_micros(),
            speedup(b4_serial(target_greedy_b1), target_greedy_b4),
            target_sampled_b1.as_micros(),
            target_sampled_b2.as_micros(),
            speedup(target_sampled_b1, target_sampled_b2),
            target_sampled_b4.as_micros(),
            speedup(b4_serial(target_sampled_b1), target_sampled_b4),
            target_forward_greedy_b1.as_micros(),
            target_forward_greedy_b4.as_micros(),
            speedup(
                b4_serial(target_forward_greedy_b1),
                target_forward_greedy_b4,
            ),
            projection_b1.as_micros(),
            projection_b4.as_micros(),
            speedup(b4_serial(projection_b1), projection_b4),
        );
    }
}
