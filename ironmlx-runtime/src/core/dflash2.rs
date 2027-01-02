//! Standalone DFlash2 greedy and exact sampled generation path.
//!
//! This module deliberately does not share the MTP scheduler or MTP stream
//! state machine. The only shared piece is model-agnostic token resolution.

use std::collections::VecDeque;
use std::rc::Rc;
#[cfg(feature = "tools")]
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{anyhow, Context};
use mlx::{Array, StreamOrDevice};
use serde::Serialize;
use thiserror::Error;

use crate::core::chat_prefix::ChatTurnBoundary;
use crate::core::dflash2_budget::{
    DFlash2BudgetPolicyKind, DFlash2DraftBudgetPolicy, DFlash2PolicyDomain, DFlash2WindowRole,
    DSparkWindowPolicy, PathWidthPolicy, SharedWidthPolicy,
};
use crate::core::generation_types::{GenerateEvent, GenerateRequest};
use crate::core::speculative::{
    resolve_exact_deterministic_target_logits, resolve_exact_deterministic_target_tokens,
    sample_logits_positions, ExactSamplingCounters, MtpDraftPolicyWindow,
};
use crate::core::vl_prefix::PrefixFingerprint;
use crate::Result;
use ironmlx_lm::core::cache::layer::LayerCacheSnapshot;
use ironmlx_lm::core::cache::prefix_payload::{PagedPrefixEntry, PrefixLayerPayload};
use ironmlx_lm::core::model_input::build_position_ids;
use ironmlx_lm::core::model_input::{
    build_position_ids_vl, count_image_pad, extend_vl_chunk_end_for_image_pad, slice_pos_ids_axis2,
    slice_vision_embeds_rows, vl_rope_delta,
};
use ironmlx_lm::core::speculative_ops::{resolve_speculative_tokens, SpeculativeResolution};
use ironmlx_lm::models::dflash2::{chain, DFlash2DraftLane, DFlash2VerifyStart, DFlash2WindowLane};
use {
    ironmlx_core::sampler::prepare_target_tokens_with_uniforms_batch,
    ironmlx_core::sampler::sample_position_keyed_v1_batch, ironmlx_core::sampler::CompactTopKRows,
    ironmlx_core::sampler::PreparedTargetTokenSampling, ironmlx_core::sampler::TokenDraws,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlash2P2Options {
    /// Zero keeps the stable linear proposal path. Values 1..=15 enable the
    /// bounded best-first tree for B1 execution.
    pub tree_max_nodes: usize,
    /// Opt into versioned position-keyed sampling. Stateful exact sampling
    /// remains the default and is not silently changed.
    pub position_keyed_sampling: bool,
}

impl DFlash2P2Options {
    pub fn validate(self) -> Result<Self> {
        anyhow::ensure!(
            self.tree_max_nodes <= ironmlx_lm::models::dflash2::DFlash2DraftTree::MAX_NODES,
            "DFlash2 tree_max_nodes must be in [0, {}]",
            ironmlx_lm::models::dflash2::DFlash2DraftTree::MAX_NODES
        );
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DFlash2ExecutionOptions {
    pub(crate) block_size: usize,
    pub(crate) p2: DFlash2P2Options,
}
#[cfg(test)]
use super::dflash2_prefix_store::DFlash2DiskSnapshot;
use super::dflash2_prefix_store::{
    restore_planned, DFlash2DiskEntry, DFlash2DiskLayer, DFlash2DiskRange, DFlash2DiskRestored,
    DFlash2DiskSave, DFlash2Kv,
};
use super::dflash2_prefix_writer::DFlash2PrefixWriter;
use {
    ironmlx_lm::core::cache::layer::prefix_entry_for_row,
    ironmlx_lm::core::cache::layer::restore_prefix_entry_for_row,
    ironmlx_lm::core::cache::layer::LayerCache,
};
use {
    ironmlx_lm::core::constrained::apply_speculative_token_masks,
    ironmlx_lm::core::constrained::apply_token_mask,
    ironmlx_lm::core::constrained::ConstraintSession,
};
use {ironmlx_lm::core::tokenizer::DecodeStream, ironmlx_lm::core::tokenizer::Tokenizer};
use {
    ironmlx_lm::models::dflash2::DFlash2DraftCache, ironmlx_lm::models::dflash2::DFlash2DraftModel,
    ironmlx_lm::models::dflash2::DFlash2DraftTree, ironmlx_lm::models::dflash2::DFlash2Target,
    ironmlx_lm::models::dflash2::DFlash2TargetForwardMode,
    ironmlx_lm::models::dflash2::DFlash2VerifyCapabilities,
    ironmlx_lm::models::dflash2::DFlash2VerifyPlan,
    ironmlx_lm::models::dflash2::DFlash2VerifyShape,
};

#[cfg(feature = "tools")]
static BATCHED_Q16_QUALIFICATION_ENABLED: AtomicBool = AtomicBool::new(false);

/// Widest DFlash2 proposal block promoted for automatic production use.
/// Wider lanes remain an explicit opt-in until they pass the promotion gate.
pub const DEFAULT_DFLASH2_BLOCK_SIZE_CAP: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2BlockSizeResolution {
    pub checkpoint_block_size: usize,
    pub block_size: usize,
    pub explicit: bool,
}

/// Resolve the runtime proposal width from an optional operator override and
/// the draft checkpoint capability. Automatic selection never promotes a lane
/// wider than `automatic_cap`, the widest block qualified for the target
/// ([`DEFAULT_DFLASH2_BLOCK_SIZE_CAP`] for most); an explicit block may be as
/// wide as the checkpoint supports.
pub fn resolve_dflash2_block_size(
    requested: Option<usize>,
    checkpoint_block_size: usize,
    automatic_cap: usize,
) -> Result<DFlash2BlockSizeResolution> {
    anyhow::ensure!(
        checkpoint_block_size >= 2,
        "DFlash2 checkpoint block_size must be at least 2, got {checkpoint_block_size}"
    );
    let block_size = if let Some(requested) = requested {
        anyhow::ensure!(
            (2..=16).contains(&requested),
            "DFlash2 runtime block_size {requested} must be in [2, 16]"
        );
        anyhow::ensure!(
            requested <= checkpoint_block_size,
            "DFlash2 runtime block_size {requested} exceeds checkpoint block_size {checkpoint_block_size}"
        );
        requested
    } else {
        checkpoint_block_size.min(automatic_cap)
    };
    Ok(DFlash2BlockSizeResolution {
        checkpoint_block_size,
        block_size,
        explicit: requested.is_some(),
    })
}

/// Process-local capability guard used only by qualification binaries.
///
/// Production builds do not expose this type because they do not enable the
/// `tools` feature. The single-owner guard also prevents unrelated engines in
/// one qualification process from silently inheriting the experimental lane.
#[cfg(feature = "tools")]
#[must_use = "the guard must be retained for the qualification engine lifetime"]
pub struct BatchedQ16QualificationGuard;

#[cfg(feature = "tools")]
impl Drop for BatchedQ16QualificationGuard {
    fn drop(&mut self) {
        BATCHED_Q16_QUALIFICATION_ENABLED.store(false, Ordering::Release);
    }
}

#[cfg(feature = "tools")]
pub fn enable_batched_q16_qualification() -> Result<BatchedQ16QualificationGuard> {
    BATCHED_Q16_QUALIFICATION_ENABLED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .map_err(|_| anyhow!("DFlash2 B2/B4 Q16 qualification is already active"))?;
    Ok(BatchedQ16QualificationGuard)
}

fn batched_q16_qualification_enabled() -> bool {
    #[cfg(feature = "tools")]
    {
        BATCHED_Q16_QUALIFICATION_ENABLED.load(Ordering::Acquire)
    }
    #[cfg(not(feature = "tools"))]
    {
        false
    }
}

fn qualification_verify_capabilities(
    capabilities: DFlash2VerifyCapabilities,
) -> Result<DFlash2VerifyCapabilities> {
    extend_batched_q16_qualification_capabilities(capabilities, batched_q16_qualification_enabled())
}

fn extend_batched_q16_qualification_capabilities(
    mut capabilities: DFlash2VerifyCapabilities,
    enabled: bool,
) -> Result<DFlash2VerifyCapabilities> {
    if !enabled {
        return Ok(capabilities);
    }
    let lane_pack = capabilities
        .lane_kernel_pack
        .as_ref()
        .ok_or_else(|| anyhow!("DFlash2 B2/B4 Q16 qualification requires a lane kernel pack"))?;
    anyhow::ensure!(
        capabilities.profile == "qwen35-affine4" && lane_pack.quant_bits == 4,
        "DFlash2 B2/B4 Q16 qualification requires the Qwen3.8 affine-4 profile"
    );
    for batch_width in 2..=4 {
        for verify_width in 9..=16 {
            if lane_pack.supports(batch_width, verify_width) {
                let shape = DFlash2VerifyShape {
                    batch_width,
                    verify_width,
                };
                if !capabilities.supported_shapes.contains(&shape) {
                    capabilities.supported_shapes.push(shape);
                }
            }
        }
    }
    Ok(capabilities)
}

/// One contiguous run of target K/V, shared by every artifact that covers it.
///
/// The arrays are compact copies: an artifact never keeps a view into a
/// request's K/V buffer, which is allocated for the prompt plus its whole
/// output and would stay resident for as long as the view does.
#[derive(Debug)]
struct DFlash2KvSegment {
    /// K/V per full-attention layer (dense or 8-bit), or per sliding-window
    /// layer (dense).
    layers: Vec<DFlash2Kv>,
    tokens: i32,
    bytes: usize,
}

/// The leading `tokens` positions of a shared segment.
#[derive(Debug, Clone)]
struct DFlash2KvSegmentRef {
    segment: Rc<DFlash2KvSegment>,
    tokens: i32,
}

/// A compact run of consecutive target context positions, shared by every
/// artifact whose retained context tail overlaps it.
#[derive(Debug)]
struct DFlash2ContextChunk {
    /// `[1, tokens, hidden]`.
    hidden: Array,
    tokens: i32,
    bytes: usize,
}

/// Positions `start..stop` of a shared context chunk.
#[derive(Debug, Clone)]
struct DFlash2ContextRef {
    chunk: Rc<DFlash2ContextChunk>,
    start: i32,
    stop: i32,
}

/// The trailing `tokens` positions of `context`, or `None` when it is shorter.
fn context_suffix(context: &[DFlash2ContextRef], tokens: i32) -> Option<Vec<DFlash2ContextRef>> {
    let mut missing = tokens;
    let mut suffix = Vec::new();
    for part in context.iter().rev() {
        if missing <= 0 {
            break;
        }
        let taken = (part.stop - part.start).min(missing);
        suffix.push(DFlash2ContextRef {
            chunk: Rc::clone(&part.chunk),
            start: part.stop - taken,
            stop: part.stop,
        });
        missing -= taken;
    }
    suffix.reverse();
    (missing == 0).then_some(suffix)
}

/// Positions `start..stop` of a shared K/V chunk of the sliding-window
/// layers: `[1, heads, tokens, dim]` K and V per such layer.
#[derive(Debug, Clone)]
struct DFlash2WindowRef {
    chunk: Rc<DFlash2KvSegment>,
    start: i32,
    stop: i32,
}

/// The trailing `tokens` positions of `window`, or `None` when it is shorter.
fn window_suffix(window: &[DFlash2WindowRef], tokens: i32) -> Option<Vec<DFlash2WindowRef>> {
    let mut missing = tokens;
    let mut suffix = Vec::new();
    for part in window.iter().rev() {
        if missing <= 0 {
            break;
        }
        let taken = (part.stop - part.start).min(missing);
        suffix.push(DFlash2WindowRef {
            chunk: Rc::clone(&part.chunk),
            start: part.stop - taken,
            stop: part.stop,
        });
        missing -= taken;
    }
    suffix.reverse();
    (missing == 0).then_some(suffix)
}

#[derive(Debug, Clone)]
enum DFlash2ArtifactLayer {
    /// A full-attention layer; its K/V is the artifact's segment chain.
    Dense,
    /// A sliding-window layer: only the K/V its window reaches at the
    /// artifact's position, held in the artifact's window chain.
    Window,
    /// Fixed-size per-artifact state (GatedDelta conv and recurrent state).
    State(PrefixLayerPayload),
}

/// What a saved position is to its conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DFlash2PrefixRole {
    /// A position later prompts continue from: a chat turn boundary, or a
    /// prefill chunk boundary of a prompt without one.
    Boundary,
    /// A whole prompt. A follow-up shares its first `reusable_len` tokens (a
    /// chat prompt without its generation suffix), so any longer prompt with
    /// that prefix supersedes it.
    Prompt { reusable_len: usize },
}

#[derive(Debug, Clone)]
struct DFlash2PrefixArtifact {
    id: u64,
    token_ids: Vec<u32>,
    fingerprint: String,
    role: DFlash2PrefixRole,
    layers: Vec<DFlash2ArtifactLayer>,
    /// Consecutive K/V segments covering `[0, cached_len)`.
    kv: Vec<DFlash2KvSegmentRef>,
    /// Consecutive chunks of the sliding-window layers' K/V covering the
    /// positions their windows reach, which end at `cached_len`. Empty when
    /// no layer is windowed.
    window: Vec<DFlash2WindowRef>,
    /// Consecutive context chunks covering the retained tail, which ends at
    /// `cached_len`.
    context: Vec<DFlash2ContextRef>,
    last_hidden: Array,
    cached_len: i32,
    /// Bytes only this artifact holds (state, final hidden, token ids).
    own_bytes: usize,
    generation: u64,
}

impl DFlash2PrefixArtifact {
    /// The retained `[1, S, hidden]` target context ending at `cached_len`.
    fn context_tail(&self) -> Result<Array> {
        let mut parts = Vec::with_capacity(self.context.len());
        for part in &self.context {
            if part.start == 0 && part.stop == part.chunk.tokens {
                parts.push(part.chunk.hidden.clone());
            } else {
                parts.push(slice_context_range(
                    &part.chunk.hidden,
                    part.start,
                    part.stop,
                )?);
            }
        }
        match parts.as_slice() {
            [] => Err(anyhow!("DFlash2 prefix artifact has no target context")),
            [only] => Ok(only.clone()),
            _ => Ok(mlx::ops::shape::concatenate(
                &parts.iter().collect::<Vec<_>>(),
                1,
            )?),
        }
    }

    fn dense_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| matches!(layer, DFlash2ArtifactLayer::Dense))
            .count()
    }

    fn window_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| matches!(layer, DFlash2ArtifactLayer::Window))
            .count()
    }

    /// K and V of sliding-window layer `window_index`, one pair per chunk.
    fn window_segments(&self, window_index: usize) -> Result<Vec<(Array, Array)>> {
        let mut segments = Vec::with_capacity(self.window.len());
        for part in &self.window {
            let Some(DFlash2Kv::Dense(k, v)) = part.chunk.layers.get(window_index) else {
                anyhow::bail!("DFlash2 prefix window chunk lacks dense layer {window_index}");
            };
            if part.start == 0 && part.stop == part.chunk.tokens {
                segments.push((k.clone(), v.clone()));
            } else {
                segments.push((
                    slice_sequence_range(k, part.start, part.stop)?,
                    slice_sequence_range(v, part.start, part.stop)?,
                ));
            }
        }
        Ok(segments)
    }

    /// K/V of full-attention layer `dense_index`, one part per segment.
    fn dense_segments(&self, dense_index: usize) -> Result<Vec<DFlash2Kv>> {
        let mut segments = Vec::with_capacity(self.kv.len());
        for part in &self.kv {
            let layer =
                part.segment.layers.get(dense_index).ok_or_else(|| {
                    anyhow!("DFlash2 prefix segment lacks dense layer {dense_index}")
                })?;
            if part.tokens == part.segment.tokens {
                segments.push(layer.clone());
            } else {
                segments.push(layer.slice(0, part.tokens)?);
            }
        }
        Ok(segments)
    }

    /// Write this artifact's state into row 0 of a fresh target cache.
    fn restore_into(&self, target_cache: &mut [LayerCache]) -> Result<()> {
        anyhow::ensure!(
            target_cache.len() == self.layers.len(),
            "DFlash2 prefix artifact has {} layers, target cache has {}",
            self.layers.len(),
            target_cache.len()
        );
        let mut dense_index = 0_usize;
        let mut window_index = 0_usize;
        for (index, (cache, layer)) in target_cache.iter_mut().zip(&self.layers).enumerate() {
            match layer {
                DFlash2ArtifactLayer::Dense => {
                    let LayerCache::Full(kv) = cache else {
                        anyhow::bail!("DFlash2 prefix artifact layer {index} expects dense K/V");
                    };
                    let segments = self.dense_segments(dense_index)?;
                    DFlash2Kv::restore(kv, &segments, self.cached_len)?;
                    dense_index += 1;
                }
                DFlash2ArtifactLayer::Window => {
                    let LayerCache::Full(kv) = cache else {
                        anyhow::bail!("DFlash2 prefix artifact layer {index} expects dense K/V");
                    };
                    // The chain is the trailing run of the prefix that a
                    // windowed cache takes in place of the whole of it.
                    let segments = self.window_segments(window_index)?;
                    let segments: Vec<(&Array, &Array)> =
                        segments.iter().map(|(k, v)| (k, v)).collect();
                    kv.restore_dense_prefix_segments_for_row_on(&segments, 0, self.cached_len, ())?;
                    window_index += 1;
                }
                DFlash2ArtifactLayer::State(payload) => {
                    let entry = PagedPrefixEntry {
                        main_layers: vec![payload.clone()],
                        ..PagedPrefixEntry::default()
                    };
                    restore_prefix_entry_for_row(
                        std::slice::from_mut(cache),
                        &entry,
                        0,
                        self.cached_len,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The artifact as one ordinary prefix entry (dense K/V concatenated).
    #[cfg(test)]
    pub(crate) fn target_entry(&self) -> Result<PagedPrefixEntry> {
        let mut main_layers = Vec::with_capacity(self.layers.len());
        let mut dense_index = 0_usize;
        let mut window_index = 0_usize;
        for layer in &self.layers {
            match layer {
                DFlash2ArtifactLayer::Window => {
                    let segments = self.window_segments(window_index)?;
                    let keys: Vec<&Array> = segments.iter().map(|(k, _)| k).collect();
                    let values: Vec<&Array> = segments.iter().map(|(_, v)| v).collect();
                    main_layers.push(PrefixLayerPayload::FullDense {
                        k: mlx::ops::shape::concatenate(&keys, 2)?,
                        v: mlx::ops::shape::concatenate(&values, 2)?,
                    });
                    window_index += 1;
                }
                DFlash2ArtifactLayer::Dense => {
                    main_layers.push(match DFlash2Kv::join(&self.dense_segments(dense_index)?)? {
                        DFlash2Kv::Dense(k, v) => PrefixLayerPayload::FullDense { k, v },
                        DFlash2Kv::Int8(p) => PrefixLayerPayload::FullTurboQuantPacked {
                            k_packed: p.k_packed,
                            k_norms: p.k_norms,
                            v_packed: p.v_packed,
                            v_norms: p.v_norms,
                        },
                        DFlash2Kv::Flash(_) => anyhow::bail!("Flash state is cached whole"),
                    });
                    dense_index += 1;
                }
                DFlash2ArtifactLayer::State(payload) => main_layers.push(payload.clone()),
            }
        }
        Ok(PagedPrefixEntry {
            main_layers,
            ..PagedPrefixEntry::default()
        })
    }
}

/// The artifact's K/V from position `from` on, as its own segments, when
/// whole segments cover exactly those positions.
fn whole_kv_ranges(artifact: &DFlash2PrefixArtifact, from: i32) -> Option<Vec<DFlash2DiskRange>> {
    let mut ranges = Vec::new();
    let mut start = 0_i32;
    for part in &artifact.kv {
        let stop = start + part.tokens;
        if start >= from {
            if part.tokens != part.segment.tokens || (ranges.is_empty() && start != from) {
                return None;
            }
            ranges.push(DFlash2DiskRange {
                start,
                stop,
                layers: part.segment.layers.clone(),
            });
        } else if stop > from {
            return None;
        }
        start = stop;
    }
    (!ranges.is_empty()).then_some(ranges)
}

/// Positions `start..stop` of a `[1, S, hidden]` array.
fn slice_context_range(array: &Array, start: i32, stop: i32) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(
        dims.len() == 3 && 0 <= start && start < stop && stop <= dims[1],
        "DFlash2 cannot slice context {start}..{stop} from shape {dims:?}"
    );
    Ok(mlx::ops::indexing::slice_strided_on(
        array,
        &[0_i32, start, 0][..],
        &[1_i32, stop, dims[2]][..],
        &[1_i32, 1, 1][..],
        StreamOrDevice::default(),
    )?)
}

/// `[.., start..stop, ..]` along the sequence axis of a `[1, H, S, D]` array.
fn slice_sequence_range(array: &Array, start: i32, stop: i32) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(
        dims.len() == 4 && 0 <= start && start <= stop && stop <= dims[2],
        "DFlash2 cannot slice sequence range {start}..{stop} from shape {dims:?}"
    );
    Ok(mlx::ops::indexing::slice_strided_on(
        array,
        [0_i32, 0, start, 0],
        [dims[0], dims[1], stop, dims[3]],
        [1_i32, 1, 1, 1],
        StreamOrDevice::default(),
    )?)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DFlash2PrefixCacheSnapshot {
    pub(crate) entries: usize,
    pub(crate) bytes: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) saves: u64,
    pub(crate) evictions: u64,
}

/// One position of a request's prefill, to be saved by
/// [`DFlash2PrefixCache::insert`].
#[derive(Clone, Copy)]
struct DFlash2PrefixSave<'a> {
    token_ids: &'a [u32],
    /// The fingerprint a prefix of this prompt has at a given token count.
    fingerprint: &'a dyn Fn(usize) -> String,
    role: DFlash2PrefixRole,
    /// Row 0 holds the state at `token_ids`.
    target_cache: &'a [LayerCache],
    /// The retained target context ending at `token_ids`.
    context_hidden: &'a Array,
    last_hidden: &'a Array,
    /// The artifact this request restored or last saved; the new artifact
    /// shares its K/V and context and copies only the positions after it.
    parent: Option<u64>,
}

/// Request-independent DFlash2 prefix artifacts.
///
/// DFlash2 cannot reuse the ordinary prefix entry alone: the drafter also
/// needs the target-layer hidden-state tail and the final target hidden state
/// at the exact restored position. The cache therefore owns those values as
/// one atomically inserted, in-memory-only artifact.
///
/// Target K/V dominates an artifact, and the artifacts of one conversation
/// are prefixes of each other. An artifact saved after a restore, or after an
/// earlier save of the same request, therefore stores only the K/V and
/// context positions it adds and shares the rest with that parent;
/// `total_bytes` counts every shared segment and chunk once.
///
/// What cannot be shared is each artifact's fixed-size state, so a
/// conversation keeps a bounded set of positions instead of two more every
/// turn: its newest whole prompt, its [`RECENT_BOUNDARIES`](super::dflash2_prefix_store::RECENT_BOUNDARIES) newest
/// boundaries, and of the older boundaries the shortest in each power-of-two
/// length range (a prompt that rewinds further recomputes at most half of
/// what it keeps).
pub(crate) struct DFlash2PrefixCache {
    max_bytes: usize,
    total_bytes: usize,
    generation: u64,
    next_id: u64,
    hits: u64,
    misses: u64,
    saves: u64,
    evictions: u64,
    entries: Vec<DFlash2PrefixArtifact>,
    /// Where a chat prompt's next turn diverges; a prompt ending in a
    /// generation suffix is also saved without it (see [`ChatTurnBoundary`]).
    turn_boundary: Option<ChatTurnBoundary>,
    /// The chat template adds no generation suffix, so a follow-up turn
    /// shares a whole prompt: it is saved as a boundary (kept on disk too),
    /// not as a prompt only an exact repeat restores.
    whole_prompt_boundary: bool,
    /// What a prefill chunk needs while it runs; the cache makes room for it.
    prefill_working_set: PrefillWorkingSet,
    /// Where boundaries are also kept on disk, to be restored after the
    /// cache gave them up or the process restarted.
    disk: Option<DFlash2PrefixWriter>,
}

/// Memory a prefill chunk uses while it runs and returns when it ends,
/// learned from the chunks this process has run. It grows with the chunk
/// (per-token intermediates) and with the context the chunk attends to
/// (attention scores), so the estimate is a per-token cost linear in the
/// context length, anchored at the shortest and longest contexts seen for
/// the largest chunk size seen.
#[derive(Debug, Default)]
struct PrefillWorkingSet {
    chunk_len: usize,
    /// (context length after the chunk, bytes per chunk token)
    shortest: Option<(usize, usize)>,
    longest: Option<(usize, usize)>,
}

impl PrefillWorkingSet {
    fn observe(&mut self, chunk_len: usize, context_len: usize, bytes: usize) {
        // A short chunk's fixed costs would inflate the per-token figure.
        if chunk_len == 0 || chunk_len < self.chunk_len {
            return;
        }
        if chunk_len > self.chunk_len {
            *self = Self {
                chunk_len,
                ..Self::default()
            };
        }
        let point = (context_len, bytes / chunk_len);
        if self.shortest.is_none_or(|(len, _)| context_len <= len) {
            self.shortest = Some(point);
        }
        if self.longest.is_none_or(|(len, _)| context_len >= len) {
            self.longest = Some(point);
        }
    }

    /// Zero until a chunk has been observed: nothing saved before then came
    /// from a prefill larger than the ones already measured.
    fn estimate(&self, chunk_len: usize, context_len: usize) -> usize {
        let (Some((short_len, short_bytes)), Some((long_len, long_bytes))) =
            (self.shortest, self.longest)
        else {
            return 0;
        };
        let per_context_token = if long_len > short_len {
            long_bytes.saturating_sub(short_bytes) as f64 / (long_len - short_len) as f64
        } else {
            0.0
        };
        let per_token =
            short_bytes as f64 + per_context_token * (context_len as f64 - short_len as f64);
        (per_token.max(0.0) * chunk_len as f64) as usize
    }
}

impl DFlash2PrefixCache {
    /// A restore writes one K/V update per segment and layer, so a chain this
    /// long is folded into one segment by the save that would extend it.
    const MAX_KV_SEGMENTS: usize = 16;
    /// A restore concatenates the context tail from its chunks.
    const MAX_CONTEXT_CHUNKS: usize = 16;

    pub(crate) fn new(max_bytes: usize) -> Result<Self> {
        anyhow::ensure!(max_bytes > 0, "DFlash2 prefix cache max_bytes must be > 0");
        Ok(Self {
            max_bytes,
            total_bytes: 0,
            generation: 0,
            next_id: 0,
            hits: 0,
            misses: 0,
            saves: 0,
            evictions: 0,
            entries: Vec::new(),
            turn_boundary: None,
            whole_prompt_boundary: false,
            prefill_working_set: PrefillWorkingSet::default(),
            disk: None,
        })
    }

    pub(crate) fn with_disk(mut self, disk: Option<DFlash2PrefixWriter>) -> Self {
        self.disk = disk;
        self
    }

    #[cfg(test)]
    pub(crate) fn disk_snapshot(&self) -> Option<DFlash2DiskSnapshot> {
        self.disk.as_ref().map(|disk| disk.store().snapshot())
    }

    pub(crate) fn with_turn_boundary(mut self, turn_boundary: Option<ChatTurnBoundary>) -> Self {
        self.turn_boundary = turn_boundary;
        self
    }

    pub(crate) fn with_whole_prompt_boundary(mut self, whole_prompt_boundary: bool) -> Self {
        self.whole_prompt_boundary = whole_prompt_boundary;
        self
    }

    /// The length of `prompt_ids` a follow-up chat turn shares, when the
    /// prompt ends in its template's generation suffix.
    fn turn_reusable_len(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.turn_boundary
            .as_ref()
            .and_then(|boundary| boundary.reusable_len(prompt_ids))
    }

    /// The longest artifact whose tokens prefix `prompt_ids` and whose
    /// fingerprint is `fingerprint(its token count)` (an image prompt keys
    /// each boundary by the images it covers, see [`PrefixFingerprint`]).
    fn load_longest(
        &mut self,
        prompt_ids: &[u32],
        fingerprint: &dyn Fn(usize) -> String,
    ) -> Option<DFlash2PrefixArtifact> {
        let Some(hit_index) = self.longest_index(prompt_ids, fingerprint) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        self.hits = self.hits.saturating_add(1);
        let generation = self.next_generation();
        self.entries[hit_index].generation = generation;
        if self.entries[hit_index].layers.iter().any(|layer| {
            matches!(
                layer,
                DFlash2ArtifactLayer::State(PrefixLayerPayload::Flash { .. })
            )
        }) {
            crate::core::cache::prefix_save::hot_hit();
        }
        Some(self.entries[hit_index].clone())
    }

    fn longest_index(
        &self,
        prompt_ids: &[u32],
        fingerprint: &dyn Fn(usize) -> String,
    ) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.token_ids.len() <= prompt_ids.len()
                    && prompt_ids.starts_with(&entry.token_ids)
                    && entry.fingerprint == fingerprint(entry.token_ids.len())
            })
            .max_by_key(|(_, entry)| entry.cached_len)
            .map(|(index, _)| index)
    }

    /// The artifact `request` would restore, without counting a lookup.
    pub(crate) fn restorable_for(
        &self,
        request: &GenerateRequest,
        runtime_fingerprint: &str,
    ) -> Option<u64> {
        let identity = PrefixFingerprint::for_request(
            &request.prompt_ids,
            request.pixel_values.as_deref(),
            request.image_grid_thw.as_deref(),
            request.image_token_id,
            request.image_spatial_merge_size,
        )
        .ok()?;
        let key = |len: usize| match identity.at(len) {
            Some(images) => format!("{runtime_fingerprint};{images}"),
            None => runtime_fingerprint.to_owned(),
        };
        self.longest_index(&request.prompt_ids, &key)
            .map(|index| self.entries[index].id)
    }

    /// Save one prefill position.
    ///
    /// `shortfall` returns how many bytes must be freed before the bytes the
    /// save stores fit the process (0 when they fit). The request's own K/V
    /// is allocated to its full capacity up front, so it is already part of
    /// the process's usage. Other artifacts are evicted to
    /// cover a shortfall; the save is skipped when they cannot.
    ///
    /// Returns the saved artifact's id, or `None` when nothing was saved.
    /// A boundary also goes to the disk store, saved here or not.
    fn insert(
        &mut self,
        save: DFlash2PrefixSave<'_>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Result<Option<u64>> {
        self.insert_with_usage(save, shortfall).map(|(id, _)| id)
    }

    fn insert_with_usage(
        &mut self,
        save: DFlash2PrefixSave<'_>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Result<(Option<u64>, bool)> {
        let saved = self.insert_in_memory(save, shortfall)?;
        let queued =
            save.role == DFlash2PrefixRole::Boundary && self.store_on_disk(&save, saved, shortfall);
        Ok((saved, queued))
    }

    /// Whether prefill positions can be stored.
    fn stores_on_disk(&self) -> bool {
        self.disk.is_some()
    }

    /// Queue a boundary for the disk store. A failure costs the stored copy,
    /// never the request.
    fn store_on_disk(
        &self,
        save: &DFlash2PrefixSave<'_>,
        saved: Option<u64>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> bool {
        let Some(disk) = &self.disk else {
            return false;
        };
        let tokens = save.token_ids.len();
        match self.disk_save(disk, save, saved, shortfall) {
            Ok(Some(disk_save)) => {
                let bytes = disk_save.payload_bytes();
                if disk.submit(disk_save) {
                    return true;
                }
                tracing::info!(
                    tokens,
                    bytes,
                    "DFlash2 prefix artifact not written to disk: the write queue is full"
                );
            }
            Ok(None) => {}
            Err(error) => {
                disk.store().note_dropped();
                tracing::warn!(
                    tokens,
                    error = %error,
                    "DFlash2 prefix artifact not written to disk"
                );
            }
        }
        false
    }

    /// What the disk store lacks of `save`: the positions after the longest
    /// stored artifact of the same conversation. `None` when the artifact is
    /// already stored or its copy does not fit in memory.
    fn disk_save(
        &self,
        disk: &DFlash2PrefixWriter,
        save: &DFlash2PrefixSave<'_>,
        saved: Option<u64>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Result<Option<DFlash2DiskSave>> {
        let token_ids = save.token_ids;
        let cached_len = i32::try_from(token_ids.len())?;
        let lineage = disk.lineage(token_ids, save.fingerprint);
        if lineage.stored {
            return Ok(None);
        }
        let Some((entry, entry_len)) = prefix_entry_for_row(save.target_cache, 0)? else {
            return Ok(None);
        };
        anyhow::ensure!(
            entry_len == cached_len,
            "DFlash2 prefix store target offset {entry_len} != token length {cached_len}"
        );
        // Arrays the writer thread only copies: compact and evaluated here.
        let mut written = Vec::new();
        let mut layers = Vec::with_capacity(entry.main_layers.len());
        let mut dense_views = Vec::new();
        // Flash sparse layers, from the parent's length on.
        let mut flash_runs = Vec::new();
        // A sliding-window layer exports what it still holds, which ends at
        // `cached_len`; the store keeps the last `window_len` of it.
        let mut window_views = Vec::new();
        let mut window_len = 0_i32;
        for (payload, cache) in entry.main_layers.into_iter().zip(save.target_cache) {
            match payload {
                PrefixLayerPayload::FullDense { k, v } => match cache {
                    LayerCache::Full(kv) if kv.window() > 0 => {
                        let held = k.shape().as_slice()[2];
                        let reach = cached_len.min(kv.window() - 1);
                        anyhow::ensure!(
                            0 < reach && reach <= held && (window_len == 0 || window_len == reach),
                            "DFlash2 prefix store window layer holds {held} positions, its window reaches {reach} (others {window_len})"
                        );
                        window_len = reach;
                        layers.push(DFlash2DiskLayer::Window);
                        window_views.push((k, v));
                    }
                    _ => {
                        layers.push(DFlash2DiskLayer::Dense);
                        dense_views.push(DFlash2Kv::Dense(k, v));
                    }
                },
                PrefixLayerPayload::FullTurboQuantPacked {
                    k_packed,
                    k_norms,
                    v_packed,
                    v_norms,
                } if matches!(cache, LayerCache::Full(kv) if kv.int8().is_some()) => {
                    layers.push(DFlash2DiskLayer::Dense);
                    dense_views.push(DFlash2Kv::Int8(
                        ironmlx_lm::core::cache::TurboQuantPrefixLayer {
                            k_packed,
                            k_norms,
                            v_packed,
                            v_norms,
                        },
                    ));
                }
                PrefixLayerPayload::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    let conv_state = conv_state.contiguous(false)?;
                    let recurrent_state = recurrent_state.contiguous(false)?;
                    written.extend([conv_state.clone(), recurrent_state.clone()]);
                    layers.push(DFlash2DiskLayer::State(PrefixLayerPayload::Linear {
                        conv_state,
                        recurrent_state,
                    }));
                }
                PrefixLayerPayload::Flash { tensors } => {
                    // What grows with the context goes to the range files.
                    if let LayerCache::Flash(flash) = cache {
                        if let Some((meta, run)) =
                            flash.split_durable_prefix(&tensors, lineage.parent_len)?
                        {
                            layers.push(DFlash2DiskLayer::Flash(meta));
                            flash_runs.push(DFlash2Kv::Flash(run));
                            continue;
                        }
                    }
                    let tensors = tensors
                        .iter()
                        .map(|tensor| tensor.contiguous(false))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    written.extend(tensors.iter().cloned());
                    layers.push(DFlash2DiskLayer::State(PrefixLayerPayload::Flash {
                        tensors,
                    }));
                }
                _ => anyhow::bail!("DFlash2 prefix store cannot hold this layer's state"),
            }
        }
        let tail_len = sequence_len(save.context_hidden)?;
        let tail_start = cached_len - tail_len;
        let context_start = lineage.parent_len.max(tail_start);
        let context =
            slice_context_range(save.context_hidden, context_start - tail_start, tail_len)?
                .contiguous(false)?;
        let last_hidden = save.last_hidden.contiguous(false)?;
        let mut copied_bytes = array_payload_bytes(&context);
        written.extend([context.clone(), last_hidden.clone()]);
        // The window positions the parent does not hold.
        let window_start = lineage.parent_len.max(cached_len - window_len);
        let mut window = Vec::with_capacity(window_views.len());
        for (k, v) in &window_views {
            let held = k.shape().as_slice()[2];
            let added = cached_len - window_start;
            let k = slice_sequence_range(k, held - added, held)?.contiguous(false)?;
            let v = slice_sequence_range(v, held - added, held)?.contiguous(false)?;
            copied_bytes = copied_bytes
                .saturating_add(array_payload_bytes(&k))
                .saturating_add(array_payload_bytes(&v));
            written.extend([k.clone(), v.clone()]);
            window.push((k, v));
        }
        drop(window_views);

        anyhow::ensure!(
            dense_views.is_empty() || flash_runs.is_empty(),
            "DFlash2 prefix store cannot hold Flash and dense K/V together"
        );
        let kv_format = dense_views
            .first()
            .or(flash_runs.first())
            .map_or(DFlash2Kv::DENSE_FORMAT, DFlash2Kv::format);
        // The cached artifact's own segments when they are exactly the
        // missing positions (a cold prompt's whole K/V); a copy otherwise.
        let shared = saved
            .filter(|_| flash_runs.is_empty())
            .and_then(|id| self.entries.iter().find(|entry| entry.id == id))
            .and_then(|artifact| whole_kv_ranges(artifact, lineage.parent_len));
        let kv = match shared {
            Some(ranges) => ranges,
            None => {
                let mut range_layers = Vec::with_capacity(dense_views.len());
                for view in &dense_views {
                    let layer = view.slice(lineage.parent_len, cached_len)?.contiguous()?;
                    copied_bytes = copied_bytes.saturating_add(layer.bytes());
                    written.extend(layer.arrays().into_iter().cloned());
                    range_layers.push(layer);
                }
                for run in flash_runs {
                    let layer = run.contiguous()?;
                    copied_bytes = copied_bytes.saturating_add(layer.bytes());
                    written.extend(layer.arrays().into_iter().cloned());
                    range_layers.push(layer);
                }
                vec![DFlash2DiskRange {
                    start: lineage.parent_len,
                    stop: cached_len,
                    layers: range_layers,
                }]
            }
        };
        if shortfall(copied_bytes) > 0 {
            disk.store().note_dropped();
            tracing::info!(
                tokens = token_ids.len(),
                bytes = copied_bytes,
                "DFlash2 prefix artifact not written to disk: no memory headroom for its copy"
            );
            return Ok(None);
        }
        mlx::transforms::eval(&written.iter().collect::<Vec<_>>())?;
        Ok(Some(DFlash2DiskSave {
            token_ids: token_ids.to_vec(),
            fingerprint: (save.fingerprint)(token_ids.len()),
            layers,
            parent: lineage.parent,
            ancestors: lineage.ancestors,
            kv_format,
            kv,
            context_start,
            context,
            context_tail_len: tail_len,
            window_start,
            window,
            window_len,
            last_hidden,
        }))
    }

    /// A stored artifact for this prompt that is longer than the cached hit
    /// of `cached_len` positions.
    fn disk_candidate(
        &self,
        prompt_ids: &[u32],
        fingerprint: &dyn Fn(usize) -> String,
        cached_len: i32,
    ) -> Option<DFlash2DiskEntry> {
        self.disk
            .as_ref()?
            .store()
            .longest(prompt_ids, fingerprint)
            .filter(|stored| stored.cached_len > cached_len)
    }

    /// Read a stored artifact into row 0 of a fresh target cache, evicting
    /// cached artifacts (`spare`, a shorter cached prefix of the same prompt,
    /// last) when the bytes read would otherwise pass the limit `shortfall`
    /// measures against. A failure removes the stored artifact;
    /// the caller then needs a fresh cache.
    fn restore_from_disk(
        &mut self,
        stored: &DFlash2DiskEntry,
        target_cache: &mut [LayerCache],
        spare: Option<u64>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Result<DFlash2DiskRestored> {
        let plan = self
            .disk
            .as_ref()
            .and_then(|disk| disk.store().begin_restore(&stored.key))
            .ok_or_else(|| anyhow!("DFlash2 prefix store no longer holds the artifact"))?;
        // Nothing is evicted for a restore that cannot succeed.
        if let Err(error) = plan.check() {
            if let Some(disk) = &self.disk {
                disk.store().finish_restore(&stored.key, false);
            }
            return Err(error);
        }
        if !self.entries.is_empty() {
            let needed = shortfall(usize::try_from(plan.payload_bytes()).unwrap_or(usize::MAX));
            if needed > 0 {
                let reclaimed =
                    self.shrink_to_sparing(self.total_bytes.saturating_sub(needed), spare);
                if reclaimed > 0 {
                    // Freed buffers return to the system, not to MLX's cache.
                    mlx::transforms::clear_cache();
                    tracing::info!(
                        needed_bytes = needed,
                        reclaimed_bytes = reclaimed,
                        retained_bytes = self.total_bytes,
                        "DFlash2 prefix cache shrank to make room for a restore from disk"
                    );
                }
            }
        }
        let restored = restore_planned(&plan, target_cache);
        if let Some(disk) = &self.disk {
            disk.store().finish_restore(&stored.key, restored.is_ok());
        }
        restored
    }

    fn insert_in_memory(
        &mut self,
        save: DFlash2PrefixSave<'_>,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Result<Option<u64>> {
        let DFlash2PrefixSave {
            token_ids,
            fingerprint: fingerprint_at,
            role,
            target_cache,
            context_hidden,
            last_hidden,
            parent,
        } = save;
        let fingerprint = fingerprint_at(token_ids.len());
        let Some((entry, cached_len)) = prefix_entry_for_row(target_cache, 0)? else {
            return Ok(None);
        };
        anyhow::ensure!(
            cached_len == i32::try_from(token_ids.len())?,
            "DFlash2 prefix cache target offset {cached_len} != token length {}",
            token_ids.len()
        );
        // Evaluates the request's K/V and state; the K/V here are views.
        entry.eval()?;
        let last_hidden = &last_hidden.contiguous(false)?;
        mlx::transforms::eval(&[context_hidden, last_hidden])?;
        let tail_len = sequence_len(context_hidden)?;
        anyhow::ensure!(
            0 < tail_len && tail_len <= cached_len,
            "DFlash2 prefix cache context of {tail_len} positions at offset {cached_len}"
        );
        let tail_bytes = array_payload_bytes(context_hidden);
        let context_bytes_per_token = tail_bytes / usize::try_from(tail_len)?;

        let mut layers = Vec::with_capacity(entry.main_layers.len());
        let mut dense_views = Vec::new();
        // A sliding-window layer exports what it still holds, which ends at
        // `cached_len`; the artifact keeps the last `window_len` of it.
        let mut window_views = Vec::new();
        let mut window_len = 0_i32;
        let mut window_bytes_per_token = 0_usize;
        let mut state_bytes = 0_usize;
        for (payload, cache) in entry.main_layers.into_iter().zip(target_cache) {
            match payload {
                PrefixLayerPayload::FullDense { k, v } => match cache {
                    LayerCache::Full(kv) if kv.window() > 0 => {
                        let held = k.shape().as_slice()[2];
                        let reach = cached_len.min(kv.window() - 1);
                        anyhow::ensure!(
                            0 < reach && reach <= held && (window_len == 0 || window_len == reach),
                            "DFlash2 prefix cache window layer holds {held} positions, its window reaches {reach} (others {window_len})"
                        );
                        window_len = reach;
                        window_bytes_per_token = window_bytes_per_token.saturating_add(
                            array_payload_bytes(&k).saturating_add(array_payload_bytes(&v))
                                / usize::try_from(held)?,
                        );
                        layers.push(DFlash2ArtifactLayer::Window);
                        window_views.push((k, v));
                    }
                    _ => {
                        layers.push(DFlash2ArtifactLayer::Dense);
                        dense_views.push(DFlash2Kv::Dense(k, v));
                    }
                },
                PrefixLayerPayload::FullTurboQuantPacked {
                    k_packed,
                    k_norms,
                    v_packed,
                    v_norms,
                } if matches!(cache, LayerCache::Full(kv) if kv.int8().is_some()) => {
                    layers.push(DFlash2ArtifactLayer::Dense);
                    dense_views.push(DFlash2Kv::Int8(
                        ironmlx_lm::core::cache::TurboQuantPrefixLayer {
                            k_packed,
                            k_norms,
                            v_packed,
                            v_norms,
                        },
                    ));
                }
                other => {
                    let stats = PagedPrefixEntry {
                        main_layers: vec![other.clone()],
                        ..PagedPrefixEntry::default()
                    }
                    .observability_stats(cached_len);
                    state_bytes = state_bytes.saturating_add(stats.payload_bytes);
                    layers.push(DFlash2ArtifactLayer::State(other));
                }
            }
        }
        let dense_bytes = dense_views
            .iter()
            .fold(0_usize, |bytes, view| bytes.saturating_add(view.bytes()));
        let own_bytes = state_bytes
            .saturating_add(array_payload_bytes(last_hidden))
            .saturating_add(token_ids.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(fingerprint.len());
        let window_bytes = window_bytes_per_token.saturating_mul(usize::try_from(window_len)?);
        if dense_bytes
            .saturating_add(window_bytes)
            .saturating_add(tail_bytes)
            .saturating_add(own_bytes)
            > self.max_bytes
        {
            return Ok(None);
        }

        // The parent's K/V and context are reused when it is this state's
        // prefix.
        let parent = parent
            .and_then(|id| self.entries.iter().find(|entry| entry.id == id))
            .filter(|parent| {
                parent.cached_len <= cached_len
                    && token_ids.starts_with(&parent.token_ids)
                    && parent.dense_layers() == dense_views.len()
                    && parent.window_layers() == window_views.len()
            })
            .map(|parent| {
                (
                    parent.id,
                    parent.kv.clone(),
                    parent.context.clone(),
                    parent.cached_len,
                )
            });
        // The window's leading positions are the end of the parent's window.
        // A window spread over too many chunks is stored whole instead.
        let mut window = Vec::new();
        let mut shared_window_tokens = 0_i32;
        if let Some((parent_id, _, _, parent_len)) = &parent {
            let shared = window_len - (cached_len - parent_len);
            let suffix = (shared > 0)
                .then(|| {
                    self.entries
                        .iter()
                        .find(|entry| entry.id == *parent_id)
                        .and_then(|parent| window_suffix(&parent.window, shared))
                })
                .flatten()
                .filter(|suffix| suffix.len() < Self::MAX_CONTEXT_CHUNKS);
            if let Some(suffix) = suffix {
                window = suffix;
                shared_window_tokens = shared;
            }
        }
        let added_window_tokens = window_len - shared_window_tokens;
        let added_window_bytes =
            window_bytes_per_token.saturating_mul(usize::try_from(added_window_tokens)?);
        // A long chain is folded: the new segment covers the whole prefix and
        // replaces the chain in every artifact that shares it.
        let fold = parent
            .as_ref()
            .is_some_and(|(_, chain, _, _)| chain.len() >= Self::MAX_KV_SEGMENTS);
        let (base_len, mut kv) = match &parent {
            Some((_, chain, _, parent_len)) if !fold => (*parent_len, chain.clone()),
            _ => (0, Vec::new()),
        };
        let added_tokens = cached_len - base_len;
        let bytes_per_token = if cached_len > 0 {
            dense_bytes / usize::try_from(cached_len)?
        } else {
            0
        };
        let added_bytes = bytes_per_token.saturating_mul(usize::try_from(added_tokens)?);

        // The tail's leading positions are the end of the parent's tail. A
        // tail spread over too many chunks is stored whole instead.
        let context_shape = context_hidden.shape();
        let context_dtype = context_hidden.dtype();
        let mut context = Vec::new();
        let mut shared_context_tokens = 0_i32;
        if let Some((_, _, parent_context, parent_len)) = &parent {
            let shared = tail_len - (cached_len - parent_len);
            let suffix = (shared > 0)
                .then(|| context_suffix(parent_context, shared))
                .flatten()
                .filter(|suffix| {
                    suffix.len() < Self::MAX_CONTEXT_CHUNKS
                        && suffix.iter().all(|part| {
                            part.chunk.hidden.dtype() == context_dtype
                                && part.chunk.hidden.shape().as_slice().get(2)
                                    == context_shape.as_slice().get(2)
                        })
                });
            if let Some(suffix) = suffix {
                context = suffix;
                shared_context_tokens = shared;
            }
        }
        let added_context_tokens = tail_len - shared_context_tokens;
        let added_context_bytes =
            context_bytes_per_token.saturating_mul(usize::try_from(added_context_tokens)?);

        let needed = shortfall(
            added_bytes
                .saturating_add(added_window_bytes)
                .saturating_add(added_context_bytes)
                .saturating_add(own_bytes),
        );
        if needed > 0 {
            let keep = parent.as_ref().map(|(id, ..)| *id);
            let target = self.total_bytes.saturating_sub(needed);
            if self.shrink_keeping(target, keep) < needed {
                tracing::info!(
                    ?role,
                    cached_len,
                    needed_bytes = needed,
                    "DFlash2 prefix artifact not saved: no memory headroom"
                );
                return Ok(None);
            }
            // Freed buffers return to the system, not to MLX's buffer cache.
            mlx::transforms::clear_cache();
        }

        if let Some(index) = self.entries.iter().position(|entry| {
            entry.fingerprint == fingerprint && entry.token_ids.as_slice() == token_ids
        }) {
            self.entries.swap_remove(index);
        }

        // Compact copies of the added positions, evaluated once the artifact
        // is in place.
        let mut copies = Vec::new();
        let mut new_segment = None;
        if added_tokens > 0 && !dense_views.is_empty() {
            let mut segment_layers = Vec::with_capacity(dense_views.len());
            for view in &dense_views {
                segment_layers.push(view.slice(base_len, cached_len)?.contiguous()?);
            }
            copies.extend(
                segment_layers
                    .iter()
                    .flat_map(|layer| layer.arrays().into_iter().cloned()),
            );
            let segment = Rc::new(DFlash2KvSegment {
                layers: segment_layers,
                tokens: added_tokens,
                bytes: added_bytes,
            });
            new_segment = Some(Rc::clone(&segment));
            kv.push(DFlash2KvSegmentRef {
                segment,
                tokens: added_tokens,
            });
        }
        drop(dense_views);
        if added_window_tokens > 0 {
            let mut chunk_layers = Vec::with_capacity(window_views.len());
            for (k, v) in &window_views {
                let held = k.shape().as_slice()[2];
                chunk_layers.push(DFlash2Kv::Dense(
                    slice_sequence_range(k, held - added_window_tokens, held)?.contiguous(false)?,
                    slice_sequence_range(v, held - added_window_tokens, held)?.contiguous(false)?,
                ));
            }
            copies.extend(
                chunk_layers
                    .iter()
                    .flat_map(|layer| layer.arrays().into_iter().cloned()),
            );
            window.push(DFlash2WindowRef {
                chunk: Rc::new(DFlash2KvSegment {
                    layers: chunk_layers,
                    tokens: added_window_tokens,
                    bytes: added_window_bytes,
                }),
                start: 0,
                stop: added_window_tokens,
            });
        }
        drop(window_views);
        if added_context_tokens > 0 {
            let hidden = slice_context_range(context_hidden, shared_context_tokens, tail_len)?
                .contiguous(false)?;
            copies.push(hidden.clone());
            context.push(DFlash2ContextRef {
                chunk: Rc::new(DFlash2ContextChunk {
                    hidden,
                    tokens: added_context_tokens,
                    bytes: added_context_bytes,
                }),
                start: 0,
                stop: added_context_tokens,
            });
        }
        if let (true, Some((_, chain, _, _)), Some(folded)) = (fold, &parent, kv.first()) {
            // Dropping the old chain before the copy is evaluated keeps the
            // fold from holding the prefix twice.
            let folded = folded.clone();
            for entry in &mut self.entries {
                rebase_kv_chain(&mut entry.kv, chain, &folded);
            }
        }
        drop(parent);

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let generation = self.next_generation();
        self.entries.push(DFlash2PrefixArtifact {
            id,
            token_ids: token_ids.to_vec(),
            fingerprint,
            role,
            layers,
            kv,
            window,
            context,
            last_hidden: last_hidden.clone(),
            cached_len,
            own_bytes,
            generation,
        });
        if let Err(error) = mlx::transforms::eval(&copies.iter().collect::<Vec<_>>()) {
            // Every artifact that points at the failed K/V copy goes with it
            // (a fold re-pointed the parent's sharers at it).
            self.entries.retain(|entry| {
                entry.id != id
                    && !new_segment.as_ref().is_some_and(|failed| {
                        entry
                            .kv
                            .iter()
                            .any(|part| Rc::ptr_eq(&part.segment, failed))
                    })
            });
            self.recount();
            return Err(error.into());
        }
        drop(copies);
        drop(new_segment);
        self.saves = self.saves.saturating_add(1);
        self.retain_conversation_points(id, fingerprint_at);
        self.recount();
        self.shrink_to(self.max_bytes);
        Ok(self
            .entries
            .iter()
            .any(|entry| entry.id == id)
            .then_some(id))
    }

    /// Drop what the conversation continued by artifact `id` no longer needs:
    /// whole prompts it supersedes, and boundaries beyond the retained set
    /// (see the type's documentation).
    fn retain_conversation_points(&mut self, id: u64, fingerprint_at: &dyn Fn(usize) -> String) {
        let Some(saved) = self.entries.iter().find(|entry| entry.id == id) else {
            return;
        };
        let tokens = saved.token_ids.as_slice();
        let mut dropped = Vec::new();
        // `(tokens, id)` of the conversation's boundaries.
        let mut boundaries = Vec::new();
        for entry in &self.entries {
            let len = entry.token_ids.len();
            match entry.role {
                DFlash2PrefixRole::Prompt { reusable_len } => {
                    if entry.id != id
                        && reusable_len < tokens.len()
                        && entry.token_ids.get(..reusable_len) == tokens.get(..reusable_len)
                        && entry.fingerprint == fingerprint_at(len)
                    {
                        dropped.push(entry.id);
                    }
                }
                DFlash2PrefixRole::Boundary => {
                    if entry.id == id
                        || (len < tokens.len()
                            && tokens.starts_with(&entry.token_ids)
                            && entry.fingerprint == fingerprint_at(len))
                    {
                        boundaries.push((len, entry.id));
                    }
                }
            }
        }
        dropped.extend(super::dflash2_prefix_store::superseded_boundaries(
            &mut boundaries,
        ));
        if dropped.is_empty() {
            return;
        }
        self.entries.retain(|entry| !dropped.contains(&entry.id));
        self.evictions = self
            .evictions
            .saturating_add(u64::try_from(dropped.len()).unwrap_or(u64::MAX));
    }

    fn invalidate(&mut self, token_ids: &[u32], fingerprint: &str) {
        if let Some(index) = self.entries.iter().position(|entry| {
            entry.fingerprint == fingerprint && entry.token_ids.as_slice() == token_ids
        }) {
            self.entries.swap_remove(index);
            self.evictions = self.evictions.saturating_add(1);
            self.recount();
        }
    }

    /// Evict least recently used artifacts until at most `target_bytes`
    /// remain; returns the bytes released.
    pub(crate) fn shrink_to(&mut self, target_bytes: usize) -> usize {
        self.shrink_keeping(target_bytes, None)
    }

    /// [`Self::shrink_to`] that evicts artifact `spare` only once the others
    /// are gone and `target_bytes` is still exceeded: artifacts of one
    /// conversation share their K/V, so evicting in age order alone would
    /// drop the one a request is about to restore for the little the older
    /// ones release.
    pub(crate) fn shrink_to_sparing(&mut self, target_bytes: usize, spare: Option<u64>) -> usize {
        let before = self.total_bytes;
        self.shrink_keeping(target_bytes, spare);
        self.shrink_keeping(target_bytes, None);
        before.saturating_sub(self.total_bytes)
    }

    /// Before a prefill chunk runs: evict what its working memory, and what
    /// the chunk allocates to keep, would otherwise push past the governor's
    /// hard watermark; least recently used first, the request's own lineage
    /// last.
    fn make_room_for_prefill_chunk(
        &mut self,
        chunk_len: usize,
        context_len: usize,
        allocation_bytes: usize,
        lineage: Option<u64>,
        shortfall: &dyn Fn(usize) -> usize,
    ) {
        if self.entries.is_empty() {
            return;
        }
        let working_bytes = self.prefill_working_set.estimate(chunk_len, context_len);
        if working_bytes == 0 {
            return;
        }
        let needed = shortfall(working_bytes.saturating_add(allocation_bytes));
        if needed == 0 {
            return;
        }
        let reclaimed = self.shrink_to_sparing(self.total_bytes.saturating_sub(needed), lineage);
        if reclaimed > 0 {
            // Freed buffers return to the system, not to MLX's buffer cache.
            mlx::transforms::clear_cache();
            tracing::info!(
                working_bytes,
                needed_bytes = needed,
                reclaimed_bytes = reclaimed,
                retained_bytes = self.total_bytes,
                "DFlash2 prefix cache shrank to make room for a prefill chunk"
            );
        }
    }

    fn shrink_keeping(&mut self, target_bytes: usize, keep: Option<u64>) -> usize {
        let before = self.total_bytes;
        while self.total_bytes > target_bytes {
            let Some((index, _)) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| Some(entry.id) != keep)
                .min_by_key(|(_, entry)| entry.generation)
            else {
                break;
            };
            self.entries.swap_remove(index);
            self.evictions = self.evictions.saturating_add(1);
            self.recount();
        }
        before.saturating_sub(self.total_bytes)
    }

    /// Resident bytes: each artifact's own state plus every shared K/V
    /// segment and context chunk once.
    fn recount(&mut self) {
        let mut seen: Vec<*const DFlash2KvSegment> = Vec::new();
        let mut seen_context: Vec<*const DFlash2ContextChunk> = Vec::new();
        let mut total = 0_usize;
        for entry in &self.entries {
            total = total.saturating_add(entry.own_bytes);
            for part in &entry.kv {
                let pointer = Rc::as_ptr(&part.segment);
                if !seen.contains(&pointer) {
                    seen.push(pointer);
                    total = total.saturating_add(part.segment.bytes);
                }
            }
            for part in &entry.window {
                let pointer = Rc::as_ptr(&part.chunk);
                if !seen.contains(&pointer) {
                    seen.push(pointer);
                    total = total.saturating_add(part.chunk.bytes);
                }
            }
            for part in &entry.context {
                let pointer = Rc::as_ptr(&part.chunk);
                if !seen_context.contains(&pointer) {
                    seen_context.push(pointer);
                    total = total.saturating_add(part.chunk.bytes);
                }
            }
        }
        self.total_bytes = total;
    }

    pub(crate) fn snapshot(&self) -> DFlash2PrefixCacheSnapshot {
        DFlash2PrefixCacheSnapshot {
            entries: self.entries.len(),
            bytes: self.total_bytes,
            hits: self.hits,
            misses: self.misses,
            saves: self.saves,
            evictions: self.evictions,
        }
    }

    fn next_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }
}

/// Replace the leading segments `kv` shares with `old_chain` by the same
/// positions of `folded`, a copy of everything `old_chain` covers.
fn rebase_kv_chain(
    kv: &mut Vec<DFlash2KvSegmentRef>,
    old_chain: &[DFlash2KvSegmentRef],
    folded: &DFlash2KvSegmentRef,
) {
    let mut shared = 0_usize;
    let mut tokens = 0_i32;
    for (part, old) in kv.iter().zip(old_chain) {
        // Positions past what the old chain uses of a segment are not in
        // the folded copy.
        if !Rc::ptr_eq(&part.segment, &old.segment) || part.tokens > old.tokens {
            break;
        }
        shared += 1;
        tokens += part.tokens;
        if part.tokens < old.tokens {
            break;
        }
    }
    if shared == 0 || tokens > folded.tokens {
        return;
    }
    kv.splice(
        ..shared,
        [DFlash2KvSegmentRef {
            segment: Rc::clone(&folded.segment),
            tokens,
        }],
    );
}

#[derive(Debug, Error)]
pub enum DFlash2RequestError {
    #[error("this DFlash2 target is text-only (no vision encoder); image inputs are unsupported")]
    VisionUnsupported,
    #[error("DFlash2 prompt_ids cannot be empty")]
    EmptyPrompt,
    #[error("DFlash2 max_new_tokens must be greater than zero")]
    ZeroMaxNewTokens,
    #[error("DFlash2 has not qualified TurboQuant KV caches")]
    TurboQuantUnsupported,
}

#[derive(Debug, Clone, Serialize)]
pub struct DFlash2Metrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qwen4_m1: Option<super::qwen4_m1_budget::M1Windows>,
    pub block_size: usize,
    pub tree_max_nodes: usize,
    pub experimental_tree_profile: bool,
    pub tree_proposal_width: usize,
    pub position_keyed_sampling: bool,
    pub sampled: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub windows: usize,
    pub drafted_tokens: usize,
    pub accepted_draft_tokens: usize,
    pub rollback_count: usize,
    pub ordinary_windows: usize,
    pub tree_windows: usize,
    pub tree_drafted_nodes: usize,
    /// Windows that ran linear DFlash2 although a tree was configured
    /// (for example sampled or constrained requests).
    pub tree_fallback_linear_windows: usize,
    pub tree_fallback_reason: Option<&'static str>,
    pub ragged_linear_windows: usize,
    pub ragged_ordinary_windows: usize,
    pub tree_to_ragged_switches: usize,
    pub ragged_to_tree_switches: usize,
    pub draft_budget_changes: usize,
    pub current_draft_budget: usize,
    pub adaptive_acceptance_ewma: Option<f64>,
    /// `legacy` (shared Qwen MTP policy), `window-cost`, or `fixed`.
    pub budget_policy: &'static str,
    /// Windows per drafted width (index 0 = ordinary windows).
    pub budget_windows: Vec<usize>,
    /// Measured window time per drafted width.
    pub budget_window_us: Vec<u64>,
    pub budget_probe_windows: usize,
    pub budget_calibration_windows: usize,
    pub exact_sampling_windows: usize,
    pub exact_acceptance_draws: usize,
    pub exact_residual_corrections: usize,
    pub exact_bonus_samples: usize,
    pub draft_build_us: u64,
    pub draft_schedule_us: u64,
    pub verify_build_us: u64,
    pub projection_build_us: u64,
    pub sampling_us: u64,
    pub verify_schedule_us: u64,
    pub host_sync_us: u64,
    pub rollback_us: u64,
    pub window_us: u64,
    pub prefill_us: u64,
    pub generation_us: u64,
    pub prompt_tps: f64,
    pub generation_tps: f64,
    pub acceptance_rate: f64,
    pub peak_memory_bytes: usize,
}

#[derive(Debug, Clone, Default)]
struct DFlash2Counters {
    windows: usize,
    tree_fallback_linear_windows: usize,
    tree_fallback_reason: Option<&'static str>,
    drafted_tokens: usize,
    accepted_draft_tokens: usize,
    rollback_count: usize,
    ordinary_windows: usize,
    tree_windows: usize,
    tree_drafted_nodes: usize,
    ragged_linear_windows: usize,
    /// One-token windows decoded together with other requests (ragged rows).
    ragged_ordinary_windows: usize,
    /// Path of the latest tree or ragged linear window (true = ragged).
    last_window_ragged: Option<bool>,
    tree_to_ragged_switches: usize,
    ragged_to_tree_switches: usize,
    draft_budget_changes: usize,
    budget_windows: Vec<usize>,
    budget_window_us: Vec<u64>,
    budget_probe_windows: usize,
    budget_calibration_windows: usize,
    exact_sampling: ExactSamplingCounters,
    draft_build_us: u64,
    draft_schedule_us: u64,
    verify_build_us: u64,
    projection_build_us: u64,
    sampling_us: u64,
    verify_schedule_us: u64,
    host_sync_us: u64,
    rollback_us: u64,
    window_us: u64,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct DFlash2TensorBatchKey {
    draft_len: usize,
    verify_start: usize,
    /// MRoPE position delta of the rows (positions are `verify_start + delta`).
    rope_delta: i32,
    context_len: i32,
    draft_processed: i32,
    draft_retained: i32,
    supported_batch_widths: u64,
    sampled: bool,
}

impl DFlash2TensorBatchKey {
    pub(crate) fn is_ordinary_decode(self) -> bool {
        self.draft_len == 0
    }

    pub(crate) fn supports_batch_width(self, batch_width: usize) -> bool {
        batch_width < u64::BITS as usize
            && self.supported_batch_widths & (1_u64 << batch_width) != 0
    }

    pub(crate) fn largest_supported_batch_width(self, limit: usize) -> usize {
        (1..=limit)
            .rev()
            .find(|&batch_width| self.supports_batch_width(batch_width))
            .unwrap_or(1)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DFlash2PrefillExecution {
    GenerationStream,
    SchedulerB1,
}

struct DFlash2PrefillContext<'a> {
    execution: DFlash2PrefillExecution,
    /// Use single-graph prefill when the prefix cache restores nothing.
    cold_single_prefill: bool,
    prefix_cache: Option<(&'a mut DFlash2PrefixCache, &'a str)>,
    is_cancelled: Option<&'a dyn Fn() -> bool>,
    between_chunks: Option<&'a mut DFlash2BetweenChunks<'a>>,
}

/// What a prefill runs before each of its chunks: the owner's other work,
/// such as the decode steps of the requests already generating. It gets the
/// prefix cache the prefill holds, which is not in use between chunks, and
/// returns whether such requests wait for the next chunk to end: the prefill
/// then takes the chunk size it was configured with, not the larger one its
/// target would run alone.
pub(crate) type DFlash2BetweenChunks<'a> =
    dyn FnMut(Option<&mut DFlash2PrefixCache>) -> Result<bool> + 'a;

/// The loaded target/drafter pair for the budget policy memory; `None` for a
/// target without a loaded-instance identity (its streams share nothing).
fn policy_domain<M: DFlash2Target + ?Sized>(
    model: &M,
    draft: &DFlash2DraftModel,
) -> Option<DFlash2PolicyDomain> {
    model
        .dflash2_instance()
        .map(|target| DFlash2PolicyDomain::new(target.downgrade(), draft.instance().downgrade()))
}

/// Shared draft budget of ragged linear batches when single requests keep an
/// adaptive budget; capped at the certified maximum.
fn ragged_group_budget(maximum: usize) -> Result<Option<usize>> {
    let Some(raw) = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_BUDGET,
    ) else {
        return Ok(None);
    };
    let value: usize = raw
        .parse()
        .map_err(|_| anyhow!("ragged DFlash2 budget must be a non-negative integer"))?;
    Ok((value > 0).then_some(value.min(maximum)))
}

/// Fixed budget of a request left decoding alone after ragged windows;
/// capped at the certified maximum.
fn ragged_solo_budget(maximum: usize) -> Result<Option<usize>> {
    let Some(raw) = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_SOLO_BUDGET,
    ) else {
        return Ok(None);
    };
    let value: usize = raw
        .parse()
        .map_err(|_| anyhow!("ragged DFlash2 solo budget must be a non-negative integer"))?;
    Ok((value > 0).then_some(value.min(maximum)))
}

/// M5 profile setting `DFLASH2_CONFIDENCE_VERIFY`: the confidence threshold
/// (probability) above which a drafted token is verified, with the draft
/// width such windows use; `None` keeps the window-cost budget policy.
fn confidence_verify(maximum: usize) -> Result<Option<(f32, usize)>> {
    let Some(raw) = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DFLASH2_CONFIDENCE_VERIFY,
    ) else {
        return Ok(None);
    };
    let per_mille: u32 = raw.parse().map_err(|_| {
        anyhow!("DFlash2 confidence verify threshold must be an integer in per mille")
    })?;
    anyhow::ensure!(
        per_mille <= 1000,
        "DFlash2 confidence verify threshold {per_mille} exceeds 1000 per mille"
    );
    Ok((per_mille > 0 && maximum > 0).then_some((per_mille as f32 / 1000.0, maximum)))
}

/// Number of leading draft positions whose confidence (log-probability)
/// reaches `threshold` (a probability), at least one when there is a draft:
/// the rows a confidence-verify window verifies.
fn confident_prefix_len(confidence: &[f32], threshold: f32) -> usize {
    let log_threshold = threshold.ln();
    let prefix = confidence
        .iter()
        .take_while(|value| **value >= log_threshold)
        .count();
    prefix.max(1).min(confidence.len())
}

/// Fixed draft budget; capped at the certified maximum. The M5 profile's
/// budget is a full 8-token block, and a smaller configured block size lowers
/// the maximum without changing the profile.
fn experimental_fixed_budget(maximum: usize) -> Result<Option<usize>> {
    let Some(raw) =
        ironmlx_core::m5_profile::setting(ironmlx_core::m5_profile::settings::DFLASH2_FIXED_BUDGET)
    else {
        return Ok(None);
    };
    let value: usize = raw
        .parse()
        .map_err(|_| anyhow!("fixed DFlash2 budget must be a non-negative integer"))?;
    Ok(Some(value.min(maximum)))
}

/// Proposals drafted behind the window before them.
struct ChainedDraft {
    /// `[1, proposals]`.
    tokens: Array,
    /// The row each proposal of a tree follows; `None` for a chain.
    parents: Option<Array>,
    /// Each proposal's log-probability after the one it follows.
    confidence: Array,
    /// A tree's rows' draws, where its children were drawn.
    draws: Option<Array>,
}

impl ChainedDraft {
    fn from_rows([tokens, parents, confidence, draws]: [Array; 4], drawn: bool) -> Self {
        Self {
            tokens,
            parents: Some(parents),
            confidence,
            draws: drawn.then_some(draws),
        }
    }
}

/// A tree window's draft, still on the device.
struct TreeDraft {
    window_started: Instant,
    stage_clock: Option<StageClock>,
    current_token: u32,
    /// Tokens the request may still emit.
    remaining: usize,
    common: bool,
    rejecting: bool,
    /// The anchor and every proposal, `[1, rows]`.
    ids: Array,
    /// The proposals alone.
    proposals: Array,
    tree_parents: Array,
    /// The row each row of `ids` follows.
    device_parents: Array,
    confidence: Array,
    draws: Option<Array>,
    started: Option<DFlash2VerifyStart>,
}

/// A tree window whose rows the host has read.
struct TreeWindow {
    window_started: Instant,
    stage_clock: Option<StageClock>,
    current_token: u32,
    remaining: usize,
    common: bool,
    rejecting: bool,
    draws: Option<Array>,
    started: Option<DFlash2VerifyStart>,
    history_before: usize,
    /// The anchor's position.
    start: i32,
    /// Proposals to verify.
    width: usize,
    /// The estimated probability that each row is on the accepted path.
    reach: Vec<f64>,
    confidence: Vec<f32>,
    parents: Vec<i32>,
    ids: Array,
    /// The drafter's proposals, read where a lookup chain may join them.
    drafted: Vec<u32>,
    /// The drafter's rows that stay and the row a lookup chain hangs from,
    /// where the window holds one behind them.
    lookup: Option<(usize, usize)>,
    /// What followed the earlier occurrence of the latest tokens, with or
    /// without rows of its own in the window, and how many of its tokens lie
    /// past the window's rows.
    chain: Vec<u32>,
    ahead: usize,
    /// The window holds a lookup chain and no tree of the drafter's.
    chain_only: bool,
    /// What a sampled window's output positions draw, and each row's draw.
    token_draws: Option<TokenDraws>,
    row_uniforms: Vec<f32>,
    uniforms: Option<Array>,
    snapshots: Vec<LayerCacheSnapshot>,
}

/// What a tree window's verify gave, still on the device.
struct TreeHead {
    context_hidden: Array,
    logits: Array,
    proposals: Array,
    picked: Array,
    certain: Option<Array>,
    candidates: Option<(Array, Array)>,
    repick_key: Option<u64>,
    /// Taken once its draft is submitted.
    next: Option<NextDraft>,
}

/// What the tree after a window is drafted from, still on the device.
struct NextDraft {
    anchor: Array,
    context: Array,
    kept: Array,
    draw: Option<chain::Draw>,
}

impl<M> Drop for DFlash2TextGenerationStream<'_, M>
where
    M: DFlash2Target,
{
    fn drop(&mut self) {
        self.model.dflash2_request_ended();
    }
}

/// Text-only, single-request DFlash2 stream with greedy and exact sampled decoding.
pub struct DFlash2TextGenerationStream<'m, M>
where
    M: DFlash2Target,
{
    model: &'m M,
    draft: &'m DFlash2DraftModel,
    target_cache: Vec<LayerCache>,
    draft_cache: DFlash2DraftCache,
    history: Vec<u32>,
    request: GenerateRequest,
    pending_tokens: VecDeque<u32>,
    detok: DecodeStream<'m>,
    pending_context_hidden: Array,
    /// Decayed rate at which the first drafted token (the top candidate
    /// after the committed token) is accepted, over linear and tree windows.
    first_accept: Option<f64>,
    /// The last flat tree's commit (path K/V and GatedDelta replay), queued
    /// behind the next window's draft (see [`Self::settle_target_cache`]).
    pending_tree_commit: Option<(
        Vec<ironmlx_lm::core::cache::layer::LayerCacheSnapshot>,
        Vec<i32>,
    )>,
    verify_capabilities: DFlash2VerifyCapabilities,
    // Keep request-local calibration storage out of ordinary streams.
    m1: Option<Box<super::qwen4_m1_budget::Budget>>,
    draft_policy: DFlash2DraftBudgetPolicy,
    /// Verify-width policy of single-request greedy DSpark text windows.
    dspark_policy: Option<DSparkWindowPolicy>,
    /// Verify width from the drafter's path probabilities, for targets with
    /// one-pass windows.
    path_policy: Option<PathWidthPolicy>,
    /// The next window's proposals and their path log-probabilities, drafted
    /// on the device behind the last verify. The draft cache already holds
    /// the context in `pending_context_hidden`.
    chained: Option<ChainedDraft>,
    /// Where this request's latest tokens occurred before (see
    /// [`Self::offer_lookup_rows`]).
    lookup: super::dflash2_lookup::LookupIndex,
    /// How often the target took a lookup chain's token over the drafter's
    /// where both went on from one row, lately.
    lookup_trust: f64,
    /// Tokens of lookup chains the target has taken since the last one it did
    /// not.
    lookup_streak: usize,
    /// What a request without a seed draws its trees and their tests from.
    sample_key: Option<u64>,
    experimental_fixed_budget: Option<usize>,
    /// Confidence-verify threshold and draft width (see [`confidence_verify`]).
    confidence_verify: Option<(f32, usize)>,
    /// Shared budget of a ragged linear batch (see [`ragged_group_budget`]).
    ragged_budget: Option<usize>,
    ragged_solo_budget: Option<usize>,
    adaptive_group_cost: bool,
    prng_state: Array,
    block_size: usize,
    emitted_new_tokens: usize,
    finished: bool,
    prefill_us: u64,
    generation_started: Instant,
    counters: DFlash2Counters,
    constraint: Option<ConstraintSession>,
    prefix_cache_hit_tokens: usize,
    prefix_cache_saved_tokens: usize,
    target_cache_cap: i32,
    p2_options: DFlash2P2Options,
    /// MRoPE position delta of a VL prompt: the token at history index `i`
    /// (past the prompt) takes position `i + rope_delta`. Zero for text.
    rope_delta: i32,
}

/// Positions one verify window may append past the committed context: the
/// current token plus every draft position (a linear block, or the flat
/// tree's nodes). Rejected positions are rolled back after verification.
pub(crate) fn dflash2_verify_scratch_tokens(block_size: usize, tree_max_nodes: usize) -> usize {
    block_size.max(tree_max_nodes.saturating_add(1))
}

/// Target cache token capacity for a request: its logical context (prompt
/// plus requested output) plus the verify scratch. A window runs only while
/// output remains, so its committed offset is below the logical limit and
/// its temporary writes end within this capacity; after rollback the
/// committed context never exceeds the logical limit.
pub(crate) fn dflash2_target_cache_tokens(
    prompt_tokens: usize,
    max_new_tokens: usize,
    block_size: usize,
    tree_max_nodes: usize,
) -> usize {
    prompt_tokens
        .saturating_add(max_new_tokens)
        .saturating_add(dflash2_verify_scratch_tokens(block_size, tree_max_nodes))
}

/// Token capacity of a ragged batched target cache for rows needing
/// `row_tokens` (the largest row, floored at the GPU-efficient minimum). The
/// actor reserves memory for exactly this capacity before building a group.
pub(crate) fn ragged_batch_cache_cap(row_tokens: impl IntoIterator<Item = usize>) -> usize {
    row_tokens.into_iter().max().unwrap_or(1).max(
        usize::try_from(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF)
            .unwrap_or(usize::MAX),
    )
}

/// Prototype, default off: persistent target cache of a ragged linear batch
/// (rows at different context lengths). Built by copying each row's target
/// cache into one batched cache; scattered back when membership changes.
#[doc(hidden)]
pub struct DFlash2RaggedBatchCache {
    target: Vec<LayerCache>,
    batch_size: usize,
}

/// Prototype, default off: per-window timings of a ragged linear batch
/// window. With `IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_STAGES=1` the stage
/// boundaries synchronize (draft, verify, head, commit attributable);
/// without it only `window_us` is meaningful.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize)]
pub struct DFlash2RaggedWindowTiming {
    pub rows: usize,
    pub positions: Vec<usize>,
    pub accepted: Vec<usize>,
    pub emitted: Vec<usize>,
    pub cache_build_us: u64,
    pub stages: Vec<(&'static str, u64)>,
    pub window_us: u64,
    /// Uptime clock (ns) at the window's start and end, for aligning with
    /// MLX's diagnostic per-primitive GPU timing.
    pub start_uptime_ns: u64,
    pub end_uptime_ns: u64,
}

/// Uptime clock in ns (the clock Metal GPU timestamps use).
fn uptime_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid out-pointer for the clock read.
    unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) };
    u64::try_from(ts.tv_sec).unwrap_or(0) * 1_000_000_000 + u64::try_from(ts.tv_nsec).unwrap_or(0)
}

impl DFlash2RaggedBatchCache {
    /// Copy the batched target cache back into the rows (in row order).
    pub fn scatter_to_rows<M: DFlash2Target>(
        &self,
        rows: &mut [&mut DFlash2TextGenerationStream<'_, M>],
    ) -> Result<()> {
        anyhow::ensure!(
            rows.len() == self.batch_size,
            "ragged cache width {} cannot address {} rows",
            self.batch_size,
            rows.len()
        );
        for (batch_row, row) in rows.iter_mut().enumerate() {
            // The row's own cache was released while the group owned its
            // state; rebuild it at the row's capacity.
            row.target_cache =
                row.model
                    .make_cache(1, row.target_cache_cap, row.model.cache_dtype())?;
            ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                &mut row.target_cache,
                &self.target,
                0,
                batch_row,
            )?;
        }
        stage_barrier_row_caches(rows)
    }
}

/// Replace each row's (now stale) target cache with an empty one while a
/// ragged group owns the rows' state, so the state is not held twice.
fn release_row_target_caches<M: DFlash2Target>(
    rows: &mut [&mut DFlash2TextGenerationStream<'_, M>],
) -> Result<()> {
    for row in rows.iter_mut() {
        row.target_cache = row.model.make_cache(1, 1, row.model.cache_dtype())?;
    }
    Ok(())
}

/// Diagnostic-only: with `IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_STAGES=1`, make a
/// scatter's copies land in the scatter (evaluate and synchronize the rows'
/// caches). A no-op otherwise.
fn stage_barrier_row_caches<M: DFlash2Target>(
    rows: &[&mut DFlash2TextGenerationStream<'_, M>],
) -> Result<()> {
    if !window_stages_enabled() {
        return Ok(());
    }
    let arrays: Vec<&Array> = rows
        .iter()
        .flat_map(|row| row.target_cache.iter())
        .flat_map(LayerCache::diagnostic_buffers)
        .collect();
    mlx::transforms::eval(&arrays)?;
    mlx::transforms::synchronize()?;
    Ok(())
}

pub(crate) struct DFlash2TensorBatchCache {
    target: Vec<LayerCache>,
    draft: DFlash2DraftCache,
    batch_size: usize,
}

impl DFlash2TensorBatchCache {
    fn ensure_row_width<M: DFlash2Target>(
        &self,
        rows: &[&mut DFlash2TextGenerationStream<'_, M>],
    ) -> Result<()> {
        anyhow::ensure!(
            rows.len() == self.batch_size,
            "DFlash2 tensor cache width {} cannot address {} rows",
            self.batch_size,
            rows.len()
        );
        Ok(())
    }

    /// Keep each stream's lightweight draft-cache position view aligned with
    /// the authoritative persistent tensor cache. Target KV remains owned by
    /// the tensor group until it is scattered, so this does not dismantle the
    /// persistent B=N execution state between windows.
    fn sync_draft_rows<M: DFlash2Target>(
        &self,
        rows: &mut [&mut DFlash2TextGenerationStream<'_, M>],
    ) -> Result<()> {
        self.ensure_row_width(rows)?;
        let target = StreamOrDevice::default();
        for (batch_row, row) in rows.iter_mut().enumerate() {
            row.draft_cache = self.draft.row_on(batch_row, target)?;
        }
        Ok(())
    }

    pub(crate) fn scatter_to_rows<M: DFlash2Target>(
        &self,
        rows: &mut [&mut DFlash2TextGenerationStream<'_, M>],
    ) -> Result<()> {
        self.ensure_row_width(rows)?;
        let target = StreamOrDevice::default();
        for (batch_row, row) in rows.iter_mut().enumerate() {
            ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                &mut row.target_cache,
                &self.target,
                0,
                batch_row,
            )?;
            row.draft_cache = self.draft.row_on(batch_row, target)?;
        }
        stage_barrier_row_caches(rows)
    }
}

/// Prompt lengths of the startup warmup: one per row class of the
/// shape-specialized kernels a single request's prompt reaches (M5 affine4
/// row variants up to 128 rows, the fused decoder glue up to 64 tokens,
/// aligned and unaligned prefill tiles, longer prompts).
const STARTUP_WARMUP_PROMPT_LENGTHS: [usize; 11] =
    [12, 24, 40, 56, 72, 100, 128, 136, 200, 264, 520];
/// Prompt length of the extra warmup request when the Dense prefill MLPs
/// share full chunks with the Neural Engine (`DENSE_PREFILL_ANE_FFN_UNITS`)
/// or with `DFLASH2_STARTUP_FULL_CHUNK_WARMUP`: one full 2048-row chunk, so
/// the ANE program is compiled and loaded and the full-chunk kernels built
/// before serving.
const STARTUP_WARMUP_FULL_CHUNK_LENGTH: usize = 2100;
/// Prompt length of the extra warmup request when prefill projections take
/// the tiled GEMM (`DENSE_PREFILL_TILED_GEMM`) without the full-chunk
/// request: its full-tile kernel serves every prefill chunk of a multiple of
/// 128 rows past 128 (a full chunk included) and otherwise compiles inside
/// the first such prompt (~145 ms on M5 Max). The B1 scheduler prefills a
/// single-chunk prompt but its last token, so 257 tokens prefill 256 rows.
const STARTUP_WARMUP_ALIGNED_TILE_LENGTH: usize = 257;
/// Generated tokens per warmup request: the prefill, the first proposal over
/// the prompt context, first-token sampling and the first verify windows.
const STARTUP_WARMUP_NEW_TOKENS: usize = 4;
/// Ragged (B4) warmup: one group per batch width the actor forms on a
/// four-sequence server, rows at different context lengths, two linear
/// windows each. The batched draft and verify kernels are specialized to the
/// group's rows (a first budget-7 window of four rows compiled for ~0.5 s).
const STARTUP_WARMUP_RAGGED_WIDTHS: [usize; 3] = [4, 3, 2];
const STARTUP_WARMUP_RAGGED_LENGTHS: [usize; 4] = [40, 72, 100, 136];
const STARTUP_WARMUP_RAGGED_WINDOWS: usize = 2;
const STARTUP_WARMUP_RAGGED_NEW_TOKENS: usize = 48;

/// Prompt length and generated tokens of each sampler warmup request: a
/// first pick and a few verification windows.
const SAMPLER_WARMUP_PROMPT_LENGTH: u32 = 24;
const SAMPLER_WARMUP_NEW_TOKENS: usize = 12;

/// Runs one short synthetic request per kind of sampler through the B1
/// request pipeline before serving starts: the first pick and the window
/// acceptance build different kernels for a greedy request, for each
/// combination of filters and for penalties, and otherwise compile them
/// inside the first request that asks for one. Token ids are fixed and no
/// prefix cache is involved, so serving state is unchanged.
pub(crate) fn run_dflash2_sampler_warmup<M>(
    model: &M,
    draft: &DFlash2DraftModel,
    tokenizer: &Tokenizer,
    execution: DFlash2ExecutionOptions,
    prefill_chunk_size: usize,
) -> Result<()>
where
    M: DFlash2Target,
{
    use ironmlx_core::sampler::Sampler;
    let started = Instant::now();
    let samplers = [
        Sampler::greedy(),
        Sampler::greedy().with_repetition_penalty(1.1),
        Sampler::greedy().with_temperature(0.8),
        Sampler::greedy().with_temperature(0.8).with_top_p(0.9),
        Sampler::greedy().with_temperature(0.8).with_top_k(20),
        Sampler::greedy()
            .with_temperature(0.8)
            .with_top_k(20)
            .with_top_p(0.9),
        Sampler::greedy().with_temperature(0.8).with_min_p(0.05),
        Sampler::greedy()
            .with_temperature(0.8)
            .with_top_p(0.9)
            .with_repetition_penalty(1.1)
            .with_frequency_penalty(0.2)
            .with_presence_penalty(0.5),
    ];
    for (index, sampler) in samplers.iter().enumerate() {
        let request = GenerateRequest {
            priority: Default::default(),
            prompt_ids: (0..SAMPLER_WARMUP_PROMPT_LENGTH)
                .map(|i| 1000 + (i * 7919) % 50_000)
                .collect(),
            max_new_tokens: SAMPLER_WARMUP_NEW_TOKENS,
            sampler: *sampler,
            stop_token_ids: Vec::new(),
            prefill_chunk_size,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: ironmlx_lm::core::model_input::IMAGE_TOKEN_ID,
            constraint: None,
        };
        let mut stream = DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
            model,
            draft,
            tokenizer,
            request,
            execution,
            None,
            &|| false,
        )
        .with_context(|| format!("DFlash2 sampler warmup (sampler {index})"))?;
        while let Some(event) = stream.next_token()? {
            if event.finish_reason.is_some() {
                break;
            }
        }
    }
    mlx::clear_cache();
    tracing::info!(
        requests = samplers.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "DFlash2 sampler warmup finished"
    );
    Ok(())
}

/// M5 profile setting `DFLASH2_STARTUP_WARMUP`.
pub(crate) fn startup_warmup_requested() -> bool {
    ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DFLASH2_STARTUP_WARMUP)
}

/// Runs short synthetic single requests through the B1 request pipeline
/// before serving starts, so the Metal libraries and pipelines specialized to
/// a prompt-length class are compiled here instead of inside a request (a
/// new build's first compile of one costs up to ~240 ms). No prefix cache is
/// involved and the token ids are fixed, so serving state is unchanged.
pub(crate) fn run_dflash2_startup_warmup<M>(
    model: &M,
    draft: &DFlash2DraftModel,
    tokenizer: &Tokenizer,
    execution: DFlash2ExecutionOptions,
    prefill_chunk_size: usize,
) -> Result<()>
where
    M: DFlash2Target,
{
    let started = Instant::now();
    let full_chunk = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DENSE_PREFILL_ANE_FFN_UNITS,
    )
    .and_then(|v| v.parse::<usize>().ok())
    .is_some_and(|units| units > 0)
        || ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_STARTUP_FULL_CHUNK_WARMUP,
        );
    let aligned_tile = !full_chunk
        && ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DENSE_PREFILL_TILED_GEMM,
        );
    let lengths: Vec<usize> = STARTUP_WARMUP_PROMPT_LENGTHS
        .iter()
        .copied()
        .chain(full_chunk.then_some(STARTUP_WARMUP_FULL_CHUNK_LENGTH))
        .chain(aligned_tile.then_some(STARTUP_WARMUP_ALIGNED_TILE_LENGTH))
        .collect();
    let warmup_request = |length: usize, salt: u32, max_new_tokens: usize| GenerateRequest {
        priority: Default::default(),
        prompt_ids: (0..length as u32)
            .map(|i| 1000 + (i * 7919 + salt * 104_729) % 50_000)
            .collect(),
        max_new_tokens,
        sampler: ironmlx_core::sampler::Sampler::greedy(),
        stop_token_ids: Vec::new(),
        prefill_chunk_size,
        decode_cadence_mid_chunk_cap: 1,
        kv_cache_turboquant_bits: None,
        pixel_values: None,
        image_grid_thw: None,
        image_spatial_merge_size: 2,
        image_token_id: ironmlx_lm::core::model_input::IMAGE_TOKEN_ID,
        constraint: None,
    };
    for &length in &lengths {
        let request = warmup_request(length, 0, STARTUP_WARMUP_NEW_TOKENS);
        let mut stream = DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
            model,
            draft,
            tokenizer,
            request,
            execution,
            None,
            &|| false,
        )
        .with_context(|| format!("DFlash2 startup warmup ({length}-token prompt)"))?;
        while let Some(event) = stream.next_token()? {
            if event.finish_reason.is_some() {
                break;
            }
        }
    }
    let mut ragged_windows = 0;
    let ragged = ironmlx_core::m5_profile::flag(
        ironmlx_core::m5_profile::settings::DFLASH2_STARTUP_RAGGED_WARMUP,
    );
    for &width in STARTUP_WARMUP_RAGGED_WIDTHS.iter().filter(|_| ragged) {
        let mut streams = Vec::with_capacity(width);
        for (row, &length) in STARTUP_WARMUP_RAGGED_LENGTHS[..width].iter().enumerate() {
            let request = warmup_request(length, row as u32 + 1, STARTUP_WARMUP_RAGGED_NEW_TOKENS);
            streams.push(
                DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
                    model,
                    draft,
                    tokenizer,
                    request,
                    execution,
                    None,
                    &|| false,
                )
                .with_context(|| format!("DFlash2 startup ragged warmup (width {width})"))?,
            );
        }
        if streams[0].ragged_draft_budget().is_none() {
            break;
        }
        let mut cache = None;
        for _ in 0..STARTUP_WARMUP_RAGGED_WINDOWS {
            for stream in &mut streams {
                while !stream.finished && !stream.pending_tokens.is_empty() {
                    stream.next_token_deferred()?;
                }
            }
            if streams
                .iter()
                .any(|stream| stream.finished || !stream.ragged_linear_eligible())
            {
                break;
            }
            let mut rows: Vec<&mut DFlash2TextGenerationStream<'_, M>> =
                streams.iter_mut().collect();
            let (batched, _) =
                DFlash2TextGenerationStream::fill_ragged_linear_window_bn(&mut rows, cache.take())?;
            cache = Some(batched);
            ragged_windows += 1;
        }
        if let Some(batched) = cache {
            let mut rows: Vec<&mut DFlash2TextGenerationStream<'_, M>> =
                streams.iter_mut().collect();
            batched.scatter_to_rows(&mut rows)?;
        }
    }
    mlx::clear_cache();
    tracing::info!(
        requests = lengths.len(),
        ragged_windows,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "DFlash2 startup warmup finished"
    );
    Ok(())
}

/// The image half of a VL prefill: the vision encoder's rows for every
/// image-pad token in prompt order, the prompt's MRoPE positions and the
/// position delta of the tokens after it.
struct DFlash2VlPrompt {
    /// Vision rows of the images the prefill still reaches (`None` when the
    /// restored prefix covers every image).
    embeds: Option<Array>,
    positions: Array,
    rope_delta: i32,
    image_token_id: i32,
    consumed_rows: usize,
}

impl DFlash2VlPrompt {
    /// `None` for a text request. For a VL one resuming after `restored`
    /// prompt tokens, runs the vision encoder (which must be resident) over
    /// the images not entirely inside that prefix when `identity` pairs
    /// images with their pad runs, over every image otherwise.
    fn prepare<M: DFlash2Target>(
        model: &M,
        request: &GenerateRequest,
        identity: &PrefixFingerprint,
        restored: usize,
    ) -> Result<Option<Self>> {
        let (Some(pixels), Some(grids)) = (
            request.pixel_values.as_deref(),
            request.image_grid_thw.as_deref(),
        ) else {
            return Ok(None);
        };
        let ids: Vec<i32> = request.prompt_ids.iter().map(|&id| id as i32).collect();
        let token = request.image_token_id;
        let merge = request.image_spatial_merge_size;
        let (positions, rope_delta) = if model.dflash2_multi_axis_images() {
            (
                build_position_ids_vl(&ids, grids, token, merge)?,
                vl_rope_delta(&ids, grids, token, merge)?,
            )
        } else {
            (build_position_ids(0, i32::try_from(ids.len())?)?, 0)
        };
        let (first, consumed_rows) = match identity.uncached_images(restored) {
            Some(rest) => (rest.first, rest.rows_inside),
            None => (0, count_image_pad(&request.prompt_ids[..restored], token)),
        };
        let embeds = if first < grids.len() {
            let embeds = model.dflash2_vision_embeds_on(
                &pixels[first..],
                &grids[first..],
                StreamOrDevice::default(),
            )?;
            let rows = usize::try_from(embeds.shape().as_slice()[0])?;
            let pads = count_image_pad(&request.prompt_ids[restored..], token);
            anyhow::ensure!(
                rows == consumed_rows + pads,
                "DFlash2 image input has {rows} vision rows for {consumed_rows} restored and {pads} remaining image-pad tokens"
            );
            Some(embeds)
        } else {
            None
        };
        Ok(Some(Self {
            embeds,
            positions,
            rope_delta,
            image_token_id: token,
            consumed_rows,
        }))
    }

    /// Prefill forward of the chunk `ids` starting at `position`; its pad
    /// tokens take the next unconsumed vision rows.
    fn forward_chunk<M: DFlash2Target>(
        &mut self,
        model: &M,
        ids: &[u32],
        input: &Array,
        position: i32,
        cache: &mut [LayerCache],
        target_layer_ids: &[usize],
    ) -> Result<ironmlx_lm::models::dflash2::DFlash2TargetOutput> {
        let len = i32::try_from(ids.len())?;
        let positions = slice_pos_ids_axis2(&self.positions, position, position + len)?;
        let pads = count_image_pad(ids, self.image_token_id);
        if pads == 0 {
            return model.dflash2_forward_target_on(
                input,
                &positions,
                Some(cache),
                target_layer_ids,
                DFlash2TargetForwardMode::Prefill,
                StreamOrDevice::default(),
            );
        }
        let embeds = self
            .embeds
            .as_ref()
            .ok_or_else(|| anyhow!("DFlash2 VL prefill reached image pads without vision rows"))?;
        let rows = slice_vision_embeds_rows(embeds, self.consumed_rows, self.consumed_rows + pads)?;
        self.consumed_rows += pads;
        model.dflash2_forward_target_vl_on(
            input,
            &rows,
            self.image_token_id,
            &positions,
            Some(cache),
            target_layer_ids,
            StreamOrDevice::default(),
        )
    }

    /// The prompt's MRoPE delta, once every vision row was consumed.
    fn finish(self) -> Result<i32> {
        let rows = match self.embeds.as_ref() {
            Some(embeds) => usize::try_from(embeds.shape().as_slice()[0])?,
            None => 0,
        };
        anyhow::ensure!(
            self.consumed_rows == rows,
            "DFlash2 VL prefill consumed {} of {rows} vision rows",
            self.consumed_rows
        );
        Ok(self.rope_delta)
    }
}

impl<'m, M> DFlash2TextGenerationStream<'m, M>
where
    M: DFlash2Target,
{
    pub(crate) fn validate_request(
        model: &M,
        draft: &DFlash2DraftModel,
        request: &GenerateRequest,
        block_size: usize,
    ) -> Result<()> {
        match (
            request.pixel_values.as_deref(),
            request.image_grid_thw.as_deref(),
        ) {
            (None, None) => {}
            _ if !model.dflash2_supports_images() => {
                return Err(anyhow::Error::new(DFlash2RequestError::VisionUnsupported));
            }
            (Some(pixels), Some(grids)) if !grids.is_empty() && pixels.len() == grids.len() => {}
            _ => {
                return Err(anyhow!(
                    "DFlash2 image input needs one pixel array per image grid"
                ))
            }
        }
        if request.prompt_ids.is_empty() {
            return Err(anyhow::Error::new(DFlash2RequestError::EmptyPrompt));
        }
        if request.max_new_tokens == 0 {
            return Err(anyhow::Error::new(DFlash2RequestError::ZeroMaxNewTokens));
        }
        if request.kv_cache_turboquant_bits.is_some() {
            return Err(anyhow::Error::new(
                DFlash2RequestError::TurboQuantUnsupported,
            ));
        }
        let checkpoint_block_size = usize::try_from(draft.config().dflash_config.block_size)?;
        if !(2..=checkpoint_block_size).contains(&block_size) {
            return Err(anyhow!(
                "DFlash2 runtime block_size {block_size} must be in [2, checkpoint block_size={checkpoint_block_size}]"
            ));
        }
        Ok(())
    }

    pub fn new_text_only(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        request: GenerateRequest,
        block_size: usize,
    ) -> Result<Self> {
        Self::new_text_only_with_options(
            model,
            draft,
            tokenizer,
            request,
            block_size,
            DFlash2P2Options::default(),
        )
    }

    pub fn new_text_only_with_options(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        mut request: GenerateRequest,
        block_size: usize,
        options: DFlash2P2Options,
    ) -> Result<Self> {
        let options = options.validate()?;
        if options.position_keyed_sampling {
            request.sampler = request.sampler.with_position_keyed_v1();
        }
        Self::new_text_only_with_prefill_execution(
            model,
            draft,
            tokenizer,
            request,
            block_size,
            options,
            DFlash2PrefillContext {
                execution: DFlash2PrefillExecution::GenerationStream,
                cold_single_prefill: false,
                prefix_cache: None,
                is_cancelled: None,
                between_chunks: None,
            },
        )
    }

    pub(crate) fn new_scheduler_b1_text_only_with_cancellation(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        request: GenerateRequest,
        execution: DFlash2ExecutionOptions,
        prefix_cache: Option<(&mut DFlash2PrefixCache, &str)>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Self> {
        Self::new_scheduler_b1_text_only_beside(
            model,
            draft,
            tokenizer,
            request,
            execution,
            prefix_cache,
            is_cancelled,
            None,
        )
    }

    /// [`Self::new_scheduler_b1_text_only_with_cancellation`] that runs
    /// `between_chunks` before each prefill chunk.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_scheduler_b1_text_only_beside<'a>(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        request: GenerateRequest,
        execution: DFlash2ExecutionOptions,
        prefix_cache: Option<(&'a mut DFlash2PrefixCache, &'a str)>,
        is_cancelled: &'a dyn Fn() -> bool,
        between_chunks: Option<&'a mut DFlash2BetweenChunks<'a>>,
    ) -> Result<Self> {
        let options = execution.p2.validate()?;
        // Single-graph prefill is qualified only with the M5 affine4 target
        // routes (dense, and the MoE projections), and it needs the whole
        // prompt in one pass: without a prefix cache it always applies; with
        // one it applies only to a cold miss (nothing restored). A restored
        // prefix keeps the chunked scheduler prefill for the remainder.
        let fingerprint = model.dflash2_execution_fingerprint();
        let single_prefill = ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_SINGLE_PREFILL,
        ) && (fingerprint.contains("experimental-m5-affine4")
            || fingerprint.contains("projections=m5-affine4"));
        // A target may ask for the same of every prompt nothing is restored for.
        let single_prefill = single_prefill || model.dflash2_unsplit_cold_prefill();
        let cold_single_prefill = single_prefill && prefix_cache.is_some();
        // Use the same chunks as Inkling's ordinary target prefill, which
        // projects the first token from the last row of the final chunk.
        let single_prefill =
            (single_prefill || model.prefers_unsplit_b1_prefill()) && prefix_cache.is_none();
        let mut request = request;
        if options.position_keyed_sampling {
            request.sampler = request.sampler.with_position_keyed_v1();
        }
        Self::new_text_only_with_prefill_execution(
            model,
            draft,
            tokenizer,
            request,
            execution.block_size,
            options,
            DFlash2PrefillContext {
                execution: if single_prefill {
                    DFlash2PrefillExecution::GenerationStream
                } else {
                    DFlash2PrefillExecution::SchedulerB1
                },
                cold_single_prefill,
                prefix_cache,
                is_cancelled: Some(is_cancelled),
                between_chunks,
            },
        )
    }

    /// Construct an equal-length scheduler batch with one target prefill graph.
    ///
    /// The batched path deliberately preserves the scheduler B1 `[N - 1] + [1]`
    /// prefill morphology. Quantized projections are isolated per batch row by
    /// the target implementation, so each resulting stream starts from the same
    /// target hidden state, logits, and cache state as its B1 counterpart.
    pub(crate) fn new_scheduler_bn_text_only_with_cancellation(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        requests: Vec<GenerateRequest>,
        block_size: usize,
        options: DFlash2P2Options,
        is_cancelled: &dyn Fn(usize) -> bool,
    ) -> Result<Vec<Self>> {
        let options = options.validate()?;
        anyhow::ensure!(
            requests.len() > 1,
            "DFlash2 batched prefill requires at least two requests"
        );
        let mut requests = requests;
        if options.position_keyed_sampling {
            for request in &mut requests {
                request.sampler = request.sampler.with_position_keyed_v1();
            }
        }
        for (index, request) in requests.iter().enumerate() {
            Self::validate_request(model, draft, request, block_size)?;
            anyhow::ensure!(
                request.pixel_values.is_none(),
                "DFlash2 batched prefill takes text-only requests; an image request prefills alone"
            );
            ensure_dflash2_request_not_cancelled(Some(&|| is_cancelled(index)))?;
        }

        let batch_size = requests.len();
        let batch_size_i32 = i32::try_from(batch_size)?;
        let prompt_len = requests[0].prompt_ids.len();
        anyhow::ensure!(
            requests
                .iter()
                .all(|request| request.prompt_ids.len() == prompt_len),
            "DFlash2 batched prefill requires equal prompt lengths"
        );
        let requested_chunk_size = requests[0].prefill_chunk_size;
        anyhow::ensure!(
            requests
                .iter()
                .all(|request| request.prefill_chunk_size == requested_chunk_size),
            "DFlash2 batched prefill requires equal prefill chunk sizes"
        );

        let prompt_len_i32 = i32::try_from(prompt_len).context("DFlash2 prompt is too long")?;
        let cap = requests
            .iter()
            .map(|request| {
                dflash2_target_cache_tokens(
                    request.prompt_ids.len(),
                    request.max_new_tokens,
                    block_size,
                    options.tree_max_nodes,
                )
            })
            .max()
            .unwrap_or(1);
        let cap =
            i32::try_from(cap)?.max(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF);
        let mut batched_target_cache =
            model.make_cache(batch_size_i32, cap, model.cache_dtype())?;
        #[cfg(any(test, feature = "test-support"))]
        {
            batched_target_cache =
                diagnostic_construction_cache(batched_target_cache, batch_size_i32)?;
        }
        let target_layer_ids = &draft.config().dflash_config.target_layer_ids;
        let context_limit = draft.config().sliding_window - 1;
        let prefill_started = Instant::now();
        let mut context_hidden: Option<Array> = None;
        let mut last_hidden: Option<Array> = None;
        let mut position = 0_i32;
        let prefill_key = crate::core::playback_priority::new_prefill();

        while position < prompt_len_i32 {
            for index in 0..batch_size {
                ensure_dflash2_request_not_cancelled(Some(&|| is_cancelled(index)))?;
            }
            let remaining = prompt_len_i32 - position;
            let chunk_len = dflash2_prefill_chunk_len(
                remaining,
                requested_chunk_size,
                position,
                DFlash2PrefillExecution::SchedulerB1,
            );
            crate::core::playback_priority::before_prefill_chunk(
                prefill_key,
                position as usize,
                batch_size * chunk_len as usize,
                &|| (0..batch_size).all(&is_cancelled),
            );
            let start = position as usize;
            let stop = start + chunk_len as usize;
            let mut flat = Vec::with_capacity(batch_size * chunk_len as usize);
            for request in &requests {
                flat.extend_from_slice(&request.prompt_ids[start..stop]);
            }
            let input: Array = (&flat[..], &[batch_size_i32, chunk_len][..]).try_into()?;
            let position_ids = build_position_ids(position, chunk_len)?;
            let position_ids = mlx::ops::shape::broadcast_to(
                &position_ids,
                &[3_i32, batch_size_i32, chunk_len][..],
            )?;
            let output = model.dflash2_forward_target_on(
                &input,
                &position_ids,
                Some(&mut batched_target_cache),
                target_layer_ids,
                DFlash2TargetForwardMode::Prefill,
                StreamOrDevice::default(),
            )?;
            context_hidden = Some(retain_context_tail_batched(
                context_hidden.as_ref(),
                &output.context_hidden,
                context_limit,
                StreamOrDevice::default(),
            )?);
            last_hidden = Some(slice_sequence_position_batched(
                &output.hidden,
                output.hidden.shape_at(1) - 1,
                StreamOrDevice::default(),
            )?);
            mlx::transforms::eval(&[
                context_hidden
                    .as_ref()
                    .expect("batched DFlash2 context is present"),
                last_hidden
                    .as_ref()
                    .expect("batched DFlash2 final hidden is present"),
            ])?;
            position += chunk_len;
        }

        let context_hidden =
            context_hidden.ok_or_else(|| anyhow!("DFlash2 batched prefill produced no context"))?;
        let last_hidden =
            last_hidden.ok_or_else(|| anyhow!("DFlash2 batched prefill produced no hidden"))?;
        let retained_len = sequence_len_batched(&context_hidden)?;
        let initial_offset = prompt_len_i32
            .checked_sub(retained_len)
            .ok_or_else(|| anyhow!("DFlash2 retained context exceeds prompt length"))?;
        let prefill_us = elapsed_us(prefill_started);
        let mut streams = Vec::with_capacity(batch_size);

        for (batch_row, request) in requests.into_iter().enumerate() {
            ensure_dflash2_request_not_cancelled(Some(&|| is_cancelled(batch_row)))?;
            let row_context =
                slice_batch_row(&context_hidden, batch_row, StreamOrDevice::default())?;
            let row_last_hidden =
                slice_batch_row(&last_hidden, batch_row, StreamOrDevice::default())?;
            let first_logits =
                model.dflash2_project_hidden_on(&row_last_hidden, StreamOrDevice::default())?;
            mlx::transforms::eval(&[&first_logits, &row_context])?;

            let mut target_cache = model.make_cache(1, cap, model.cache_dtype())?;
            ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                &mut target_cache,
                &batched_target_cache,
                0,
                batch_row,
            )?;
            let mut prng_state = mlx::random::key(request.sampler.seed)?;
            let mut constraint = request
                .constraint
                .as_ref()
                .map(|plan| plan.start_session())
                .transpose()?;
            let first_token = sample_initial_token(
                &first_logits,
                request.sampler,
                &request.prompt_ids,
                &mut prng_state,
                &mut constraint,
            )?;
            commit_constraint_token(&mut constraint, first_token)?;
            let mut draft_cache = draft.make_cache(initial_offset)?;
            draft_cache.note_tokens(model, &request.prompt_ids)?;
            let mut history = request.prompt_ids.clone();
            history.push(first_token);
            let mut pending_tokens = VecDeque::new();
            pending_tokens.push_back(first_token);
            let verify_capabilities =
                qualification_verify_capabilities(model.dflash2_verify_capabilities())?;
            let max_draft_tokens = verify_capabilities
                .max_draft_tokens(1)
                .unwrap_or(0)
                .min(block_size - 1);
            anyhow::ensure!(
                max_draft_tokens > 0,
                "DFlash2 verify profile {} has no certified B1 speculative width",
                verify_capabilities.profile
            );
            streams.push(Self {
                model,
                draft,
                target_cache,
                draft_cache,
                history,
                request,
                pending_tokens,
                detok: tokenizer.decode_stream(true),
                pending_context_hidden: row_context,
                first_accept: None,
                pending_tree_commit: None,
                verify_capabilities,
                m1: None,
                draft_policy: DFlash2DraftBudgetPolicy::with_memory(
                    DFlash2BudgetPolicyKind::resolve(
                        model.dflash2_window_cost_budget_policy(),
                        options.tree_max_nodes > 0,
                    )?,
                    max_draft_tokens,
                    policy_domain(model, draft),
                )
                .with_sequential_calibration(model.dflash2_sequential_verify_cost())
                .with_verify_tile_width(model.dflash2_verify_tile_width()),
                dspark_policy: None,
                chained: None,
                lookup: Default::default(),
                lookup_trust: 0.5,
                lookup_streak: 0,
                sample_key: None,
                path_policy: model
                    .dflash2_path_width_policy()
                    .then(PathWidthPolicy::default),
                experimental_fixed_budget: experimental_fixed_budget(max_draft_tokens)?,
                confidence_verify: confidence_verify(max_draft_tokens)?,
                ragged_budget: ragged_group_budget(max_draft_tokens)?,
                ragged_solo_budget: ragged_solo_budget(max_draft_tokens)?,
                adaptive_group_cost: super::dflash2_group_cost::enabled(
                    model.dflash2_group_cost_policy(),
                )?,
                prng_state,
                block_size,
                emitted_new_tokens: 0,
                finished: false,
                prefill_us,
                generation_started: Instant::now(),
                counters: DFlash2Counters::default(),
                constraint,
                prefix_cache_hit_tokens: 0,
                prefix_cache_saved_tokens: 0,
                target_cache_cap: cap,
                p2_options: options,
                rope_delta: 0,
            });
        }
        Ok(streams)
    }

    fn new_text_only_with_prefill_execution(
        model: &'m M,
        draft: &'m DFlash2DraftModel,
        tokenizer: &'m Tokenizer,
        request: GenerateRequest,
        block_size: usize,
        p2_options: DFlash2P2Options,
        prefill: DFlash2PrefillContext<'_>,
    ) -> Result<Self> {
        let DFlash2PrefillContext {
            execution: prefill_execution,
            cold_single_prefill,
            prefix_cache,
            is_cancelled,
            mut between_chunks,
        } = prefill;
        Self::validate_request(model, draft, &request, block_size)?;
        ensure_dflash2_request_not_cancelled(is_cancelled)?;
        let mut request = request;
        let (mut prefix_cache, prefix_fingerprint) = match prefix_cache {
            Some((cache, fingerprint)) => (Some(cache), fingerprint),
            None => (None, "generation-stream-no-prefix-cache"),
        };
        // Image-pad tokens do not tell two images apart: an image prompt's
        // artifacts are keyed by the images each boundary covers as well.
        let prefix_identity = if prefix_cache.is_some() {
            PrefixFingerprint::for_request(
                &request.prompt_ids,
                request.pixel_values.as_deref(),
                request.image_grid_thw.as_deref(),
                request.image_token_id,
                request.image_spatial_merge_size,
            )?
        } else {
            PrefixFingerprint::text()
        };
        let prefix_key = |len: usize| match prefix_identity.at(len) {
            Some(images) => format!("{prefix_fingerprint};{images}"),
            None => prefix_fingerprint.to_owned(),
        };

        let prompt_len = request.prompt_ids.len();
        // Resolve before prefill only for a bound M1 pair. Other lanes keep
        // the previous order of input, prefill and policy validation.
        let m1_eligible = block_size == 8
            && p2_options.tree_max_nodes == 0
            && request.sampler.is_greedy()
            && !request.sampler.uses_position_keyed_v1()
            && request.pixel_values.is_none()
            && request.image_grid_thw.is_none()
            && request.constraint.is_none()
            && model
                .dflash2_m1_paged()
                .is_some_and(|pair| pair.bound_to(draft));
        let resolve_settings = || -> Result<_> {
            let verify_capabilities =
                qualification_verify_capabilities(model.dflash2_verify_capabilities())?;
            let max_draft_tokens = verify_capabilities
                .max_draft_tokens(1)
                .unwrap_or(0)
                .min(block_size - 1);
            anyhow::ensure!(
                max_draft_tokens > 0,
                "DFlash2 verify profile {} has no certified B1 speculative width",
                verify_capabilities.profile
            );
            let fixed = experimental_fixed_budget(max_draft_tokens)?;
            let confidence = confidence_verify(max_draft_tokens)?;
            let ragged = ragged_group_budget(max_draft_tokens)?;
            let solo = ragged_solo_budget(max_draft_tokens)?;
            Ok((
                verify_capabilities,
                max_draft_tokens,
                fixed,
                confidence,
                ragged,
                solo,
            ))
        };
        let early = m1_eligible.then(resolve_settings).transpose()?;
        let mut m1 =
            early
                .as_ref()
                .and_then(|(_, max_draft_tokens, fixed, confidence, ragged, solo)| {
                    (confidence.is_none()
                        && ragged.is_none()
                        && solo.is_none()
                        && std::env::var_os(super::dflash2_budget::BUDGET_POLICY_SETTING).is_none()
                        && fixed.is_none_or(|width| (1..=3).contains(&width)))
                    .then(|| {
                        super::qwen4_m1_budget::Budget::new(
                            prompt_len,
                            request.max_new_tokens,
                            *max_draft_tokens,
                            *fixed,
                        )
                    })
                });
        let m1_forward = m1.as_ref().and_then(|_| model.dflash2_m1_paged());
        // A saved prompt needs all taps, even for a short completion: a
        // future turn can resume with a larger budget or with sampling.
        let omit_taps = prefix_cache.is_none() && m1.as_ref().is_some_and(|b| b.stats.stopped);
        if let Some(b) = &mut m1 {
            b.stats.prefill_without_taps = omit_taps;
        }
        // A chat prompt's next turn shares it only up to its generation
        // suffix: the prefill ends a chunk there and saves that boundary.
        let turn_boundary = prefix_cache
            .as_deref()
            .and_then(|cache| cache.turn_reusable_len(&request.prompt_ids))
            .map(i32::try_from)
            .transpose()
            .context("DFlash2 prompt is too long")?;
        let cap = i32::try_from(dflash2_target_cache_tokens(
            prompt_len,
            request.max_new_tokens,
            block_size,
            p2_options.tree_max_nodes,
        ))
        .context("DFlash2 target cache capacity is too large")?
        .max(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF);
        let mut target_cache = model.make_cache(1, cap, model.cache_dtype())?;
        #[cfg(any(test, feature = "test-support"))]
        {
            target_cache = diagnostic_construction_cache(target_cache, 1)?;
        }
        let target_layer_ids: &[usize] = if omit_taps {
            &[]
        } else {
            &draft.config().dflash_config.target_layer_ids
        };
        let context_limit = draft.config().sliding_window - 1;
        let prefill_started = Instant::now();
        memory_phase_diagnostic("prefill_start", 0, prompt_len);
        let mut context_hidden: Option<Array> = None;
        let mut last_hidden: Option<Array> = None;
        let mut position = 0_i32;
        let mut prefix_cache_hit_tokens = 0_usize;
        // The artifact this request restored or last saved; the next save
        // shares its K/V.
        let mut prefix_lineage: Option<u64> = None;
        let prompt_len_i32 = i32::try_from(prompt_len).context("DFlash2 prompt is too long")?;
        let mut phases = PrefillPhaseDiagnostic::start();

        if let Some(cache) = prefix_cache.as_deref_mut() {
            let mut artifact = cache.load_longest(&request.prompt_ids, &prefix_key);
            PrefillPhaseDiagnostic::mark(&mut phases, "load", 0);
            // The disk store is used only for a longer prefix than the cache
            // holds.
            let cached = artifact
                .as_ref()
                .map(|artifact| (artifact.id, artifact.cached_len));
            let cached_len = cached.map_or(0, |(_, len)| len);
            let mut restored_from_disk = false;
            if let Some(stored) = cache.disk_candidate(&request.prompt_ids, &prefix_key, cached_len)
            {
                // A handle here would keep the cached prefix alive through
                // an eviction that makes room for the restore.
                drop(artifact.take());
                let cached_id = cached.map(|(id, _)| id);
                match cache.restore_from_disk(
                    &stored,
                    &mut target_cache,
                    cached_id,
                    &prefill_chunk_shortfall,
                ) {
                    Ok(restored) => {
                        tracing::info!(
                            tokens = restored.tokens,
                            bytes = stored.bytes,
                            "DFlash2 prefix restored from disk"
                        );
                        // The prefill resumes after this boundary and never
                        // saves it, so it is cached again here: the next turn
                        // finds it in memory, and this request's own saves
                        // share its K/V (as it shares the shorter cached
                        // prefix's, when that is still there).
                        let save = DFlash2PrefixSave {
                            token_ids: &request.prompt_ids[..restored.tokens],
                            fingerprint: &prefix_key,
                            role: DFlash2PrefixRole::Boundary,
                            target_cache: &target_cache,
                            context_hidden: &restored.context_tail,
                            last_hidden: &restored.last_hidden,
                            parent: cached_id,
                        };
                        match cache.insert(save, &prefix_save_shortfall) {
                            Ok(saved) => prefix_lineage = saved,
                            Err(error) => tracing::warn!(
                                cached_len = restored.cached_len,
                                error = %error,
                                "DFlash2 prefix restored from disk not cached again"
                            ),
                        }
                        position = restored.cached_len;
                        prefix_cache_hit_tokens = restored.tokens;
                        context_hidden = Some(restored.context_tail);
                        last_hidden = Some(restored.last_hidden);
                        restored_from_disk = true;
                    }
                    Err(error) => {
                        tracing::warn!(
                            cached_len = stored.cached_len,
                            error = %error,
                            "unusable DFlash2 prefix artifact removed from disk; falling back"
                        );
                        target_cache = model.make_cache(1, cap, model.cache_dtype())?;
                        // The cached prefix, if the restore left it.
                        artifact = cache.load_longest(&request.prompt_ids, &prefix_key);
                    }
                }
                PrefillPhaseDiagnostic::mark(&mut phases, "disk_restore", position);
            }
            if let Some(artifact) = artifact.filter(|_| !restored_from_disk) {
                let restore_result = artifact.restore_into(&mut target_cache);
                PrefillPhaseDiagnostic::mark(&mut phases, "restore_graph", artifact.cached_len);
                let restore_result = restore_result.and_then(|()| {
                    materialize_dflash2_target_cache_prefix(&target_cache, artifact.cached_len)?;
                    artifact.context_tail()
                });
                PrefillPhaseDiagnostic::mark(&mut phases, "materialize", artifact.cached_len);
                match restore_result {
                    Ok(context_tail) => {
                        position = artifact.cached_len;
                        prefix_lineage = Some(artifact.id);
                        prefix_cache_hit_tokens = artifact.token_ids.len();
                        context_hidden = Some(context_tail);
                        last_hidden = Some(artifact.last_hidden);
                    }
                    Err(error) => {
                        tracing::warn!(
                            cached_len = artifact.cached_len,
                            error = %error,
                            "invalid DFlash2 prefix artifact evicted; falling back to cold prefill"
                        );
                        cache
                            .invalidate(&artifact.token_ids, &prefix_key(artifact.token_ids.len()));
                        target_cache = model.make_cache(1, cap, model.cache_dtype())?;
                    }
                }
            }
        }
        PrefillPhaseDiagnostic::mark(&mut phases, "lookup", position);
        // The vision rows the prefill still reaches (after a restored prefix).
        let mut vl = DFlash2VlPrompt::prepare(
            model,
            &request,
            &prefix_identity,
            usize::try_from(position)?,
        )?;
        // A cold miss computes the whole prompt like a request without a
        // prefix cache; its saved artifacts come from that same pass.
        let prefill_execution = if cold_single_prefill && position == 0 {
            DFlash2PrefillExecution::GenerationStream
        } else {
            prefill_execution
        };

        let mut inkling_first_logits = None;
        // The longest position of this prompt the prefix cache holds.
        let mut prefix_cache_saved_tokens = 0;
        let mut cached_position = position;
        // The longest position of this prompt the disk store was given.
        let mut stored_position = position;
        let prefill_chunk_size =
            model.dflash2_prefill_chunk_tokens(request.prefill_chunk_size, prompt_len);
        let prefill_key = crate::core::playback_priority::new_prefill();
        while position < prompt_len_i32 {
            // Experimental, default off: at each bulk chunk boundary release
            // cached buffers sized for the previous chunk (attention scores
            // grow with KV and are never reused), so a raised MLX cache
            // ceiling retains only the current chunk's buffers.
            if position > 0
                && prompt_len_i32 - position > 128
                && prefill_chunk_cache_reset_requested()
            {
                mlx::clear_cache();
            }
            if is_cancelled.is_some_and(|is_cancelled| is_cancelled()) {
                // The client went away. What this prefill computed is kept
                // as a position its retry resumes from, like a whole prompt:
                // anything the retry saves supersedes it.
                if let (Some(cache), Some(context), Some(hidden), true) = (
                    prefix_cache.as_deref_mut(),
                    context_hidden.as_ref(),
                    last_hidden.as_ref(),
                    position > cached_position,
                ) {
                    let stop = usize::try_from(position)?;
                    let save = DFlash2PrefixSave {
                        token_ids: &request.prompt_ids[..stop],
                        fingerprint: &prefix_key,
                        role: DFlash2PrefixRole::Prompt { reusable_len: stop },
                        target_cache: &target_cache,
                        context_hidden: context,
                        last_hidden: hidden,
                        parent: prefix_lineage,
                    };
                    match cache.insert(save, &prefix_save_shortfall) {
                        Ok(Some(_)) => tracing::info!(
                            cached_len = stop,
                            prompt_tokens = prompt_len,
                            "DFlash2 cancelled prefill kept for its retry"
                        ),
                        Ok(None) => {}
                        Err(error) => tracing::warn!(
                            cached_len = stop,
                            error = %error,
                            "DFlash2 cancelled prefill not kept"
                        ),
                    }
                }
                return Err(dflash2_prefill_cancelled(
                    position,
                    prompt_len,
                    prefix_cache_hit_tokens,
                ));
            }
            let beside = match between_chunks.as_deref_mut() {
                Some(between_chunks) => between_chunks(prefix_cache.as_deref_mut())?,
                None => false,
            };
            // A prompt of one chunk stays whole: split, its halves pay the
            // chunk's fixed work twice for a wait that is short either way.
            let prefill_chunk_size =
                if beside && request.prefill_chunk_size > 0 && prompt_len > prefill_chunk_size {
                    prefill_chunk_size.min(request.prefill_chunk_size)
                } else {
                    prefill_chunk_size
                };
            let chunk_len = dflash2_next_prefill_chunk_len(
                &request.prompt_ids,
                position,
                prefill_chunk_size,
                prefill_execution,
                turn_boundary,
                vl.as_ref().map(|vl| vl.image_token_id),
                model.requires_row_isolated_multimodal_prefill(),
            );
            crate::core::playback_priority::before_prefill_chunk(
                prefill_key,
                position as usize,
                chunk_len as usize,
                &|| is_cancelled.is_some_and(|is_cancelled| is_cancelled()),
            );
            let start = position as usize;
            let stop = start + chunk_len as usize;
            // A cold prefill's first chunk also allocates the target cache.
            let cache_allocation_bytes = if position == 0 {
                model
                    .dflash2_target_cache_cost()
                    .request_bytes(usize::try_from(cap)?)
            } else {
                0
            };
            if let Some(cache) = prefix_cache.as_deref_mut() {
                cache.make_room_for_prefill_chunk(
                    chunk_len as usize,
                    stop,
                    cache_allocation_bytes,
                    prefix_lineage,
                    &prefill_chunk_shortfall,
                );
            }
            // Dense and linear target state is materially larger than an
            // ordinary paged-KV prefix entry. Retain the exact full prompt and
            // one shorter boundary instead of every cumulative prefill chunk:
            // a chat prompt's turn boundary (what its next turn shares), else
            // the last reusable chunk boundary. This preserves exact-repeat,
            // follow-up-turn and appended-text reuse without multiplying
            // resident memory by the chunk count.
            let cache_this_boundary = match turn_boundary {
                Some(boundary) => {
                    let stop = position + chunk_len;
                    stop == boundary || stop == prompt_len_i32
                }
                None => should_cache_dflash2_prefill_boundary(
                    prompt_len_i32,
                    position,
                    chunk_len,
                    prefill_chunk_size,
                    prefill_execution,
                ),
            };
            let stored_stretch = |len: i32| {
                super::dflash2_prefix_store::stored_boundary_stretch(
                    usize::try_from(len).unwrap_or(0),
                    prompt_len,
                )
            };
            let keeps_boundary = prefix_cache.as_deref().is_some_and(|cache| {
                cache_this_boundary
                    || (cache.stores_on_disk()
                        && stored_stretch(stop as i32) != stored_stretch(stored_position))
            });
            mlx::memory::begin_peak_window();
            let active_before_chunk = mlx::memory::snapshot().active_bytes;
            let input: Array =
                (&request.prompt_ids[start..stop], &[1_i32, chunk_len][..]).try_into()?;
            // With more chunks to follow, no boundary kept here and no request
            // decoding beside the prompt, nothing needs this chunk finished
            // before the next is submitted: the target may leave its last
            // layers running while the host prepares that one.
            let wait_left = (stop != prompt_len
                && !keeps_boundary
                && !beside
                && m1_forward.is_none()
                && vl.is_none())
            .then(ironmlx_lm::models::dflash2::ChunkWaitLeftToCaller::enter);
            let output = match (m1_forward, vl.as_mut()) {
                (Some(pair), None) => pair.forward_m1(
                    DFlash2TargetForwardMode::Prefill,
                    &input,
                    &model.dflash2_prefill_positions(position, chunk_len)?,
                    &mut target_cache,
                    target_layer_ids,
                )?,
                (_, Some(vl)) => vl.forward_chunk(
                    model,
                    &request.prompt_ids[start..stop],
                    &input,
                    position,
                    &mut target_cache,
                    target_layer_ids,
                )?,
                (None, None) => model.dflash2_forward_target_on(
                    &input,
                    &model.dflash2_prefill_positions(position, chunk_len)?,
                    Some(&mut target_cache),
                    target_layer_ids,
                    DFlash2TargetForwardMode::Prefill,
                    StreamOrDevice::default(),
                )?,
            };
            drop(wait_left);
            let target = StreamOrDevice::default();
            let chunk_last =
                slice_sequence_position(&output.hidden, output.hidden.shape_at(1) - 1, target)?;
            if draft.is_inkling_dspark() {
                // Submit the same roots as the ordinary target before
                // materializing captured draft taps or convolution tails.
                if stop == prompt_len {
                    let logits = model.dflash2_project_hidden_on(&chunk_last, target)?;
                    mlx::transforms::eval(&[&logits])?;
                    inkling_first_logits = Some(logits);
                } else {
                    mlx::transforms::eval(&[&output.hidden])?;
                }
            }
            context_hidden = Some(if omit_taps {
                output.context_hidden
            } else {
                retain_context_tail(
                    context_hidden.as_ref(),
                    &output.context_hidden,
                    context_limit,
                    StreamOrDevice::default(),
                )?
            });
            last_hidden = Some(chunk_last);
            let retained = context_hidden
                .as_ref()
                .ok_or_else(|| anyhow!("DFlash2 prefill retained no target context"))?;
            let chunk_last_hidden = last_hidden
                .as_ref()
                .ok_or_else(|| anyhow!("DFlash2 prefill retained no final hidden"))?;
            // The chunk's GatedDelta conv windows (gathered tails) join the
            // evaluation: left lazy, each one keeps its chunk's whole conv
            // input alive until the next chunk reads it.
            let mut chunk_outputs: Vec<&Array> = target_cache
                .iter()
                .filter_map(|layer| match layer {
                    LayerCache::Linear(cache) => Some(cache.conv_state()),
                    _ => None,
                })
                .collect();
            chunk_outputs.extend([retained, chunk_last_hidden]);
            // A chunk with more to follow and nothing to keep of its boundary
            // does not wait for these tails: the GPU, idle by now, takes
            // milliseconds to run them and report back, and the next chunk's
            // first layers queue behind them either way.
            if stop == prompt_len || keeps_boundary {
                mlx::transforms::eval(&chunk_outputs)?;
            } else {
                mlx::transforms::async_eval(&chunk_outputs)?;
            }
            if let Some(cache) = prefix_cache.as_deref_mut() {
                cache.prefill_working_set.observe(
                    chunk_len as usize,
                    stop,
                    mlx::memory::peak_window_bytes()
                        .saturating_sub(active_before_chunk)
                        .saturating_sub(cache_allocation_bytes),
                );
            }
            PrefillPhaseDiagnostic::mark(&mut phases, "chunk", chunk_len);
            memory_phase_diagnostic("prefill_chunk_evaluated", position + chunk_len, prompt_len);
            if let (true, Some(cache)) = (cache_this_boundary, prefix_cache.as_deref_mut()) {
                let role = match turn_boundary {
                    Some(boundary) if stop as i32 != boundary => DFlash2PrefixRole::Prompt {
                        reusable_len: usize::try_from(boundary)?,
                    },
                    None if stop == prompt_len && !cache.whole_prompt_boundary => {
                        DFlash2PrefixRole::Prompt { reusable_len: stop }
                    }
                    _ => DFlash2PrefixRole::Boundary,
                };
                let save = DFlash2PrefixSave {
                    token_ids: &request.prompt_ids[..stop],
                    fingerprint: &prefix_key,
                    role,
                    target_cache: &target_cache,
                    context_hidden: retained,
                    last_hidden: chunk_last_hidden,
                    parent: prefix_lineage,
                };
                if role == DFlash2PrefixRole::Boundary {
                    stored_position = stop as i32;
                }
                match cache.insert_with_usage(save, &prefix_save_shortfall) {
                    Ok((Some(id), _)) => {
                        prefix_cache_saved_tokens = stop;
                        prefix_lineage = Some(id);
                        cached_position = stop as i32;
                        tracing::debug!(
                            cached_len = stop,
                            "DFlash2 cross-request prefix artifact saved"
                        );
                    }
                    Ok((None, true)) => prefix_cache_saved_tokens = stop,
                    Ok((None, false)) => {}
                    Err(error) => tracing::warn!(
                        cached_len = stop,
                        error = %error,
                        "DFlash2 cross-request prefix save skipped"
                    ),
                }
                PrefillPhaseDiagnostic::mark(&mut phases, "save", stop as i32);
            } else if let Some(cache) = prefix_cache
                .as_deref()
                .filter(|cache| cache.stores_on_disk())
            {
                // The store alone gets the first chunk boundary of every
                // stretch it keeps one for: a later prompt that rewinds into
                // this one restores it and recomputes a stretch at most.
                if stored_stretch(stop as i32) != stored_stretch(stored_position) {
                    let save = DFlash2PrefixSave {
                        token_ids: &request.prompt_ids[..stop],
                        fingerprint: &prefix_key,
                        role: DFlash2PrefixRole::Boundary,
                        target_cache: &target_cache,
                        context_hidden: retained,
                        last_hidden: chunk_last_hidden,
                        parent: prefix_lineage,
                    };
                    if cache.store_on_disk(&save, None, &prefix_save_shortfall) {
                        prefix_cache_saved_tokens = stop;
                    }
                    stored_position = stop as i32;
                    PrefillPhaseDiagnostic::mark(&mut phases, "store", stop as i32);
                }
            }
            position += chunk_len;
        }

        ensure_dflash2_request_not_cancelled(is_cancelled)?;

        let last_hidden =
            last_hidden.ok_or_else(|| anyhow!("DFlash2 prefill produced no hidden"))?;
        // Generated tokens continue after the prompt's MRoPE positions; the
        // pixels are not needed past the prefill.
        let rope_delta = match vl.take() {
            Some(vl) => vl.finish()?,
            None => 0,
        };
        // DSpark windows weigh each proposal against an ordinary step, and
        // keep doing so: image prompts, sampled and constrained requests take
        // them too, or the legacy budget settles on ordinary decoding for good
        // after a few windows. A sampled request needs the exact verify, whose
        // target tokens do not depend on the history (no penalties).
        let dspark_sampled = !request.sampler.is_greedy();
        let dspark_windows = draft.is_inkling_dspark()
            && (!dspark_sampled || !request.sampler.requires_sampling_history())
            && !request.sampler.uses_position_keyed_v1();
        request.pixel_values = None;
        let first_logits = match inkling_first_logits {
            Some(logits) => logits,
            None => model.dflash2_project_hidden_on(&last_hidden, StreamOrDevice::default())?,
        };
        let context_hidden =
            context_hidden.ok_or_else(|| anyhow!("DFlash2 prefill produced no target context"))?;
        // Keep the target's canonical logits graph identical to ordinary
        // generation. Evaluating the tap-concatenation as a co-root can alter
        // MLX fusion decisions in shared ancestors even though the values are
        // logically independent.
        mlx::transforms::eval(&[&first_logits])?;
        mlx::transforms::eval(&[&context_hidden])?;
        PrefillPhaseDiagnostic::mark(&mut phases, "first_logits", 1);
        PrefillPhaseDiagnostic::finish(
            phases,
            prefill_execution,
            prompt_len,
            prefix_cache_hit_tokens,
        );
        memory_phase_diagnostic("first_logits_evaluated", prompt_len_i32, prompt_len);
        ensure_dflash2_request_not_cancelled(is_cancelled)?;
        let prefill_us = elapsed_us(prefill_started);
        let generation_started = Instant::now();
        let mut prng_state = mlx::random::key(request.sampler.seed)?;
        let mut constraint = request
            .constraint
            .as_ref()
            .map(|plan| plan.start_session())
            .transpose()?;
        let first_token = sample_initial_token(
            &first_logits,
            request.sampler,
            &request.prompt_ids,
            &mut prng_state,
            &mut constraint,
        )?;
        commit_constraint_token(&mut constraint, first_token)?;
        let retained_len = sequence_len(&context_hidden)?;
        let initial_offset = prompt_len_i32
            .checked_sub(retained_len)
            .ok_or_else(|| anyhow!("DFlash2 retained context exceeds prompt length"))?;
        let mut draft_cache = draft.make_cache(initial_offset)?;
        draft_cache.note_tokens(model, &request.prompt_ids)?;

        let mut history = request.prompt_ids.clone();
        history.push(first_token);
        let mut pending_tokens = VecDeque::new();
        pending_tokens.push_back(first_token);

        let (verify_capabilities, max_draft_tokens, fixed, confidence, ragged, solo) = match early {
            Some(settings) => settings,
            None => resolve_settings()?,
        };
        let mut draft_policy = DFlash2DraftBudgetPolicy::with_memory(
            DFlash2BudgetPolicyKind::resolve(
                model.dflash2_window_cost_budget_policy(),
                p2_options.tree_max_nodes > 0,
            )?,
            max_draft_tokens,
            if m1.is_some() {
                None
            } else {
                policy_domain(model, draft)
            },
        )
        .with_sequential_calibration(model.dflash2_sequential_verify_cost())
        .with_verify_tile_width(model.dflash2_verify_tile_width());
        if draft.is_inkling_dspark() {
            draft_policy.start_inkling();
        }
        Ok(Self {
            model,
            draft,
            target_cache,
            draft_cache,
            history,
            request,
            pending_tokens,
            detok: tokenizer.decode_stream(true),
            pending_context_hidden: context_hidden,
            first_accept: None,
            pending_tree_commit: None,
            verify_capabilities,
            chained: None,
            lookup: Default::default(),
            lookup_trust: 0.5,
            lookup_streak: 0,
            sample_key: None,
            path_policy: (model.dflash2_path_width_policy()
                && p2_options.tree_max_nodes == 0
                && !draft.is_inkling_dspark())
            .then(PathWidthPolicy::default),
            dspark_policy: dspark_windows
                .then(|| DSparkWindowPolicy::resume_for(dspark_sampled, constraint.is_some())),
            draft_policy,
            m1: m1.map(Box::new),
            experimental_fixed_budget: fixed,
            confidence_verify: confidence,
            ragged_budget: ragged,
            ragged_solo_budget: solo,
            adaptive_group_cost: super::dflash2_group_cost::enabled(
                model.dflash2_group_cost_policy(),
            )?,
            prng_state,
            block_size,
            emitted_new_tokens: 0,
            finished: false,
            prefill_us,
            generation_started,
            counters: DFlash2Counters::default(),
            constraint,
            prefix_cache_hit_tokens,
            prefix_cache_saved_tokens,
            target_cache_cap: cap,
            p2_options,
            rope_delta,
        })
    }

    pub(crate) fn prefix_usage(&self) -> super::generation_types::CachedPromptTokens {
        let usage = super::generation_types::CachedPromptTokens::new(self.prefix_cache_hit_tokens);
        usage.record_save(self.prefix_cache_saved_tokens);
        usage
    }

    pub(crate) fn prefix_cache_hit_tokens(&self) -> usize {
        self.prefix_cache_hit_tokens
    }

    pub fn metrics(&self) -> DFlash2Metrics {
        let generation_us = elapsed_us(self.generation_started);
        let prompt_tokens = self.request.prompt_ids.len();
        let acceptance_rate = if self.counters.drafted_tokens == 0 {
            0.0
        } else {
            self.counters.accepted_draft_tokens as f64 / self.counters.drafted_tokens as f64
        };
        DFlash2Metrics {
            qwen4_m1: self.m1.as_ref().map(|m| m.stats),
            block_size: self.block_size,
            tree_max_nodes: self.p2_options.tree_max_nodes,
            experimental_tree_profile: ironmlx_lm::models::dflash2::experimental_tree_profile(),
            tree_proposal_width: if self.p2_options.tree_max_nodes > 0
                && ironmlx_lm::models::dflash2::experimental_tree_profile()
            {
                self.p2_options.tree_max_nodes.min(15) + 1
            } else {
                self.block_size
            },
            position_keyed_sampling: self.p2_options.position_keyed_sampling,
            sampled: self.request.sampler.temperature > 0.0,
            prompt_tokens,
            generated_tokens: self.emitted_new_tokens,
            windows: self.counters.windows,
            drafted_tokens: self.counters.drafted_tokens,
            accepted_draft_tokens: self.counters.accepted_draft_tokens,
            rollback_count: self.counters.rollback_count,
            ordinary_windows: self.counters.ordinary_windows,
            tree_windows: self.counters.tree_windows,
            tree_drafted_nodes: self.counters.tree_drafted_nodes,
            tree_fallback_linear_windows: self.counters.tree_fallback_linear_windows,
            tree_fallback_reason: self.counters.tree_fallback_reason,
            ragged_linear_windows: self.counters.ragged_linear_windows,
            ragged_ordinary_windows: self.counters.ragged_ordinary_windows,
            tree_to_ragged_switches: self.counters.tree_to_ragged_switches,
            ragged_to_tree_switches: self.counters.ragged_to_tree_switches,
            draft_budget_changes: self.counters.draft_budget_changes,
            current_draft_budget: self.current_draft_budget(),
            adaptive_acceptance_ewma: self.draft_policy.acceptance_ewma(),
            budget_policy: if self.experimental_fixed_budget.is_some() {
                "fixed"
            } else if self.m1.is_some() {
                "qwen4-m1-paged"
            } else if self.path_width_policy().is_some() {
                "path-width"
            } else {
                self.draft_policy.kind().name()
            },
            budget_windows: self.counters.budget_windows.clone(),
            budget_window_us: self.counters.budget_window_us.clone(),
            budget_probe_windows: self.counters.budget_probe_windows,
            budget_calibration_windows: self.counters.budget_calibration_windows,
            exact_sampling_windows: self.counters.exact_sampling.windows,
            exact_acceptance_draws: self.counters.exact_sampling.acceptance_draws,
            exact_residual_corrections: self.counters.exact_sampling.residual_corrections,
            exact_bonus_samples: self.counters.exact_sampling.bonus_samples,
            draft_build_us: self.counters.draft_build_us,
            draft_schedule_us: self.counters.draft_schedule_us,
            verify_build_us: self.counters.verify_build_us,
            projection_build_us: self.counters.projection_build_us,
            sampling_us: self.counters.sampling_us,
            verify_schedule_us: self.counters.verify_schedule_us,
            host_sync_us: self.counters.host_sync_us,
            rollback_us: self.counters.rollback_us,
            window_us: self.counters.window_us,
            prefill_us: self.prefill_us,
            generation_us,
            prompt_tps: rate_per_second(prompt_tokens, self.prefill_us),
            generation_tps: rate_per_second(self.emitted_new_tokens, generation_us),
            acceptance_rate,
            peak_memory_bytes: mlx::memory::snapshot().peak_bytes,
        }
    }

    pub fn next_token(&mut self) -> Result<Option<GenerateEvent>> {
        let event = self.next_token_deferred()?;
        if let Some(event) = event.as_ref() {
            if event.finish_reason.is_none() && self.pending_tokens.is_empty() {
                self.fill_next_window(event.token)?;
            }
        }
        Ok(event)
    }

    pub(crate) fn next_token_deferred(&mut self) -> Result<Option<GenerateEvent>> {
        self.next_token_deferred_with(true)
    }

    /// [`Self::next_token_deferred`] without the incremental detokenization:
    /// for callers that publish token ids only (the serving actor), which
    /// keeps the detokenizer off the per-window critical path.
    pub(crate) fn next_token_id_deferred(&mut self) -> Result<Option<GenerateEvent>> {
        self.next_token_deferred_with(false)
    }

    fn next_token_deferred_with(&mut self, detokenize: bool) -> Result<Option<GenerateEvent>> {
        if self.finished {
            return Ok(None);
        }
        let token = self
            .pending_tokens
            .pop_front()
            .ok_or_else(|| anyhow!("DFlash2 stream invariant: pending token queue is empty"))?;
        self.emitted_new_tokens += 1;
        let text = if detokenize {
            self.detok.step(token)?.unwrap_or_default()
        } else {
            String::new()
        };
        let finish_reason = if self.request.stop_token_ids.contains(&token) {
            Some("stop")
        } else if self.emitted_new_tokens >= self.request.max_new_tokens {
            Some("length")
        } else {
            None
        };
        if finish_reason == Some("length") {
            if let Some(constraint) = self.constraint.as_mut() {
                if constraint.requires_accepting_state_at_length() && !constraint.is_accepting()? {
                    self.finished = true;
                    return Err(anyhow!(
                        "max_new_tokens reached before constrained output became complete"
                    ));
                }
            }
        }
        if finish_reason.is_some() {
            self.finished = true;
            self.settle_target_cache()?;
            memory_phase_diagnostic(
                "generation_finished",
                i32::try_from(self.history.len()).unwrap_or(i32::MAX),
                self.request.prompt_ids.len(),
            );
        }
        Ok(Some(GenerateEvent {
            token,
            text,
            finish_reason,
        }))
    }

    pub(crate) fn tensor_batch_key(&self) -> Result<Option<DFlash2TensorBatchKey>> {
        if self.finished || !self.pending_tokens.is_empty() {
            return Ok(None);
        }
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        if remaining == 0 {
            return Ok(None);
        }
        let draft_len = self.current_draft_budget().min(remaining);
        let context_shape = self.pending_context_hidden.shape();
        let context_dims = context_shape.as_slice();
        anyhow::ensure!(
            context_dims.len() == 3 && context_dims[0] == 1,
            "DFlash2 pending context must be [1,S,H], got {context_dims:?}"
        );
        let (draft_processed, draft_retained) = self.draft_cache.position_signature()?;
        if draft_len > 0 {
            // A chained draft has already taken the pending context in.
            let pending = if self.chained.is_some() {
                0
            } else {
                context_dims[1]
            };
            anyhow::ensure!(
                draft_processed.checked_add(pending)
                    == Some(i32::try_from(self.history.len() - 1)?),
                "DFlash2 draft cache/context position mismatch: processed={draft_processed} retained={draft_retained} pending={} verify_start={} draft_len={draft_len}",
                context_dims[1],
                self.history.len() - 1,
            );
        }
        DFlash2VerifyPlan::build(&self.verify_capabilities, 1, draft_len)?;
        let verify_width = draft_len + 1;
        let supported_batch_widths = if draft_len == 0 {
            1_u64 << 1
        } else {
            self.verify_capabilities
                .supported_shapes
                .iter()
                .filter(|shape| {
                    shape.verify_width == verify_width && shape.batch_width < u64::BITS as usize
                })
                .fold(0_u64, |mask, shape| mask | (1_u64 << shape.batch_width))
        };
        Ok(Some(DFlash2TensorBatchKey {
            draft_len,
            verify_start: self.history.len() - 1,
            rope_delta: self.rope_delta,
            context_len: context_dims[1],
            draft_processed,
            draft_retained,
            supported_batch_widths,
            sampled: !self.request.sampler.is_greedy(),
        }))
    }

    pub(crate) fn pending_token_count(&self) -> usize {
        self.pending_tokens.len()
    }

    /// Whether the materialized first token can be published on its own,
    /// before any window: nothing published yet, exactly that token
    /// pending, and it does not end the request.
    pub(crate) fn first_token_publishable(&self) -> bool {
        !self.finished
            && self.emitted_new_tokens == 0
            && self.pending_tokens.len() == 1
            && self.request.max_new_tokens > 1
            && self
                .pending_tokens
                .front()
                .is_some_and(|token| !self.request.stop_token_ids.contains(token))
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn prompt_token_ids(&self) -> &[u32] {
        &self.request.prompt_ids
    }

    /// Token ids already handed to the actor for publication (popped from
    /// the pending queue), in order.
    pub(crate) fn published_token_ids(&self) -> &[u32] {
        let start = self.request.prompt_ids.len().min(self.history.len());
        let end = start
            .saturating_add(self.emitted_new_tokens)
            .min(self.history.len());
        &self.history[start..end]
    }

    /// Token capacity this row needs in a ragged batched target cache.
    pub(crate) fn ragged_cache_tokens(&self) -> usize {
        self.target_cache_tokens()
    }

    pub(crate) fn ragged_context_tokens(&self) -> usize {
        self.history.len().saturating_sub(1)
    }

    pub(crate) fn ragged_remaining_tokens(&self) -> usize {
        self.request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens)
    }

    /// Token capacity of this row's target cache, verify scratch included.
    pub(crate) fn target_cache_tokens(&self) -> usize {
        dflash2_target_cache_tokens(
            self.request.prompt_ids.len(),
            self.request.max_new_tokens,
            self.block_size,
            self.p2_options.tree_max_nodes,
        )
    }

    /// Tokens of committed context in the target cache: the prompt and
    /// every committed output token, published or pending.
    pub(crate) fn kv_context_tokens(&self) -> usize {
        self.history.len()
    }

    pub(crate) fn prompt_tokens(&self) -> usize {
        self.request.prompt_ids.len()
    }

    pub(crate) fn max_new_tokens(&self) -> usize {
        self.request.max_new_tokens
    }

    /// Positions one window may write past the committed context.
    pub(crate) fn verify_scratch_tokens(&self) -> usize {
        dflash2_verify_scratch_tokens(self.block_size, self.p2_options.tree_max_nodes)
    }

    /// Lower the output budget when K/V growth is refused. Every window
    /// sizes its draft from the remaining budget, so later windows stay
    /// within the K/V already charged and the row ends with `length`.
    pub(crate) fn shrink_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.request.max_new_tokens = self.request.max_new_tokens.min(max_new_tokens);
    }

    /// Whether the next window of this row may run as a ragged linear batch
    /// row: greedy, unconstrained, fixed positive draft budget, and enough
    /// remaining tokens for a full linear block. Other rows keep their own
    /// window path.
    /// Draft budget of this row in a ragged linear batch: the shared ragged
    /// budget when one is set (the Dense profile keeps a fixed budget of 7
    /// for single linear windows and verifies ragged rows at 3), otherwise
    /// the fixed budget.
    pub(crate) fn ragged_draft_budget(&self) -> Option<usize> {
        self.ragged_budget.or(self.experimental_fixed_budget)
    }

    /// Batch widths certified for this row's ragged verify width.
    pub(crate) fn ragged_supported_batch_widths(&self) -> u64 {
        let Some(draft_len) = self.ragged_draft_budget() else {
            return 0;
        };
        let verify_width = draft_len + 1;
        self.verify_capabilities
            .supported_shapes
            .iter()
            .filter(|shape| {
                shape.verify_width == verify_width && shape.batch_width < u64::BITS as usize
            })
            .fold(0_u64, |mask, shape| mask | (1_u64 << shape.batch_width))
    }

    /// Whether the next window may run as a one-token row of a ragged
    /// multi-request decode: greedy, nothing pending (a constrained row
    /// takes its mask inside the window).
    pub(crate) fn ragged_ordinary_eligible(&self) -> bool {
        !self.finished
            && self.pending_tokens.is_empty()
            && self.request.sampler.is_greedy()
            && self.request.max_new_tokens > self.emitted_new_tokens
    }

    pub(crate) fn ragged_linear_eligible(&self) -> bool {
        let Some(draft_len) = self.ragged_draft_budget() else {
            return false;
        };
        !self.finished
            && self.pending_tokens.is_empty()
            && draft_len > 0
            && self.request.sampler.is_greedy()
            && self
                .request
                .max_new_tokens
                .saturating_sub(self.emitted_new_tokens)
                > if ragged_tail_requested() {
                    0
                } else {
                    draft_len
                }
    }

    pub(crate) fn fill_deferred_window_b1(&mut self) -> Result<()> {
        let current_token = *self
            .history
            .last()
            .ok_or_else(|| anyhow!("DFlash2 stream history is empty"))?;
        self.fill_next_window(current_token)
    }

    fn fill_next_window(&mut self, current_token: u32) -> Result<()> {
        // A request's first windows carry any process-level first-use cost.
        const LOGGED_WINDOWS: usize = 4;
        if self.counters.windows >= LOGGED_WINDOWS || !tracing::enabled!(tracing::Level::DEBUG) {
            return self.fill_routed_window(current_token);
        }
        let before = self.counters.clone();
        let started = Instant::now();
        let result = self.fill_routed_window(current_token);
        tracing::debug!(
            window = before.windows,
            elapsed_us = elapsed_us(started),
            draft_build_us = self.counters.draft_build_us - before.draft_build_us,
            draft_schedule_us = self.counters.draft_schedule_us - before.draft_schedule_us,
            verify_build_us = self.counters.verify_build_us - before.verify_build_us,
            verify_schedule_us = self.counters.verify_schedule_us - before.verify_schedule_us,
            host_sync_us = self.counters.host_sync_us - before.host_sync_us,
            rollback_us = self.counters.rollback_us - before.rollback_us,
            drafted = self.counters.drafted_tokens - before.drafted_tokens,
            "DFlash2 early window timing"
        );
        result
    }

    fn fill_routed_window(&mut self, current_token: u32) -> Result<()> {
        if self.current_draft_budget() == 0
            || self.dspark_window_policy().is_some_and(|p| p.paused())
        {
            self.fill_ordinary_window(current_token, None)
        } else if self.tree_eligible() {
            self.fill_tree_window(current_token, self.p2_options.tree_max_nodes)
        } else if let Some(nodes) = self.long_tree_nodes() {
            self.fill_tree_window(current_token, nodes)
        } else {
            if self.p2_options.tree_max_nodes > 0 {
                if self.counters.tree_fallback_linear_windows == 0 {
                    tracing::info!(
                        target: "ironmlx::dflash2",
                        reason = self.tree_ineligible_reason(),
                        tree_max_nodes = self.p2_options.tree_max_nodes,
                        "DFlash2 tree configured but this request runs linear windows"
                    );
                }
                self.counters.tree_fallback_linear_windows += 1;
                self.counters.tree_fallback_reason = Some(self.tree_ineligible_reason());
            }
            if self.row_tree_nodes() > 0 {
                return self.fill_row_tree_window(current_token);
            }
            self.fill_window(current_token)
        }
    }

    fn tree_eligible(&self) -> bool {
        if self.p2_options.tree_max_nodes == 0 || self.constraint.is_some() {
            return false;
        }
        if self.target_flat_tree() {
            // A target-certified flat tree is greedy only; sampled requests
            // keep linear DFlash2 windows.
            return self.request.sampler.is_greedy();
        }
        (self.request.sampler.is_greedy() || self.request.sampler.uses_position_keyed_v1())
            && self
                .verify_capabilities
                .lane_kernel_pack
                .as_ref()
                .is_some_and(|pack| pack.quant_bits == 4)
    }

    /// Why a configured tree does not run for this request.
    fn tree_ineligible_reason(&self) -> &'static str {
        if self.constraint.is_some() {
            "constrained_request"
        } else if self.verify_capabilities.flat_tree_max_nodes > 0 && !self.target_flat_tree() {
            "tree_size_not_certified"
        } else if !self.request.sampler.is_greedy() {
            "sampled_request"
        } else {
            "target_not_tree_certified"
        }
    }

    /// Whether the target itself certifies a flat tree of the configured
    /// size, independent of a lane kernel pack.
    fn target_flat_tree(&self) -> bool {
        self.verify_capabilities.flat_tree_max_nodes > 0
            && self.p2_options.tree_max_nodes <= self.verify_capabilities.flat_tree_max_nodes
    }

    /// Prototype diagnostic: evaluate this stream's target cache buffers
    /// (used to time cache scatter, which is otherwise lazy).
    #[doc(hidden)]
    pub fn diagnostic_eval_target_cache(&self) -> Result<()> {
        let arrays: Vec<&Array> = self
            .target_cache
            .iter()
            .flat_map(LayerCache::diagnostic_buffers)
            .collect();
        mlx::transforms::eval(&arrays)?;
        Ok(())
    }

    /// Diagnostic: per-layer digest of the logical target cache state (the
    /// valid K/V prefix of attention layers, the full convolution and
    /// recurrent state of GatedDelta layers) and the cache offsets.
    #[doc(hidden)]
    pub fn diagnostic_target_cache_digest(&self) -> Result<Vec<String>> {
        // FNV-1a over the bit patterns (diagnostic identity, not security).
        fn feed(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn feed_array(hash: &mut u64, array: &Array) -> Result<()> {
            let bits = mlx::ops::cast::astype(array, mlx::Dtype::Float32)?.to_vec::<f32>()?;
            for value in bits {
                feed(hash, &value.to_bits().to_le_bytes());
            }
            Ok(())
        }
        let mut out = Vec::with_capacity(self.target_cache.len());
        for layer in &self.target_cache {
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            match layer {
                LayerCache::Full(kv) => {
                    let offset = kv.offsets()[0];
                    feed(&mut hash, &offset.to_le_bytes());
                    for buffer in kv.diagnostic_buffers() {
                        let dims = buffer.shape();
                        let dims = dims.as_slice();
                        let valid = mlx::ops::indexing::slice_strided(
                            buffer,
                            &[0_i32, 0, 0, 0][..],
                            &[dims[0], dims[1], offset, dims[3]][..],
                            &[1_i32, 1, 1, 1][..],
                        )?;
                        feed_array(&mut hash, &valid)?;
                    }
                }
                LayerCache::Linear(gdn) => {
                    for offset in gdn.offsets() {
                        feed(&mut hash, &offset.to_le_bytes());
                    }
                    feed_array(&mut hash, gdn.conv_state())?;
                    feed_array(&mut hash, gdn.recurrent_state())?;
                }
                LayerCache::Mla(_) => anyhow::bail!("MLA cache digest is not supported"),
                #[cfg(unix)]
                LayerCache::Flash(cache) => {
                    for offset in cache.offsets() {
                        feed(&mut hash, &offset.to_le_bytes());
                    }
                    for token in cache.diagnostic_tokens() {
                        feed(&mut hash, &token.to_le_bytes());
                    }
                    for array in cache.state_arrays() {
                        feed_array(&mut hash, array)?;
                    }
                }
            }
            out.push(format!("{hash:016x}"));
        }
        Ok(out)
    }

    /// Diagnostic: number of non-finite values in the logical target cache
    /// state (same coverage as [`Self::diagnostic_target_cache_digest`]).
    #[doc(hidden)]
    pub fn diagnostic_target_cache_nonfinite(&self) -> Result<usize> {
        fn count(array: &Array) -> Result<usize> {
            Ok(mlx::ops::cast::astype(array, mlx::Dtype::Float32)?
                .to_vec::<f32>()?
                .into_iter()
                .filter(|value| !value.is_finite())
                .count())
        }
        let mut total = 0;
        for layer in &self.target_cache {
            match layer {
                LayerCache::Full(kv) => {
                    let offset = kv.offsets()[0];
                    for buffer in kv.diagnostic_buffers() {
                        let dims = buffer.shape();
                        let dims = dims.as_slice();
                        total += count(&mlx::ops::indexing::slice_strided(
                            buffer,
                            &[0_i32, 0, 0, 0][..],
                            &[dims[0], dims[1], offset, dims[3]][..],
                            &[1_i32, 1, 1, 1][..],
                        )?)?;
                    }
                }
                LayerCache::Linear(gdn) => {
                    total += count(gdn.conv_state())? + count(gdn.recurrent_state())?;
                }
                LayerCache::Mla(_) => anyhow::bail!("MLA cache check is not supported"),
                #[cfg(unix)]
                LayerCache::Flash(cache) => {
                    for array in cache.state_arrays() {
                        total += count(array)?;
                    }
                }
            }
        }
        Ok(total)
    }

    /// Diagnostic: teacher-force `tokens` (the first must be this fresh
    /// stream's prefill token) through B1 ordinary decode and return, for
    /// every later position, the reference argmax, its logit, the logit of
    /// the forced token and the runner-up logit. B1 decode logits equal the
    /// certified serial DFlash2 reference at the same prefix.
    #[doc(hidden)]
    pub fn diagnostic_teacher_forced_margins(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<(u32, f32, f32, f32)>> {
        anyhow::ensure!(
            self.history.last() == tokens.first(),
            "teacher forcing starts from the prefill token"
        );
        let mut out = Vec::with_capacity(tokens.len().saturating_sub(1));
        for pair in tokens.windows(2) {
            let input: Array = (&[pair[0]][..], &[1_i32, 1][..]).try_into()?;
            let positions =
                build_position_ids(i32::try_from(self.history.len() - 1)? + self.rope_delta, 1)?;
            let output = self.model.dflash2_forward_target_on(
                &input,
                &positions,
                Some(&mut self.target_cache),
                &self.draft.config().dflash_config.target_layer_ids,
                DFlash2TargetForwardMode::OrdinaryDecode,
                StreamOrDevice::default(),
            )?;
            let logits = self
                .model
                .dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())?;
            let values = mlx::ops::cast::astype(&logits, mlx::Dtype::Float32)?.to_vec::<f32>()?;
            let (mut best, mut top, mut second) = (0_usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (index, &value) in values.iter().enumerate() {
                if value > top {
                    second = top;
                    top = value;
                    best = index;
                } else if value > second {
                    second = value;
                }
            }
            out.push((
                u32::try_from(best)?,
                top,
                values[usize::try_from(pair[1])?],
                second,
            ));
            self.history.push(pair[1]);
        }
        Ok(out)
    }

    /// Prototype diagnostic: one ragged one-token window.
    #[doc(hidden)]
    pub fn diagnostic_ragged_ordinary_window_bn(
        rows: &mut [&mut Self],
        cache: Option<DFlash2RaggedBatchCache>,
    ) -> Result<(DFlash2RaggedBatchCache, DFlash2RaggedWindowTiming)> {
        Self::fill_ragged_ordinary_window_bn(rows, cache)
    }

    /// Prototype diagnostic: whether the next window may be a ragged
    /// one-token row.
    #[doc(hidden)]
    pub fn diagnostic_ragged_ordinary_eligible(&self) -> bool {
        self.ragged_ordinary_eligible()
    }

    /// Prototype diagnostic: whether the next window may join a ragged batch.
    #[doc(hidden)]
    pub fn diagnostic_ragged_eligible(&self) -> bool {
        self.ragged_linear_eligible()
    }

    /// Prototype diagnostic: true when the next token needs a new window.
    #[doc(hidden)]
    pub fn diagnostic_needs_window(&self) -> bool {
        !self.finished && self.pending_tokens.is_empty()
    }

    /// Prototype diagnostic: pop the next committed token without filling a
    /// window (the caller decides between B1 and a batched window).
    #[doc(hidden)]
    pub fn diagnostic_next_token_deferred(&mut self) -> Result<Option<GenerateEvent>> {
        self.next_token_deferred()
    }

    /// Prototype diagnostic: fill one ordinary single-request window.
    #[doc(hidden)]
    pub fn diagnostic_fill_b1(&mut self) -> Result<()> {
        self.fill_deferred_window_b1()
    }

    /// Prototype diagnostic: position of the next verify block.
    #[doc(hidden)]
    pub fn diagnostic_verify_start(&self) -> usize {
        self.history.len() - 1
    }

    /// Prototype diagnostic: time the draft proposal for `widths` identical
    /// copies of this stream's draft state (equal positions, so the existing
    /// batched draft path applies). Each pass stacks fresh copies, so this
    /// stream's state is not changed. Returns (width, median us, samples).
    #[doc(hidden)]
    pub fn diagnostic_draft_batch_bench(
        &self,
        widths: &[usize],
        iters: usize,
    ) -> Result<Vec<(usize, u64, Vec<u64>)>> {
        let target = StreamOrDevice::default();
        let draft_len = self.current_draft_budget();
        anyhow::ensure!(draft_len > 0, "draft bench needs a positive draft budget");
        let current = *self
            .history
            .last()
            .ok_or_else(|| anyhow!("empty history"))?;
        let mask_token = self.draft.config().dflash_config.mask_token_id;
        let mut out = Vec::new();
        for &width in widths {
            let mut samples = Vec::with_capacity(iters + 2);
            for pass in 0..iters + 2 {
                let rows = (0..width).map(|_| &self.draft_cache).collect::<Vec<_>>();
                let mut cache = DFlash2DraftCache::stack_rows_on(&rows, target)?;
                let contexts = (0..width)
                    .map(|_| &self.pending_context_hidden)
                    .collect::<Vec<_>>();
                let context = mlx::ops::shape::concatenate_on(&contexts, 0, target)?;
                let mut block = Vec::with_capacity(width * (draft_len + 1));
                for _ in 0..width {
                    block.push(current);
                    block.resize(block.len() + draft_len, mask_token);
                }
                let block: Array = (
                    &block[..],
                    &[i32::try_from(width)?, i32::try_from(draft_len + 1)?][..],
                )
                    .try_into()?;
                mlx::transforms::eval(&[&context, &block])?;
                mlx::transforms::synchronize()?;
                let started = Instant::now();
                let tokens = self
                    .draft
                    .propose_greedy_on(self.model, &block, &context, &mut cache, target)?;
                mlx::transforms::eval(&[&tokens])?;
                mlx::transforms::synchronize()?;
                if pass >= 2 {
                    samples.push(elapsed_us(started));
                }
            }
            let mut sorted = samples.clone();
            sorted.sort_unstable();
            out.push((width, sorted[sorted.len() / 2], samples));
        }
        Ok(out)
    }

    /// Diagnostic: GPU time of a ragged linear window's parts at these rows'
    /// state, each part evaluated alone and repeated (`iters` samples, medians
    /// in microseconds): the batched draft (on copies of the draft caches),
    /// the target verify forward of `draft_len + 1` tokens per row (cache
    /// restored after each pass), and the head (vocabulary projection +
    /// argmax). The rows' state is unchanged.
    #[doc(hidden)]
    pub fn diagnostic_ragged_window_bench(
        rows: &mut [&mut Self],
        draft_len: usize,
        iters: usize,
    ) -> Result<Vec<(&'static str, u64)>> {
        let target = StreamOrDevice::default();
        let batch_size = rows.len();
        let b = i32::try_from(batch_size)?;
        let verify_len = draft_len + 1;
        let mask_token = rows[0].draft.config().dflash_config.mask_token_id;
        let mut batch_cache = Self::ragged_batch_cache(rows, None)?;
        let current: Vec<u32> = rows
            .iter()
            .map(|r| {
                r.history
                    .last()
                    .copied()
                    .ok_or_else(|| anyhow!("empty history"))
            })
            .collect::<Result<_>>()?;
        let positions_before = rows.iter().map(|r| r.history.len() - 1).collect::<Vec<_>>();
        let mut blocks = Vec::with_capacity(batch_size * verify_len);
        for &c in &current {
            blocks.push(c);
            blocks.resize(blocks.len() + draft_len, mask_token);
        }
        let blocks_arr: Array = (&blocks[..], &[b, i32::try_from(verify_len)?][..]).try_into()?;
        let position_rows = positions_before
            .iter()
            .zip(rows.iter())
            .map(|(&start, row)| {
                build_position_ids(
                    i32::try_from(start)? + row.rope_delta,
                    i32::try_from(verify_len)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let position_refs = position_rows.iter().collect::<Vec<_>>();
        let positions = mlx::ops::shape::concatenate_on(&position_refs, 1, target)?;
        let (draft_model, model) = (rows[0].draft, rows[0].model);
        let layer_ids = rows[0]
            .draft
            .config()
            .dflash_config
            .target_layer_ids
            .clone();
        let mode = dflash2_target_forward_mode(rows[0].request.sampler);
        let median = |mut v: Vec<u64>| -> u64 {
            v.sort_unstable();
            v[v.len() / 2]
        };
        let (mut t_draft, mut t_verify, mut t_head) = (Vec::new(), Vec::new(), Vec::new());
        for pass in 0..iters + 2 {
            let mut caches = rows
                .iter()
                .map(|r| r.draft_cache.clone())
                .collect::<Vec<_>>();
            let hiddens = rows
                .iter()
                .map(|r| &r.pending_context_hidden)
                .collect::<Vec<_>>();
            mlx::transforms::synchronize()?;
            let started = Instant::now();
            let mut cache_refs = caches.iter_mut().collect::<Vec<_>>();
            let drafted = draft_model.propose_greedy_ragged_on(
                model,
                &blocks_arr,
                &hiddens,
                &mut cache_refs,
                target,
            )?;
            mlx::transforms::eval(&[&drafted])?;
            mlx::transforms::synchronize()?;
            let d = elapsed_us(started);
            let current_arr: Array = (&current[..], &[b, 1][..]).try_into()?;
            let verify_arr = mlx::ops::shape::concatenate_on(&[&current_arr, &drafted], 1, target)?;
            mlx::transforms::eval(&[&verify_arr])?;
            let snapshots = batch_cache
                .target
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()?;
            for layer in &mut batch_cache.target {
                layer.begin_speculative_prefix_capture()?;
            }
            mlx::transforms::synchronize()?;
            let started = Instant::now();
            let verified = {
                let _ragged = ironmlx_lm::nn::gated_attention::ragged_rows_scope();
                model.dflash2_forward_target_on(
                    &verify_arr,
                    &positions,
                    Some(&mut batch_cache.target),
                    &layer_ids,
                    mode,
                    target,
                )?
            };
            mlx::transforms::eval(&[&verified.hidden, &verified.context_hidden])?;
            mlx::transforms::synchronize()?;
            let v = elapsed_us(started);
            let started = Instant::now();
            let logits = model.dflash2_project_hidden_on(&verified.hidden, target)?;
            let tokens = argmax_last(&logits)?;
            mlx::transforms::eval(&[&tokens])?;
            mlx::transforms::synchronize()?;
            let h = elapsed_us(started);
            for layer in &mut batch_cache.target {
                layer.discard_speculative_prefix_capture();
            }
            for (layer, snapshot) in batch_cache.target.iter_mut().zip(&snapshots) {
                layer.restore(snapshot)?;
            }
            if pass >= 2 {
                t_draft.push(d);
                t_verify.push(v);
                t_head.push(h);
            }
        }
        batch_cache.scatter_to_rows(rows)?;
        Ok(vec![
            ("draft", median(t_draft)),
            ("verify", median(t_verify)),
            ("head", median(t_head)),
        ])
    }

    /// Prototype, default off: one linear draft/verify window for rows at
    /// different context lengths (greedy, equal draft budget). Drafts run per
    /// row (the draft cache has one shared position per batch); the target
    /// verify block runs batched with per-row positions and cache offsets,
    /// attention per row on its exact key range (`ragged_rows_scope`), and
    /// each row commits its own accepted prefix. The batched target cache is
    /// returned for reuse while membership is unchanged.
    #[doc(hidden)]
    pub fn diagnostic_ragged_window_bn(
        rows: &mut [&mut Self],
        cache: Option<DFlash2RaggedBatchCache>,
    ) -> Result<(DFlash2RaggedBatchCache, DFlash2RaggedWindowTiming)> {
        Self::fill_ragged_linear_window_bn(rows, cache)
    }

    /// One ragged linear window (see [`Self::diagnostic_ragged_window_bn`]);
    /// used by the DFlash2 actor when the experimental tree/linear switch is
    /// enabled.
    pub(crate) fn fill_ragged_linear_window_bn(
        rows: &mut [&mut Self],
        cache: Option<DFlash2RaggedBatchCache>,
    ) -> Result<(DFlash2RaggedBatchCache, DFlash2RaggedWindowTiming)> {
        anyhow::ensure!(rows.len() >= 2, "ragged batch needs at least two rows");
        for row in rows.iter_mut() {
            row.settle_target_cache()?;
        }
        let batch_size = rows.len();
        let batch_size_i32 = i32::try_from(batch_size)?;
        let target = StreamOrDevice::default();
        let start_uptime_ns = uptime_ns();
        let window_started = Instant::now();
        let base_len = rows[0].ragged_draft_budget().unwrap_or(0);
        for (i, row) in rows.iter().enumerate() {
            anyhow::ensure!(
                row.ragged_linear_eligible() && row.ragged_draft_budget() == Some(base_len),
                "ragged row {i} is not an eligible greedy linear row (fixed budget {:?}, \
                 budget {:?} vs {base_len}, pending {}, finished {}, emitted {}/{})",
                row.experimental_fixed_budget,
                row.ragged_draft_budget(),
                row.pending_tokens.len(),
                row.finished,
                row.emitted_new_tokens,
                row.request.max_new_tokens,
            );
        }
        let draft_len = ragged_window_draft_len(base_len, batch_size, rows[0].block_size);
        anyhow::ensure!(draft_len > 0, "ragged batch needs a positive draft budget");
        DFlash2VerifyPlan::build(&rows[0].verify_capabilities, batch_size, draft_len)?;
        let verify_len = draft_len + 1;
        let mask_token = rows[0].draft.config().dflash_config.mask_token_id;
        let reserved_mask = rows[0].draft.reserved_mask_token();
        let positions_before = rows.iter().map(|r| r.history.len() - 1).collect::<Vec<_>>();

        // Persistent batched target cache.
        let cache_started = Instant::now();
        let mut batch_cache = Self::ragged_batch_cache(rows, cache)?;
        let cache_build_us = elapsed_us(cache_started);
        let mut stage_clock = StageClock::start()?;

        // Drafts for all rows in one ragged proposal: weight-bound work once,
        // each row's context projection and attention on its own cache.
        let current_tokens = rows
            .iter()
            .map(|row| {
                row.history
                    .last()
                    .copied()
                    .ok_or_else(|| anyhow!("empty history"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut blocks = Vec::with_capacity(batch_size * verify_len);
        for &current_token in &current_tokens {
            blocks.push(current_token);
            blocks.resize(blocks.len() + verify_len - 1, mask_token);
        }
        let blocks_arr: Array = (
            &blocks[..],
            &[batch_size_i32, i32::try_from(verify_len)?][..],
        )
            .try_into()?;
        let (draft_model, target_model) = (rows[0].draft, rows[0].model);
        let reference = ragged_draft_check_enabled()
            .then(|| per_row_ragged_drafts(rows, &current_tokens, verify_len, mask_token))
            .transpose()?;
        let draft_tokens_arr = {
            let (hiddens, mut caches): (Vec<&Array>, Vec<&mut DFlash2DraftCache>) = rows
                .iter_mut()
                .map(|row| {
                    let row = &mut **row;
                    (&row.pending_context_hidden, &mut row.draft_cache)
                })
                .unzip();
            draft_model.propose_greedy_ragged_on(
                target_model,
                &blocks_arr,
                &hiddens,
                &mut caches,
                target,
            )?
        };
        anyhow::ensure!(
            draft_tokens_arr.shape().as_slice() == [batch_size_i32, i32::try_from(draft_len)?],
            "ragged draft shape {:?}",
            draft_tokens_arr.shape().as_slice()
        );
        if let Some(reference) = reference {
            record_ragged_draft_check(&reference, &draft_tokens_arr)?;
        }
        let timeline = ragged_timeline_enabled();
        let mut marks: Vec<(&'static str, u64)> = Vec::new();
        let mut mark = |name: &'static str| {
            if timeline {
                marks.push((name, elapsed_us(window_started)));
            }
        };
        mark("t_draft_built");
        // Submit the draft now: the GPU drafts while the host builds the
        // verify graph, instead of idling until its first segment.
        mlx::transforms::async_eval(&[&draft_tokens_arr])?;
        mark("t_draft_submitted");
        StageClock::mark(&mut stage_clock, "draft", &[&draft_tokens_arr])?;

        // Batched target verify with per-row positions.
        let current_arr: Array = (&current_tokens[..], &[batch_size_i32, 1][..]).try_into()?;
        let verify_arr =
            mlx::ops::shape::concatenate_on(&[&current_arr, &draft_tokens_arr], 1, target)?;
        let position_rows = positions_before
            .iter()
            .zip(rows.iter())
            .map(|(&start, row)| {
                build_position_ids(
                    i32::try_from(start)? + row.rope_delta,
                    i32::try_from(verify_len)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let position_refs = position_rows.iter().collect::<Vec<_>>();
        let verify_positions = mlx::ops::shape::concatenate_on(&position_refs, 1, target)?;
        let snapshots = batch_cache
            .target
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for layer in &mut batch_cache.target {
            layer.begin_speculative_prefix_capture()?;
        }
        let verified = {
            let _ragged = ironmlx_lm::nn::gated_attention::ragged_rows_scope();
            rows[0].model.dflash2_forward_target_on(
                &verify_arr,
                &verify_positions,
                Some(&mut batch_cache.target),
                &rows[0].draft.config().dflash_config.target_layer_ids,
                dflash2_target_forward_mode(rows[0].request.sampler),
                target,
            )?
        };
        mark("t_verify_built");
        StageClock::mark(
            &mut stage_clock,
            "verify",
            &[&verified.hidden, &verified.context_hidden],
        )?;

        let logits = rows[0]
            .model
            .dflash2_project_hidden_on(&verified.hidden, target)?;
        // Constrained rows (a tool or JSON grammar, the native reasoning
        // budget): their verified logits take the row's speculative masks
        // before the argmax, as a single-request window's do. The verify is
        // submitted first, so the GPU runs it while the host reads the draft
        // tokens and computes the rows' masks (one grammar walk per row, in
        // parallel).
        let early_draft_tokens = rows
            .iter()
            .any(|row| row.constraint.is_some())
            .then(|| -> Result<Vec<Vec<u32>>> {
                mlx::transforms::async_eval(&[&logits])?;
                materialize_dflash2_draft_tokens(
                    &draft_tokens_arr,
                    batch_size,
                    draft_len,
                    reserved_mask,
                )
            })
            .transpose()?;
        let mut row_masks = None;
        let verified_logits = match early_draft_tokens.as_ref() {
            Some(draft_tokens) => {
                let masks = std::thread::scope(|scope| {
                    let workers = rows
                        .iter()
                        .zip(draft_tokens)
                        .map(|(row, tokens)| {
                            let constraint = row.constraint.as_ref();
                            scope.spawn(move || {
                                constraint
                                    .map(|constraint| constraint.speculative_masks(tokens))
                                    .transpose()
                            })
                        })
                        .collect::<Vec<_>>();
                    workers
                        .into_iter()
                        .map(|worker| {
                            worker
                                .join()
                                .map_err(|_| anyhow!("ragged constraint mask thread panicked"))?
                        })
                        .collect::<Result<Vec<_>>>()
                })?;
                let masked = apply_speculative_token_masks(&logits, &masks)?;
                row_masks = Some(masks);
                masked
            }
            None => logits,
        };
        let verified_tokens_arr = argmax_last(&verified_logits)?;
        mlx::transforms::async_eval(&[&verified_tokens_arr, &verified.context_hidden])?;
        mark("t_head_submitted");
        // Accepted counts on the GPU and the cache commit submitted now,
        // before the host reads the window (profile setting).
        let device_commit = if gpu_commit_requested() {
            let verified_draft = mlx::ops::indexing::slice_strided_on(
                &verified_tokens_arr,
                &[0_i32, 0][..],
                &[batch_size_i32, i32::try_from(draft_len)?][..],
                &[1_i32, 1][..],
                target,
            )?;
            let matches = mlx::ops::binary::equal(&draft_tokens_arr, &verified_draft)?
                .astype(mlx::Dtype::Int32)?;
            let run = mlx::ops::cumulative::cumprod(&matches, 1, false, true)?;
            let one: Array = (&[1_i32][..], &[1_i32][..]).try_into()?;
            let counts = &mlx::ops::reduction::sum(&run, 1_i32, false)? + &one;
            // Its own submission (event): the host check below waits only
            // for the counts, not for the commit.
            mlx::transforms::async_eval(&[&counts])?;
            match rows[0].model.dflash2_commit_target_rows_device_on(
                &mut batch_cache.target,
                &counts,
                target,
            )? {
                Some(done) => {
                    let mut pending: Vec<&Array> = batch_cache
                        .target
                        .iter()
                        .flat_map(LayerCache::state_arrays)
                        .collect();
                    pending.push(&counts);
                    mlx::transforms::async_eval(&pending)?;
                    Some((done, counts))
                }
                None => None,
            }
        } else {
            None
        };
        let draft_tokens = match early_draft_tokens {
            Some(draft_tokens) => draft_tokens,
            None => materialize_dflash2_draft_tokens(
                &draft_tokens_arr,
                batch_size,
                draft_len,
                reserved_mask,
            )?,
        };
        mark("t_draft_read");
        let greedy = verified_tokens_arr.to_vec::<u32>()?;
        mark("t_sync_done");
        StageClock::mark(&mut stage_clock, "head", &[])?;

        let mut resolutions = Vec::with_capacity(batch_size);
        for batch_row in 0..batch_size {
            resolutions.push(resolve_speculative_tokens(
                &draft_tokens[batch_row],
                &greedy[batch_row * verify_len..(batch_row + 1) * verify_len],
            )?);
        }
        let accepted_lens = resolutions
            .iter()
            .map(|r| r.accepted_verify_input_len)
            .collect::<Vec<_>>();
        for (batch_row, &len) in accepted_lens.iter().enumerate() {
            anyhow::ensure!(
                len > 0 && len <= verify_len,
                "ragged row {batch_row} accepted invalid prefix {len}/{verify_len}"
            );
        }
        match &device_commit {
            Some((done, counts)) => {
                let device_counts = counts.to_vec::<i32>()?;
                anyhow::ensure!(
                    device_counts
                        .iter()
                        .zip(&accepted_lens)
                        .all(|(&device, &host)| usize::try_from(device).ok() == Some(host)),
                    "ragged GPU accepted counts {device_counts:?} != host {accepted_lens:?}"
                );
                rows[0].model.dflash2_finish_target_rows_on(
                    &mut batch_cache.target,
                    &snapshots,
                    &accepted_lens,
                    done,
                    target,
                )?;
            }
            None => rows[0].model.dflash2_restore_target_prefix_rows_on(
                &mut batch_cache.target,
                &snapshots,
                &accepted_lens,
                target,
            )?,
        }
        let mut contexts = Vec::with_capacity(batch_size);
        for (batch_row, &len) in accepted_lens.iter().enumerate() {
            let context_row = slice_batch_row(&verified.context_hidden, batch_row, target)?;
            contexts.push(slice_sequence_prefix(
                &context_row,
                i32::try_from(len)?,
                target,
            )?);
        }
        mark("t_commit_built");
        // Submit the per-row restore now: it runs while the host finishes this
        // window and builds the next draft, instead of waiting for the next
        // verify's first segment.
        {
            let mut pending: Vec<&Array> = batch_cache
                .target
                .iter()
                .flat_map(LayerCache::state_arrays)
                .collect();
            pending.extend(contexts.iter());
            mlx::transforms::async_eval(&pending)?;
            mark("t_commit_submitted");
        }
        if stage_clock.is_some() {
            let mut arrays: Vec<&Array> = batch_cache
                .target
                .iter()
                .flat_map(LayerCache::diagnostic_buffers)
                .collect();
            arrays.extend(contexts.iter());
            StageClock::mark(&mut stage_clock, "commit", &arrays)?;
        }

        let mut emitted = Vec::with_capacity(batch_size);
        let mut accepted = Vec::with_capacity(batch_size);
        for ((batch_row, row), (resolution, context)) in rows
            .iter_mut()
            .enumerate()
            .zip(resolutions.into_iter().zip(contexts))
        {
            row.pending_context_hidden = context;
            row.counters.windows += 1;
            row.counters.drafted_tokens += draft_tokens[batch_row].len();
            row.counters.accepted_draft_tokens += resolution.accepted_draft_len;
            if resolution.needs_rollback {
                row.counters.rollback_count += 1;
            }
            let remaining = row
                .request
                .max_new_tokens
                .saturating_sub(row.emitted_new_tokens);
            let mut tokens_to_append = resolution.tokens_to_append;
            if let Some(stop_index) = tokens_to_append
                .iter()
                .position(|token| row.request.stop_token_ids.contains(token))
            {
                tokens_to_append.truncate(stop_index + 1);
            }
            tokens_to_append.truncate(remaining);
            // The masks that shaped this row's verified logits decide its
            // tokens' validity (no second grammar walk).
            if let Some(masks) = row_masks
                .as_ref()
                .and_then(|masks| masks[batch_row].as_ref())
            {
                ConstraintSession::truncate_invalid_speculative_bonus_with_masks(
                    masks,
                    &mut tokens_to_append,
                )?;
            }
            anyhow::ensure!(
                !holds_reserved_token(&tokens_to_append, reserved_mask),
                "ragged verification emitted the mask token"
            );
            accepted.push(resolution.accepted_draft_len);
            emitted.push(tokens_to_append.len());
            for token in tokens_to_append {
                commit_constraint_token(&mut row.constraint, token)?;
                row.history.push(token);
                row.pending_tokens.push_back(token);
            }
        }
        let window_us = elapsed_us(window_started);
        for row in rows.iter_mut() {
            if row.counters.last_window_ragged == Some(false) {
                row.counters.tree_to_ragged_switches += 1;
            }
            row.counters.last_window_ragged = Some(true);
            row.counters.ragged_linear_windows += 1;
            row.counters.window_us = row.counters.window_us.saturating_add(window_us);
        }
        let timing = DFlash2RaggedWindowTiming {
            rows: batch_size,
            positions: positions_before,
            accepted,
            emitted,
            cache_build_us,
            stages: stage_clock.map(|c| c.stages).unwrap_or(marks),
            window_us,
            start_uptime_ns,
            end_uptime_ns: uptime_ns(),
        };
        Ok((batch_cache, timing))
    }

    /// The persistent batched target cache of a ragged window: `cache` when
    /// membership is unchanged, else one built from the rows' caches.
    fn ragged_batch_cache(
        rows: &mut [&mut Self],
        cache: Option<DFlash2RaggedBatchCache>,
    ) -> Result<DFlash2RaggedBatchCache> {
        let batch_size = rows.len();
        let batch_size_i32 = i32::try_from(batch_size)?;
        Ok(match cache {
            Some(cache) => {
                anyhow::ensure!(cache.batch_size == batch_size, "ragged cache width changed");
                cache
            }
            None => {
                let cap = i32::try_from(ragged_batch_cache_cap(
                    rows.iter().map(|row| row.ragged_cache_tokens()),
                ))?;
                let mut target_cache =
                    rows[0]
                        .model
                        .make_cache(batch_size_i32, cap, rows[0].model.cache_dtype())?;
                for (batch_row, row) in rows.iter().enumerate() {
                    ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                        &mut target_cache,
                        &row.target_cache,
                        batch_row,
                        0,
                    )?;
                }
                release_row_target_caches(rows)?;
                if window_stages_enabled() {
                    let arrays: Vec<&Array> = target_cache
                        .iter()
                        .flat_map(LayerCache::diagnostic_buffers)
                        .collect();
                    mlx::transforms::eval(&arrays)?;
                    mlx::transforms::synchronize()?;
                }
                DFlash2RaggedBatchCache {
                    target: target_cache,
                    batch_size,
                }
            }
        })
    }

    /// One ragged multi-request decode step without drafts: every row feeds
    /// its current token at its own cache offset, and each row's target
    /// arithmetic is that row's B1 ordinary decode. The target context of
    /// every step is kept for the row's next drafting window, as a B1
    /// ordinary window does.
    pub(crate) fn fill_ragged_ordinary_window_bn(
        rows: &mut [&mut Self],
        cache: Option<DFlash2RaggedBatchCache>,
    ) -> Result<(DFlash2RaggedBatchCache, DFlash2RaggedWindowTiming)> {
        anyhow::ensure!(rows.len() >= 2, "ragged batch needs at least two rows");
        for row in rows.iter_mut() {
            row.settle_target_cache()?;
        }
        let batch_size = rows.len();
        let batch_size_i32 = i32::try_from(batch_size)?;
        let target = StreamOrDevice::default();
        let window_started = Instant::now();
        for (i, row) in rows.iter().enumerate() {
            anyhow::ensure!(
                row.ragged_ordinary_eligible(),
                "ragged decode row {i} is not an eligible greedy row"
            );
        }
        DFlash2VerifyPlan::build(&rows[0].verify_capabilities, batch_size, 0)?;
        let positions_before = rows.iter().map(|r| r.history.len() - 1).collect::<Vec<_>>();
        let cache_started = Instant::now();
        let mut batch_cache = match cache {
            Some(cache) => {
                anyhow::ensure!(cache.batch_size == batch_size, "ragged cache width changed");
                cache
            }
            None => {
                let cap = i32::try_from(ragged_batch_cache_cap(
                    rows.iter().map(|row| row.ragged_cache_tokens()),
                ))?;
                let mut target_cache =
                    rows[0]
                        .model
                        .make_cache(batch_size_i32, cap, rows[0].model.cache_dtype())?;
                for (batch_row, row) in rows.iter().enumerate() {
                    ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                        &mut target_cache,
                        &row.target_cache,
                        batch_row,
                        0,
                    )?;
                }
                release_row_target_caches(rows)?;
                DFlash2RaggedBatchCache {
                    target: target_cache,
                    batch_size,
                }
            }
        };
        let cache_build_us = elapsed_us(cache_started);
        let mut stage_clock = StageClock::start()?;
        let current_tokens = rows
            .iter()
            .map(|row| {
                row.history
                    .last()
                    .copied()
                    .ok_or_else(|| anyhow!("empty history"))
            })
            .collect::<Result<Vec<_>>>()?;
        let input: Array = (&current_tokens[..], &[batch_size_i32, 1][..]).try_into()?;
        let position_rows = positions_before
            .iter()
            .zip(rows.iter())
            .map(|(&start, row)| build_position_ids(i32::try_from(start)? + row.rope_delta, 1))
            .collect::<Result<Vec<_>>>()?;
        let position_refs = position_rows.iter().collect::<Vec<_>>();
        let positions = mlx::ops::shape::concatenate_on(&position_refs, 1, target)?;
        let output = {
            let _ragged = ironmlx_lm::nn::gated_attention::ragged_rows_scope();
            rows[0].model.dflash2_forward_target_on(
                &input,
                &positions,
                Some(&mut batch_cache.target),
                &rows[0].draft.config().dflash_config.target_layer_ids,
                DFlash2TargetForwardMode::OrdinaryDecode,
                target,
            )?
        };
        StageClock::mark(
            &mut stage_clock,
            "verify",
            &[&output.hidden, &output.context_hidden],
        )?;
        let logits = rows[0]
            .model
            .dflash2_project_hidden_on(&output.hidden, target)?;
        // Constrained rows (a tool or JSON grammar, the native reasoning
        // budget): their logits take the row's current mask before the
        // argmax, as a single-request one-token window's do. The projection
        // is submitted first, so the GPU runs it while the rows' masks are
        // computed (one grammar walk per row, in parallel).
        let logits = if rows.iter().any(|row| row.constraint.is_some()) {
            mlx::transforms::async_eval(&[&logits])?;
            let masks = std::thread::scope(|scope| {
                let workers = rows
                    .iter_mut()
                    .map(|row| {
                        let constraint = row.constraint.as_mut();
                        scope.spawn(move || {
                            constraint
                                .map(|constraint| constraint.compute_mask().map(|mask| vec![mask]))
                                .transpose()
                        })
                    })
                    .collect::<Vec<_>>();
                workers
                    .into_iter()
                    .map(|worker| {
                        worker
                            .join()
                            .map_err(|_| anyhow!("ragged constraint mask thread panicked"))?
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            apply_speculative_token_masks(&logits, &masks)?
        } else {
            logits
        };
        let next_arr = mlx::ops::reduction::argmax(&logits, -1, false)?;
        mlx::transforms::async_eval(&[&next_arr, &output.context_hidden])?;
        let next_tokens = next_arr.to_vec::<u32>()?;
        anyhow::ensure!(
            next_tokens.len() == batch_size,
            "ragged decode produced {} tokens for {batch_size} rows",
            next_tokens.len()
        );
        StageClock::mark(&mut stage_clock, "head", &[])?;
        let window_us = elapsed_us(window_started);
        let mut emitted = Vec::with_capacity(batch_size);
        for ((batch_row, row), &next_token) in rows.iter_mut().enumerate().zip(&next_tokens) {
            let context_row = slice_batch_row(&output.context_hidden, batch_row, target)?;
            row.pending_context_hidden = retain_context_tail(
                Some(&row.pending_context_hidden),
                &context_row,
                // As a B1 ordinary window: keep every raw target context so
                // the paused draft cache can resume contiguously.
                i32::MAX,
                target,
            )?;
            commit_constraint_token(&mut row.constraint, next_token)?;
            row.history.push(next_token);
            row.pending_tokens.push_back(next_token);
            row.counters.windows += 1;
            row.counters.ordinary_windows += 1;
            row.counters.ragged_ordinary_windows += 1;
            row.counters.window_us = row.counters.window_us.saturating_add(window_us);
            emitted.push(1);
        }
        let timing = DFlash2RaggedWindowTiming {
            rows: batch_size,
            positions: positions_before,
            accepted: vec![0; batch_size],
            emitted,
            cache_build_us,
            stages: stage_clock.map(|c| c.stages).unwrap_or_default(),
            window_us,
            start_uptime_ns: 0,
            end_uptime_ns: uptime_ns(),
        };
        Ok((batch_cache, timing))
    }

    /// Execute one equal-shape multi-row draft/verify window. Rows with a common
    /// accepted-prefix length keep their tensor cache. If the lengths diverge,
    /// restore the pre-verify target state and replay only each accepted input
    /// prefix through the exact Q=1 target path before returning ownership to
    /// the individual streams.
    pub(crate) fn fill_deferred_window_bn(
        rows: &mut [&mut Self],
        cache: Option<DFlash2TensorBatchCache>,
    ) -> Result<Option<DFlash2TensorBatchCache>> {
        anyhow::ensure!(
            rows.len() >= 2,
            "DFlash2 tensor batch requires at least two rows"
        );
        for row in rows.iter_mut() {
            row.settle_target_cache()?;
        }
        let batch_size = rows.len();
        let batch_size_i32 = i32::try_from(batch_size)?;
        let first_key = rows[0]
            .tensor_batch_key()?
            .ok_or_else(|| anyhow!("DFlash2 tensor row 0 is not ready"))?;
        for (batch_row, row) in rows.iter().enumerate().skip(1) {
            let key = row
                .tensor_batch_key()?
                .ok_or_else(|| anyhow!("DFlash2 tensor row {batch_row} is not ready"))?;
            anyhow::ensure!(
                first_key == key,
                "DFlash2 tensor rows have incompatible window shapes"
            );
        }

        let target = StreamOrDevice::default();
        let window_started = Instant::now();
        let draft_len = first_key.draft_len;
        anyhow::ensure!(
            draft_len > 0,
            "DFlash2 Q1 control windows must execute as B1 rows"
        );
        DFlash2VerifyPlan::build(&rows[0].verify_capabilities, batch_size, draft_len)?;
        let verify_len = draft_len + 1;
        let mask_token = rows[0].draft.config().dflash_config.mask_token_id;
        let reserved_mask = rows[0].draft.reserved_mask_token();
        let sampling_prepare_started = Instant::now();
        let mut exact_draws = Vec::with_capacity(batch_size);
        for row in rows.iter() {
            exact_draws.push(
                (row.request.sampler.temperature > 0.0
                    && !row.request.sampler.uses_position_keyed_v1()
                    && !row.request.sampler.requires_sampling_history())
                .then(|| TokenDraws::peek(&row.prng_state, verify_len))
                .transpose()?,
            );
        }
        let sampling_prepare_us = elapsed_us(sampling_prepare_started);

        let current_tokens = rows
            .iter()
            .map(|row| {
                row.history
                    .last()
                    .copied()
                    .ok_or_else(|| anyhow!("DFlash2 stream history is empty"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut blocks = Vec::with_capacity(batch_size * verify_len);
        for &current_token in &current_tokens {
            blocks.push(current_token);
            blocks.resize(blocks.len() + draft_len, mask_token);
        }
        let block_arr: Array = (
            &blocks[..],
            &[batch_size_i32, i32::try_from(verify_len)?][..],
        )
            .try_into()?;
        let context_rows = rows
            .iter()
            .map(|row| &row.pending_context_hidden)
            .collect::<Vec<_>>();
        let context_hidden = mlx::ops::shape::concatenate_on(&context_rows, 0, target)?;
        let mut batch_cache = match cache {
            Some(cache) => cache,
            None => {
                let draft_cache_rows = rows.iter().map(|row| &row.draft_cache).collect::<Vec<_>>();
                let draft = DFlash2DraftCache::stack_rows_on(&draft_cache_rows, target)?;
                let cap = rows
                    .iter()
                    .map(|row| row.target_cache_tokens())
                    .max()
                    .unwrap_or(1);
                let cap = i32::try_from(cap)?
                    .max(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF);
                let mut target_cache =
                    rows[0]
                        .model
                        .make_cache(batch_size_i32, cap, rows[0].model.cache_dtype())?;
                for (batch_row, row) in rows.iter().enumerate() {
                    ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                        &mut target_cache,
                        &row.target_cache,
                        batch_row,
                        0,
                    )?;
                }
                DFlash2TensorBatchCache {
                    target: target_cache,
                    draft,
                    batch_size,
                }
            }
        };
        anyhow::ensure!(
            batch_cache.batch_size == batch_size,
            "DFlash2 tensor cache width {} does not match {} active rows",
            batch_cache.batch_size,
            batch_size
        );
        let draft_started = Instant::now();
        let draft_tokens_arr = rows[0].draft.propose_greedy_on(
            rows[0].model,
            &block_arr,
            &context_hidden,
            &mut batch_cache.draft,
            target,
        )?;
        let draft_build_us = elapsed_us(draft_started);
        anyhow::ensure!(
            draft_tokens_arr.shape().as_slice() == [batch_size_i32, i32::try_from(draft_len)?],
            "DFlash2 B={batch_size} draft returned shape {:?} for budget {draft_len}",
            draft_tokens_arr.shape().as_slice()
        );
        let draft_schedule_started = Instant::now();
        mlx::transforms::async_eval(&[&draft_tokens_arr])?;
        let draft_schedule_us = elapsed_us(draft_schedule_started);

        let verify_started = Instant::now();
        let current_arr: Array = (&current_tokens[..], &[batch_size_i32, 1][..]).try_into()?;
        let verify_arr =
            mlx::ops::shape::concatenate_on(&[&current_arr, &draft_tokens_arr], 1, target)?;
        let positions = build_position_ids(
            i32::try_from(first_key.verify_start)? + first_key.rope_delta,
            verify_len as i32,
        )?;
        let position_rows = (0..batch_size).map(|_| &positions).collect::<Vec<_>>();
        let verify_positions = mlx::ops::shape::concatenate_on(&position_rows, 1, target)?;
        let snapshots = batch_cache
            .target
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for layer in &mut batch_cache.target {
            layer.begin_speculative_prefix_capture()?;
        }
        let target_mode = dflash2_target_forward_mode(rows[0].request.sampler);
        let verified = rows[0].model.dflash2_forward_target_on(
            &verify_arr,
            &verify_positions,
            Some(&mut batch_cache.target),
            &rows[0].draft.config().dflash_config.target_layer_ids,
            target_mode,
            target,
        )?;
        let verify_build_us = elapsed_us(verify_started);

        let projection_started = Instant::now();
        let projected_logits = rows[0]
            .model
            .dflash2_project_hidden_on(&verified.hidden, target)?;
        let all_unconstrained = rows.iter().all(|row| row.constraint.is_none());
        let mut host_sync_us = 0;
        let mut draft_tokens = if all_unconstrained {
            None
        } else {
            let host_sync_started = Instant::now();
            let tokens = materialize_dflash2_draft_tokens(
                &draft_tokens_arr,
                batch_size,
                draft_len,
                reserved_mask,
            )?;
            host_sync_us = elapsed_us(host_sync_started);
            Some(tokens)
        };
        let verified_logits = if all_unconstrained {
            projected_logits
        } else {
            let draft_tokens = draft_tokens
                .as_ref()
                .expect("constrained DFlash2 batch materializes draft tokens");
            let mut constrained_rows = Vec::with_capacity(batch_size);
            for (batch_row, row) in rows.iter().enumerate() {
                let logits = slice_batch_row(&projected_logits, batch_row, target)?;
                constrained_rows.push(constrain_dflash2_verified_logits(
                    row.constraint.as_ref(),
                    &logits,
                    &draft_tokens[batch_row],
                )?);
            }
            let verified_logits_refs = constrained_rows.iter().collect::<Vec<_>>();
            mlx::ops::shape::concatenate_on(&verified_logits_refs, 0, target)?
        };
        let verified_tokens_arr = (!first_key.sampled)
            .then(|| argmax_last(&verified_logits))
            .transpose()?;
        let mut prepared_sampling = Vec::with_capacity(batch_size);
        for (batch_row, row) in rows.iter().enumerate() {
            prepared_sampling.push(if first_key.sampled {
                let logits = slice_batch_row(&verified_logits, batch_row, target)?;
                prepare_dflash2_exact_sampling(
                    &logits,
                    row.request.sampler,
                    draft_len,
                    exact_draws[batch_row].is_some(),
                )?
            } else {
                None
            });
        }
        let projection_build_us = elapsed_us(projection_started);

        let verify_schedule_started = Instant::now();
        let mut eval_roots = vec![&verified.context_hidden];
        if let Some(tokens) = verified_tokens_arr.as_ref() {
            eval_roots.push(tokens);
        } else {
            eval_roots.push(&verified_logits);
        }
        mlx::transforms::async_eval(&eval_roots)?;
        let verify_schedule_us = elapsed_us(verify_schedule_started);
        let host_sync_started = Instant::now();
        let draft_tokens = match draft_tokens.take() {
            Some(tokens) => tokens,
            None => materialize_dflash2_draft_tokens(
                &draft_tokens_arr,
                batch_size,
                draft_len,
                reserved_mask,
            )?,
        };
        let greedy_tokens_flat = verified_tokens_arr
            .as_ref()
            .map(Array::to_vec::<u32>)
            .transpose()?;
        host_sync_us = host_sync_us.saturating_add(elapsed_us(host_sync_started));

        let sampling_started = Instant::now();
        let mut resolutions = Vec::with_capacity(batch_size);
        for batch_row in 0..batch_size {
            let greedy_tokens = greedy_tokens_flat
                .as_ref()
                .map(|tokens| &tokens[batch_row * verify_len..(batch_row + 1) * verify_len]);
            let resolution = if !first_key.sampled {
                let target_tokens = greedy_tokens
                    .ok_or_else(|| anyhow!("DFlash2 greedy verification tokens are absent"))?;
                resolve_speculative_tokens(&draft_tokens[batch_row], target_tokens)?
            } else if let (Some(prepared), Some(draws)) = (
                prepared_sampling[batch_row].take(),
                exact_draws[batch_row].as_ref(),
            ) {
                let target_tokens = prepared.sample(draws.uniforms())?;
                let resolution = resolve_exact_deterministic_target_tokens(
                    &draft_tokens[batch_row],
                    &target_tokens,
                )?;
                draws.commit(
                    &mut rows[batch_row].prng_state,
                    resolution.tokens_to_append.len(),
                )?;
                resolution
            } else {
                let logits = slice_batch_row(&verified_logits, batch_row, target)?;
                resolve_dflash2_window(
                    &draft_tokens[batch_row],
                    greedy_tokens,
                    &logits,
                    rows[batch_row].request.sampler,
                    &rows[batch_row].history,
                    &mut rows[batch_row].prng_state,
                )?
            };
            resolutions.push(resolution);
        }
        let sampling_us = sampling_prepare_us.saturating_add(elapsed_us(sampling_started));

        let keep_batch_cache = resolutions.iter().all(|resolution| {
            resolution.accepted_verify_input_len == resolutions[0].accepted_verify_input_len
        });
        let rollback_started = Instant::now();
        let context_rows = if keep_batch_cache {
            let accepted_len = resolutions[0].accepted_verify_input_len;
            if resolutions[0].needs_rollback {
                rows[0].model.dflash2_restore_target_prefix_on(
                    &mut batch_cache.target,
                    &snapshots,
                    accepted_len,
                    target,
                )?;
            } else {
                for layer in &mut batch_cache.target {
                    layer.discard_speculative_prefix_capture();
                }
            }
            (0..batch_size)
                .map(|batch_row| {
                    let context_row = slice_batch_row(&verified.context_hidden, batch_row, target)?;
                    if resolutions[batch_row].needs_rollback {
                        slice_sequence_prefix(&context_row, i32::try_from(accepted_len)?, target)
                    } else {
                        Ok(context_row)
                    }
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let accepted_lens = resolutions
                .iter()
                .map(|resolution| resolution.accepted_verify_input_len)
                .collect::<Vec<_>>();
            for (batch_row, &accepted_len) in accepted_lens.iter().enumerate() {
                anyhow::ensure!(
                    accepted_len > 0 && accepted_len <= verify_len,
                    "DFlash2 B={batch_size} row {batch_row} accepted invalid verify prefix {accepted_len}/{verify_len}"
                );
            }
            if first_key.sampled {
                rows[0].model.dflash2_restore_target_prefix_rows_on(
                    &mut batch_cache.target,
                    &snapshots,
                    &accepted_lens,
                    target,
                )?;
                let contexts = accepted_lens
                    .iter()
                    .enumerate()
                    .map(|(batch_row, &accepted_len)| {
                        let context_row =
                            slice_batch_row(&verified.context_hidden, batch_row, target)?;
                        slice_sequence_prefix(&context_row, i32::try_from(accepted_len)?, target)
                    })
                    .collect::<Result<Vec<_>>>()?;
                batch_cache.scatter_to_rows(rows)?;
                contexts
            } else {
                for (layer, snapshot) in batch_cache.target.iter_mut().zip(&snapshots) {
                    layer.restore(snapshot)?;
                }
                batch_cache.scatter_to_rows(rows)?;
                let mut replayed_contexts = Vec::with_capacity(batch_size);
                for (batch_row, row) in rows.iter_mut().enumerate() {
                    let accepted_len = accepted_lens[batch_row];
                    let mut context_steps = Vec::with_capacity(accepted_len);
                    for depth in 0..accepted_len {
                        let token = if depth == 0 {
                            current_tokens[batch_row]
                        } else {
                            draft_tokens[batch_row][depth - 1]
                        };
                        let input: Array = (&[token][..], &[1_i32, 1][..]).try_into()?;
                        let position = build_position_ids(
                            i32::try_from(first_key.verify_start.saturating_add(depth))?
                                + first_key.rope_delta,
                            1,
                        )?;
                        let replayed = row.model.dflash2_forward_target_on(
                            &input,
                            &position,
                            Some(&mut row.target_cache),
                            &row.draft.config().dflash_config.target_layer_ids,
                            dflash2_target_forward_mode(row.request.sampler),
                            target,
                        )?;
                        mlx::transforms::eval(&[&replayed.context_hidden])?;
                        context_steps.push(replayed.context_hidden);
                    }
                    let context_refs = context_steps.iter().collect::<Vec<_>>();
                    replayed_contexts.push(mlx::ops::shape::concatenate_on(
                        &context_refs,
                        1,
                        target,
                    )?);
                }
                replayed_contexts
            }
        };
        let rollback_us = elapsed_us(rollback_started);
        let window_us = elapsed_us(window_started);

        for ((batch_row, (row, resolution)), context_row) in rows
            .iter_mut()
            .zip(resolutions)
            .enumerate()
            .zip(context_rows)
        {
            let accepted_draft_len = resolution.accepted_draft_len;
            row.pending_context_hidden = context_row;
            row.counters.windows += 1;
            row.counters.drafted_tokens += draft_tokens[batch_row].len();
            row.counters.accepted_draft_tokens += resolution.accepted_draft_len;
            row.counters.exact_sampling.windows = row
                .counters
                .exact_sampling
                .windows
                .saturating_add(resolution.exact_sampling().windows);
            row.counters.exact_sampling.acceptance_draws = row
                .counters
                .exact_sampling
                .acceptance_draws
                .saturating_add(resolution.exact_sampling().acceptance_draws);
            row.counters.exact_sampling.residual_corrections = row
                .counters
                .exact_sampling
                .residual_corrections
                .saturating_add(resolution.exact_sampling().residual_corrections);
            row.counters.exact_sampling.bonus_samples = row
                .counters
                .exact_sampling
                .bonus_samples
                .saturating_add(resolution.exact_sampling().bonus_samples);
            if resolution.needs_rollback {
                row.counters.rollback_count += 1;
            }
            row.counters.draft_build_us =
                row.counters.draft_build_us.saturating_add(draft_build_us);
            row.counters.draft_schedule_us = row
                .counters
                .draft_schedule_us
                .saturating_add(draft_schedule_us);
            row.counters.verify_build_us =
                row.counters.verify_build_us.saturating_add(verify_build_us);
            row.counters.projection_build_us = row
                .counters
                .projection_build_us
                .saturating_add(projection_build_us);
            row.counters.sampling_us = row.counters.sampling_us.saturating_add(sampling_us);
            row.counters.verify_schedule_us = row
                .counters
                .verify_schedule_us
                .saturating_add(verify_schedule_us);
            row.counters.host_sync_us = row.counters.host_sync_us.saturating_add(host_sync_us);
            row.counters.rollback_us = row.counters.rollback_us.saturating_add(rollback_us);
            row.counters.window_us = row.counters.window_us.saturating_add(window_us);

            let context_tokens = row.history.len();
            let remaining = row
                .request
                .max_new_tokens
                .saturating_sub(row.emitted_new_tokens);
            let mut tokens_to_append = resolution.tokens_to_append;
            if let Some(stop_index) = tokens_to_append
                .iter()
                .position(|token| row.request.stop_token_ids.contains(token))
            {
                tokens_to_append.truncate(stop_index + 1);
            }
            tokens_to_append.truncate(remaining);
            if let Some(constraint) = row.constraint.as_ref() {
                constraint.truncate_invalid_speculative_bonus(&mut tokens_to_append)?;
            }
            anyhow::ensure!(
                !holds_reserved_token(&tokens_to_append, reserved_mask),
                "DFlash2 verification emitted reserved mask token {mask_token}"
            );
            let committed_tokens = tokens_to_append.len();
            for token in tokens_to_append {
                commit_constraint_token(&mut row.constraint, token)?;
                row.history.push(token);
                row.pending_tokens.push_back(token);
            }
            row.observe_adaptive_window(MtpDraftPolicyWindow::from_measured_components(
                draft_tokens[batch_row].len(),
                accepted_draft_len,
                committed_tokens,
                window_us,
                context_tokens,
                batch_size,
                draft_build_us.saturating_add(draft_schedule_us),
                verify_build_us.saturating_add(verify_schedule_us),
                projection_build_us,
                sampling_us,
                host_sync_us,
                rollback_us,
            ));
        }
        if keep_batch_cache {
            batch_cache.sync_draft_rows(rows)?;
            Ok(Some(batch_cache))
        } else {
            Ok(None)
        }
    }

    /// Flat-tree size of the next window when it verifies a long-context
    /// tree: the adaptive budget, when it is at most the profile's tree size
    /// (text whose drafts are rarely accepted gains from alternative
    /// branches; long accepted runs keep linear drafts), for a greedy,
    /// unconstrained request over a prompt long enough for the split-K tree
    /// attention, the tree's keys in one block size, on a target that
    /// certifies the tree.
    fn long_tree_nodes(&self) -> Option<usize> {
        static MAX_NODES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let max_nodes = *MAX_NODES.get_or_init(|| {
            ironmlx_core::m5_profile::setting(
                ironmlx_core::m5_profile::settings::DFLASH2_LONG_CONTEXT_TREE_NODES,
            )
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
        });
        // Trees replace the linear windows of low first-token acceptance
        // (their alternative branches recover rejected first drafts); the
        // linear budget policy keeps its state for when acceptance recovers.
        let budget = self.current_draft_budget();
        if self
            .first_accept
            .is_none_or(|rate| rate >= LONG_TREE_FIRST_ACCEPT)
            || budget > LONG_TREE_MAX_BUDGET
        {
            return None;
        }
        let nodes = max_nodes;
        let min_keys = mlx::metal::decode_d256_nax_active_min_keys();
        let base = i32::try_from(self.history.len().checked_sub(1)?).ok()?;
        (nodes > 0
            && nodes <= self.verify_capabilities.flat_tree_max_nodes
            && self.request.sampler.is_greedy()
            && self.constraint.is_none()
            && self.fixed_draft_budget().is_none()
            && min_keys > 0
            && base + 1 >= min_keys
            && mlx::fast::decode_block_keys(base + 1)
                == mlx::fast::decode_block_keys(base + 1 + nodes as i32))
        .then_some(nodes)
    }

    /// Apply a deferred tree commit, if any.
    fn settle_target_cache(&mut self) -> Result<()> {
        if let Some((snapshots, rows)) = self.pending_tree_commit.take() {
            self.model.dflash2_commit_tree_on(
                &mut self.target_cache,
                &snapshots,
                &rows,
                StreamOrDevice::default(),
            )?;
        }
        Ok(())
    }

    fn note_first_accept(&mut self, accepted: bool) {
        const ALPHA: f64 = 0.1;
        let sample = if accepted { 1.0 } else { 0.0 };
        self.first_accept = Some(match self.first_accept {
            Some(rate) => rate + ALPHA * (sample - rate),
            None => sample,
        });
    }

    fn fill_tree_window(&mut self, current_token: u32, max_nodes: usize) -> Result<()> {
        let window_started = Instant::now();
        let counters_before = self.counters.clone();
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        if remaining == 0 {
            return Ok(());
        }
        let mut stage_clock = StageClock::start()?;
        let tf_tree_profile = ironmlx_lm::models::dflash2::experimental_tree_profile();
        if tf_tree_profile {
            anyhow::ensure!(
                ironmlx_core::m5_profile::flag(
                    ironmlx_core::m5_profile::settings::DFLASH2_FLAT_TREE
                ),
                "experimental tf-v1 proposal requires flat-tree verification"
            );
        }
        let target_flat_tree = self.target_flat_tree();
        let draft_len = if tf_tree_profile {
            self.p2_options.tree_max_nodes.min(15)
        } else if target_flat_tree {
            // The lattice depth is bounded by the draft block and by the
            // node budget (a tree of `max_nodes` nodes is at most that deep);
            // the node budget is bounded by the target's certified flat tree.
            self.block_size.saturating_sub(1).min(max_nodes)
        } else {
            self.current_draft_budget()
        }
        .min(remaining);
        let mask_token = self.draft.config().dflash_config.mask_token_id;
        let mut block = Vec::with_capacity(draft_len + 1);
        block.push(current_token);
        block.resize(draft_len + 1, mask_token);
        let block_arr: Array =
            (&block[..], &[1_i32, i32::try_from(block.len())?][..]).try_into()?;

        let draft_started = Instant::now();
        let model = self.model;
        let pending = self.pending_tree_commit.take();
        let target_cache = &mut self.target_cache;
        // The previous tree's commit is queued behind this draft, while the
        // host reads the draft back and builds the tree.
        let mut settle = || -> Result<()> {
            if let Some((snapshots, rows)) = pending.as_ref() {
                model.dflash2_commit_tree_on(
                    target_cache,
                    snapshots,
                    rows,
                    StreamOrDevice::default(),
                )?;
            }
            Ok(())
        };
        let tree = self.draft.propose_tree_on(
            &mut settle,
            self.model,
            &block_arr,
            &self.pending_context_hidden,
            &mut self.draft_cache,
            ironmlx_lm::models::dflash2::DFlash2TreeSpec {
                max_nodes,
                children_per_node: if tf_tree_profile { 4 } else { 2 },
            },
            StreamOrDevice::default(),
        )?;
        self.counters.draft_build_us = self
            .counters
            .draft_build_us
            .saturating_add(elapsed_us(draft_started));
        StageClock::mark(&mut stage_clock, "draft", &[])?;
        if target_flat_tree
            || ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DFLASH2_FLAT_TREE)
        {
            return self.fill_flat_tree(
                current_token,
                &tree,
                max_nodes,
                remaining,
                window_started,
                stage_clock,
            );
        }
        let paths = tree.leaf_paths();
        anyhow::ensure!(
            !paths.is_empty() && paths.len() <= 8,
            "DFlash2 tree produced unsupported leaf count {}",
            paths.len()
        );
        let max_depth = paths.iter().map(Vec::len).max().unwrap_or(0);
        anyhow::ensure!(
            max_depth > 0 && max_depth <= draft_len,
            "DFlash2 tree depth {max_depth} exceeds proposal depth {draft_len}"
        );
        let verify_len = max_depth + 1;
        DFlash2VerifyPlan::build(&self.verify_capabilities, paths.len(), max_depth)?;

        let mut verify_tokens = Vec::with_capacity(paths.len() * verify_len);
        for path in &paths {
            verify_tokens.push(current_token);
            verify_tokens.extend(path.iter().map(|&node| tree.tokens[node]));
            verify_tokens.resize(verify_tokens.len() + (max_depth - path.len()), mask_token);
        }
        let verify_arr: Array = (
            verify_tokens.as_slice(),
            &[i32::try_from(paths.len())?, i32::try_from(verify_len)?][..],
        )
            .try_into()?;
        let verify_start = i32::try_from(self.history.len() - 1)? + self.rope_delta;
        let verify_positions = build_position_ids(verify_start, i32::try_from(verify_len)?)?;
        let verify_positions = mlx::ops::shape::broadcast_to(
            &verify_positions,
            &[
                3_i32,
                i32::try_from(paths.len())?,
                i32::try_from(verify_len)?,
            ][..],
        )?;

        let mut tree_cache = self.model.make_cache(
            i32::try_from(paths.len())?,
            self.target_cache_cap,
            self.model.cache_dtype(),
        )?;
        for row in 0..paths.len() {
            ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
                &mut tree_cache,
                &self.target_cache,
                row,
                0,
            )?;
        }
        let snapshots = tree_cache
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for layer in &mut tree_cache {
            layer.begin_speculative_prefix_capture()?;
        }
        let verify_started = Instant::now();
        let verified = self.model.dflash2_forward_target_on(
            &verify_arr,
            &verify_positions,
            Some(&mut tree_cache),
            &self.draft.config().dflash_config.target_layer_ids,
            dflash2_target_forward_mode(self.request.sampler),
            StreamOrDevice::default(),
        )?;
        self.counters.verify_build_us = self
            .counters
            .verify_build_us
            .saturating_add(elapsed_us(verify_started));
        let projection_started = Instant::now();
        let logits = self
            .model
            .dflash2_project_hidden_on(&verified.hidden, StreamOrDevice::default())?;
        self.counters.projection_build_us = self
            .counters
            .projection_build_us
            .saturating_add(elapsed_us(projection_started));
        let sampling_started = Instant::now();
        let target_tokens_arr = if self.request.sampler.is_greedy() {
            mlx::ops::reduction::argmax(&logits, -1, false)?
        } else {
            sample_tree_position_keyed_targets(
                &logits,
                self.request.sampler,
                &self.history,
                &tree,
                &paths,
                verify_len,
            )?
        };
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_started));
        let schedule_started = Instant::now();
        mlx::transforms::async_eval(&[&target_tokens_arr, &verified.context_hidden])?;
        self.counters.verify_schedule_us = self
            .counters
            .verify_schedule_us
            .saturating_add(elapsed_us(schedule_started));
        let host_sync_started = Instant::now();
        let target_tokens = target_tokens_arr.to_vec::<u32>()?;
        self.counters.host_sync_us = self
            .counters
            .host_sync_us
            .saturating_add(elapsed_us(host_sync_started));
        let accepted = resolve_tree_tokens(&tree, &paths, verify_len, &target_tokens)?;

        let rollback_started = Instant::now();
        let mut accepted_lens = vec![0_usize; paths.len()];
        accepted_lens[accepted.row] = accepted.accepted_nodes.len() + 1;
        self.model.dflash2_restore_target_prefix_rows_on(
            &mut tree_cache,
            &snapshots,
            &accepted_lens,
            StreamOrDevice::default(),
        )?;
        ironmlx_lm::core::cache::layer::adopt_layer_cache_rows(
            &mut self.target_cache,
            &tree_cache,
            0,
            accepted.row,
        )?;
        let context_row = slice_batch_row(
            &verified.context_hidden,
            accepted.row,
            StreamOrDevice::default(),
        )?;
        self.pending_context_hidden = slice_sequence_prefix(
            &context_row,
            i32::try_from(accepted.accepted_nodes.len() + 1)?,
            StreamOrDevice::default(),
        )?;
        self.counters.rollback_us = self
            .counters
            .rollback_us
            .saturating_add(elapsed_us(rollback_started));

        let accepted_draft_len = accepted.accepted_nodes.len();
        let mut tokens_to_append = accepted
            .accepted_nodes
            .iter()
            .map(|&node| tree.tokens[node])
            .collect::<Vec<_>>();
        tokens_to_append.push(accepted.bonus_token);
        if let Some(stop_index) = tokens_to_append
            .iter()
            .position(|token| self.request.stop_token_ids.contains(token))
        {
            tokens_to_append.truncate(stop_index + 1);
        }
        tokens_to_append.truncate(remaining);
        let committed_tokens = tokens_to_append.len();
        for token in tokens_to_append {
            self.history.push(token);
            self.pending_tokens.push_back(token);
        }
        self.counters.windows += 1;
        self.counters.tree_windows = self.counters.tree_windows.saturating_add(1);
        self.counters.tree_drafted_nodes = self
            .counters
            .tree_drafted_nodes
            .saturating_add(tree.tokens.len());
        self.counters.drafted_tokens = self
            .counters
            .drafted_tokens
            .saturating_add(tree.tokens.len());
        self.counters.accepted_draft_tokens = self
            .counters
            .accepted_draft_tokens
            .saturating_add(accepted_draft_len);
        self.counters.rollback_count = self.counters.rollback_count.saturating_add(1);
        let window_us = elapsed_us(window_started);
        self.counters.window_us = self.counters.window_us.saturating_add(window_us);
        self.observe_adaptive_window(MtpDraftPolicyWindow::from_measured_components(
            max_depth,
            accepted_draft_len,
            committed_tokens,
            window_us,
            self.history.len().saturating_sub(committed_tokens),
            // The leaf-path batch is one request's internal verify shape, not
            // independent scheduler rows. Keep it in the B1 cost regime so a
            // d=0 control window remains comparable with this tree window.
            1,
            self.counters
                .draft_build_us
                .saturating_sub(counters_before.draft_build_us),
            self.counters
                .verify_build_us
                .saturating_sub(counters_before.verify_build_us)
                .saturating_add(
                    self.counters
                        .verify_schedule_us
                        .saturating_sub(counters_before.verify_schedule_us),
                ),
            self.counters
                .projection_build_us
                .saturating_sub(counters_before.projection_build_us),
            self.counters
                .sampling_us
                .saturating_sub(counters_before.sampling_us),
            self.counters
                .host_sync_us
                .saturating_sub(counters_before.host_sync_us),
            self.counters
                .rollback_us
                .saturating_sub(counters_before.rollback_us),
        ));
        Ok(())
    }

    fn fill_flat_tree(
        &mut self,
        current_token: u32,
        tree: &DFlash2DraftTree,
        max_nodes: usize,
        remaining: usize,
        started: Instant,
        mut stage_clock: Option<StageClock>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.request.sampler.is_greedy()
                && (self.experimental_fixed_budget.is_some() || self.target_flat_tree()),
            "flat tree requires greedy sampling and a fixed or target-certified tree budget"
        );
        anyhow::ensure!(
            tree.tokens.len() <= max_nodes,
            "DFlash2 flat tree has {} nodes, configured maximum is {max_nodes}",
            tree.tokens.len(),
        );
        let history_before = self.history.len();
        let mut tokens = vec![current_token];
        tokens.extend_from_slice(&tree.tokens);
        let mut parents = vec![-1];
        parents.extend(tree.parents.iter().map(|p| p + 1));
        let input: Array = (tokens.as_slice(), &[1, tokens.len() as i32][..]).try_into()?;
        let snapshots = self
            .target_cache
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for cache in &mut self.target_cache {
            cache.begin_speculative_prefix_capture()?;
        }
        let begin = Instant::now();
        let verified = self.model.dflash2_forward_tree_on(
            &input,
            &parents,
            (self.history.len() - 1) as i32 + self.rope_delta,
            &mut self.target_cache,
            &self.draft.config().dflash_config.target_layer_ids,
            StreamOrDevice::default(),
        )?;
        self.counters.verify_build_us += elapsed_us(begin);
        StageClock::mark(
            &mut stage_clock,
            "verify",
            &[&verified.hidden, &verified.context_hidden],
        )?;
        let begin = Instant::now();
        let logits = self
            .model
            .dflash2_project_hidden_on(&verified.hidden, StreamOrDevice::default())?;
        let predictions = mlx::ops::reduction::argmax(&logits, -1, false)?;
        self.counters.projection_build_us += elapsed_us(begin);
        let begin = Instant::now();
        mlx::transforms::async_eval(&[&predictions, &verified.context_hidden])?;
        self.counters.verify_schedule_us += elapsed_us(begin);
        let begin = Instant::now();
        let predictions = predictions.to_vec::<u32>()?;
        self.counters.host_sync_us += elapsed_us(begin);
        StageClock::mark(&mut stage_clock, "head", &[])?;
        let mut rows = vec![0_i32];
        loop {
            let last = *rows.last().unwrap() as usize;
            let next = (last + 1..tokens.len())
                .find(|&i| parents[i] == last as i32 && tokens[i] == predictions[last]);
            match next {
                Some(i) => rows.push(i as i32),
                None => break,
            }
        }
        let accepted = rows.len() - 1;
        let bonus = predictions[*rows.last().unwrap() as usize];
        self.note_first_accept(rows.get(1) == Some(&1));
        let begin = Instant::now();
        // The commit is queued behind the next window's draft.
        self.pending_tree_commit = Some((snapshots, rows.clone()));
        let indices: Array = (rows.as_slice(), &[rows.len() as i32][..]).try_into()?;
        self.pending_context_hidden =
            mlx::ops::indexing::take(&verified.context_hidden, &indices, 1)?;
        self.counters.rollback_us += elapsed_us(begin);
        if stage_clock.is_some() {
            let arrays = cache_barrier_arrays(&self.target_cache, &self.pending_context_hidden);
            StageClock::mark(&mut stage_clock, "commit", &arrays)?;
        }
        let mut append = rows[1..]
            .iter()
            .map(|&r| tokens[r as usize])
            .collect::<Vec<_>>();
        append.push(bonus);
        if let Some(i) = append
            .iter()
            .position(|t| self.request.stop_token_ids.contains(t))
        {
            append.truncate(i + 1);
        }
        append.truncate(remaining);
        for token in append {
            self.history.push(token);
            self.pending_tokens.push_back(token);
        }
        StageClock::finish(
            stage_clock,
            "tree",
            tree.tokens.len(),
            accepted,
            self.history.len() - history_before,
            history_before,
        );
        self.counters.windows += 1;
        self.counters.tree_windows += 1;
        if self.counters.last_window_ragged == Some(true) {
            self.counters.ragged_to_tree_switches += 1;
        }
        self.counters.last_window_ragged = Some(false);
        self.counters.tree_drafted_nodes += tree.tokens.len();
        self.counters.drafted_tokens += tree.tokens.len();
        self.counters.accepted_draft_tokens += accepted;
        self.counters.rollback_count += 1;
        let window_us = elapsed_us(started);
        self.counters.window_us += window_us;
        let _ = (max_nodes, window_us);
        Ok(())
    }

    /// Most proposals of one window tree this request verifies; 0 when it
    /// runs chains. Every row's token has to be picked on the device for the
    /// next draft to follow it there; a constrained request checks the picks
    /// on its path against the grammar afterwards.
    fn row_tree_nodes(&self) -> usize {
        let sampler = self.request.sampler;
        let picked_on_device = sampler.is_greedy()
            || sampler.temperature > 0.0
                && (1..=self.model.dflash2_window_top_k()).contains(&sampler.top_k.unwrap_or(0))
                && !sampler.uses_position_keyed_v1()
                && !sampler.requires_sampling_history();
        if self.path_width_policy().is_none() || !picked_on_device {
            return 0;
        }
        self.model
            .dflash2_window_tree_rows()
            .saturating_sub(1)
            .min(self.block_size.saturating_sub(1))
    }

    /// One window over a proposal tree: the drafter grows it best first on
    /// the device, the width policy keeps its leading proposals, the target
    /// verifies them in one pass and the path its tokens take is committed.
    /// The next tree is drafted behind the verify, on the context and anchor
    /// the device resolves.
    fn fill_row_tree_window(&mut self, current_token: u32) -> Result<()> {
        let mut window = match self.lookup_window(current_token)? {
            Some(window) => window,
            None => {
                let mut drafted = [self.draft_row_tree(current_token)?];
                Self::start_row_trees(&[self], &mut drafted)?;
                let [Some(drafted)] = drafted else {
                    return Ok(());
                };
                let mut window = self.plan_row_tree(drafted)?;
                self.offer_lookup_rows(&mut window)?;
                window
            }
        };
        self.open_row_tree(&mut window)?;
        let t = StreamOrDevice::default();
        let verify_started = Instant::now();
        let verified = self.model.dflash2_forward_window_on(
            window.started.take(),
            &window.ids,
            &window.parents,
            window.start,
            &mut self.target_cache,
            &self.draft.config().dflash_config.target_layer_ids,
            t,
        )?;
        self.counters.verify_build_us = self
            .counters
            .verify_build_us
            .saturating_add(elapsed_us(verify_started));
        StageClock::mark(
            &mut window.stage_clock,
            "verify",
            &[&verified.hidden, &verified.context_hidden],
        )?;
        let projection_started = Instant::now();
        let logits = self.model.dflash2_project_hidden_on(&verified.hidden, t)?;
        self.counters.projection_build_us = self
            .counters
            .projection_build_us
            .saturating_add(elapsed_us(projection_started));
        let head = self.pick_row_tree(&window, verified.context_hidden, logits)?;
        let mut head = [(0, window, head)];
        let next = Self::draft_next_row_trees(&mut [self], &mut head)?.pop();
        let [(_, window, head)] = head;
        self.commit_row_tree(window, head, next.flatten(), false)
    }

    /// Most rows of a window this request can share with others now, or 0.
    pub(crate) fn shared_tree_rows(&self) -> usize {
        if self.finished
            || !self.pending_tokens.is_empty()
            || self.current_draft_budget() == 0
            || self.p2_options.tree_max_nodes > 0
            || self.long_tree_nodes().is_some()
            || self.row_tree_nodes() == 0
            || self
                .request
                .max_new_tokens
                .saturating_sub(self.emitted_new_tokens)
                == 0
        {
            return 0;
        }
        self.model.dflash2_shared_window_rows()
    }

    /// [`Self::fill_row_tree_window`] for several requests of one model in
    /// one pass. Each gets the tokens of its own window; only the widths,
    /// which share the pass's rows, may differ. One result per stream.
    pub(crate) fn fill_shared_row_tree_windows(
        streams: &mut [&mut Self],
        policy: &mut SharedWidthPolicy,
    ) -> Vec<Result<()>> {
        let mut results: Vec<Result<()>> = streams.iter().map(|_| Ok(())).collect();
        let mut drafted = Vec::with_capacity(streams.len());
        for (stream, result) in streams.iter_mut().zip(&mut results) {
            let draft = match stream.history.last().copied() {
                Some(token) => stream.draft_row_tree(token),
                None => Err(anyhow!("DFlash2 stream history is empty")),
            };
            drafted.push(draft.unwrap_or_else(|error| {
                *result = Err(error);
                None
            }));
        }
        if let Err(error) = Self::start_row_trees(streams, &mut drafted) {
            let error = format!("{error:#}");
            for (draft, result) in drafted.iter_mut().zip(&mut results) {
                if draft.take().is_some() {
                    *result = Err(anyhow!("shared DFlash2 window start: {error}"));
                }
            }
        }
        let mut windows: Vec<(usize, TreeWindow)> = Vec::with_capacity(streams.len());
        for (index, draft) in drafted.into_iter().enumerate() {
            let Some(draft) = draft else { continue };
            match streams[index].plan_row_tree(draft) {
                Ok(window) => windows.push((index, window)),
                Err(error) => results[index] = Err(error),
            }
        }
        let limit = streams
            .iter()
            .map(|stream| stream.model.dflash2_shared_window_rows())
            .min()
            .unwrap_or(0);
        if windows.len() > 1 {
            let reach: Vec<&[f64]> = windows.iter().map(|(_, w)| w.reach.as_slice()).collect();
            let widths = policy.widths(&reach, limit);
            for ((_, window), width) in windows.iter_mut().zip(widths) {
                window.width = width;
            }
        }
        if let [(index, window)] = windows.as_mut_slice() {
            if let Err(error) = streams[*index].offer_lookup_rows(window) {
                results[*index] = Err(error);
                windows.clear();
            }
        }
        let requests = windows.len();
        let rows = windows.iter().map(|(_, w)| w.width + 1).sum::<usize>();
        let before: usize = streams.iter().map(|s| s.history.len()).sum();
        let shared = Self::verify_shared_row_trees(streams, &mut windows);
        match shared {
            Ok(outputs) => {
                let mut heads = Vec::with_capacity(windows.len());
                for ((index, window), (context, logits)) in windows.into_iter().zip(outputs) {
                    match streams[index].pick_row_tree(&window, context, logits) {
                        Ok(head) => heads.push((index, window, head)),
                        Err(error) => results[index] = Err(error),
                    }
                }
                match Self::draft_next_row_trees(streams, &mut heads) {
                    Ok(next) => {
                        for ((index, window, head), next) in heads.into_iter().zip(next) {
                            results[index] =
                                streams[index].commit_row_tree(window, head, next, true);
                        }
                    }
                    Err(error) => {
                        let error = format!("{error:#}");
                        for (index, _, _) in heads {
                            results[index] = Err(anyhow!("shared DFlash2 draft: {error}"));
                        }
                    }
                }
            }
            Err(error) => {
                let error = format!("{error:#}");
                for (index, _) in &windows {
                    results[*index] = Err(anyhow!("shared DFlash2 window: {error}"));
                }
            }
        }
        let after: usize = streams.iter().map(|s| s.history.len()).sum();
        if requests > 1 && results.iter().all(Result::is_ok) {
            policy.observe(requests, rows, after - before);
        }
        results
    }

    /// Submits the verify's first layer over every proposal of the drafted
    /// windows, for the device to run while the host waits for the
    /// probabilities and picks how many to verify.
    fn start_row_trees(streams: &[&mut Self], drafted: &mut [Option<TreeDraft>]) -> Result<()> {
        let mut windows = Vec::with_capacity(drafted.len());
        let mut model = None;
        for (stream, draft) in streams.iter().zip(drafted.iter()) {
            if let Some(draft) = draft {
                model = Some(stream.model);
                windows.push((&draft.ids, &draft.device_parents, &stream.target_cache[..]));
            }
        }
        let Some(model) = model else {
            return Ok(());
        };
        let started = model.dflash2_start_shared_verify_on(&windows, StreamOrDevice::default())?;
        for (draft, started) in drafted.iter_mut().flatten().zip(started) {
            draft.started = started;
        }
        Ok(())
    }

    /// Each window's context features and logits.
    fn verify_shared_row_trees(
        streams: &mut [&mut Self],
        windows: &mut [(usize, TreeWindow)],
    ) -> Result<Vec<(Array, Array)>> {
        let t = StreamOrDevice::default();
        for (index, window) in windows.iter_mut() {
            streams[*index].open_row_tree(window)?;
        }
        let verify_started = Instant::now();
        let Some(&(first, _)) = windows.first() else {
            return Ok(Vec::new());
        };
        let (model, draft) = (streams[first].model, streams[first].draft);
        let captures = &draft.config().dflash_config.target_layer_ids;
        let verified = if let [(index, window)] = windows {
            model.dflash2_forward_window_on(
                window.started.take(),
                &window.ids,
                &window.parents,
                window.start,
                &mut streams[*index].target_cache,
                captures,
                t,
            )?
        } else {
            let mut lanes = Vec::with_capacity(windows.len());
            let mut of = windows.iter_mut().peekable();
            for (index, stream) in streams.iter_mut().enumerate() {
                if let Some((_, window)) = of.next_if(|(own, _)| *own == index) {
                    lanes.push(DFlash2WindowLane {
                        started: window.started.take(),
                        ids: window.ids.clone(),
                        parents: &window.parents,
                        start: window.start,
                        cache: &mut stream.target_cache,
                    });
                }
            }
            model.dflash2_forward_shared_window_on(&mut lanes, captures, t)?
        };
        let logits = model.dflash2_project_hidden_on(&verified.hidden, t)?;
        let build_us = elapsed_us(verify_started);
        let mut first_row = 0_i32;
        windows
            .iter()
            .map(|(index, window)| {
                let counters = &mut streams[*index].counters;
                counters.verify_build_us = counters.verify_build_us.saturating_add(build_us);
                let end = first_row + i32::try_from(window.width + 1)?;
                let own = |rows: &Array| {
                    mlx::ops::indexing::slice_on(
                        rows,
                        [0, first_row, 0],
                        [1, end, rows.shape_at(2)],
                        t,
                    )
                };
                let parts = (own(&verified.context_hidden)?, own(&logits)?);
                first_row = end;
                Ok(parts)
            })
            .collect()
    }

    /// The window's proposal tree.
    fn draft_row_tree(&mut self, current_token: u32) -> Result<Option<TreeDraft>> {
        let window_started = Instant::now();
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        if remaining == 0 {
            return Ok(None);
        }
        let stage_clock = StageClock::start()?;
        let t = StreamOrDevice::default();
        let (positions, nodes) = (self.block_size - 1, self.row_tree_nodes());
        // Proposals for ordinary text need only the vocabulary's first ids.
        const RECENT: usize = 64;
        let common = self
            .model
            .dflash2_common_vocab()
            .is_some_and(|(first, specials)| {
                self.history
                    .iter()
                    .rev()
                    .take(RECENT)
                    .all(|&token| token < first || token >= specials)
            });
        let draft_started = Instant::now();
        let current: Array = (&[current_token][..], &[1_i32, 1][..]).try_into()?;
        // A sampled request that named no seed draws its trees and verifies
        // them by rejection sampling; its windows' noise follows the key.
        let sampler = self.request.sampler;
        let rejecting = !sampler.is_greedy()
            && !sampler.seed_given
            && self.model.dflash2_rejection_sampling()
            && (1..=self.model.dflash2_window_top_k()).contains(&sampler.top_k.unwrap_or(0));
        let draft = match self.chained.take() {
            Some(draft) => draft,
            None => {
                let draw = if rejecting {
                    Some(self.tree_draw(DRAW_SALT)?)
                } else {
                    None
                };
                let drawn = draw.is_some();
                let mut lane = [DFlash2DraftLane {
                    anchor: current.clone(),
                    context: self.pending_context_hidden.clone(),
                    kept: None,
                    common,
                    draw,
                    cache: &mut self.draft_cache,
                }];
                self.draft
                    .propose_rows_on(self.model, [positions, nodes], &mut lane, t)?
                    .and_then(|mut rows| rows.pop())
                    .map(|rows| ChainedDraft::from_rows(rows, drawn))
                    .ok_or_else(|| anyhow!("DFlash2 proposal tree kernels unavailable"))?
            }
        };
        let rejecting = rejecting && draft.draws.is_some();
        let tree_parents = draft
            .parents
            .ok_or_else(|| anyhow!("DFlash2 chained draft is not a tree"))?;
        self.counters.draft_build_us = self
            .counters
            .draft_build_us
            .saturating_add(elapsed_us(draft_started));
        let ids = mlx::ops::shape::concatenate_on(&[&current, &draft.tokens], 1, t)?;
        let root: Array = (&[-1_i32][..], &[1_i32][..]).try_into()?;
        let device_parents = mlx::ops::shape::concatenate_on(&[&root, &tree_parents], 0, t)?;
        Ok(Some(TreeDraft {
            window_started,
            stage_clock,
            current_token,
            remaining,
            common,
            rejecting,
            ids,
            proposals: draft.tokens,
            tree_parents,
            device_parents,
            confidence: draft.confidence,
            draws: draft.draws,
            started: None,
        }))
    }

    /// This window's 64 random bits for one use.
    fn window_key(&mut self, salt: u64) -> Result<u64> {
        let key = self.request_key()?;
        Ok(position_bits(key ^ salt, self.counters.windows as u64))
    }

    fn request_key(&mut self) -> Result<u64> {
        if let Some(key) = self.sample_key {
            return Ok(key);
        }
        let state = self.prng_state.to_vec::<u32>()?;
        let key = state
            .iter()
            .fold(0, |key, &word| (key << 32) | u64::from(word));
        Ok(*self.sample_key.insert(key))
    }

    fn tree_draw(&mut self, salt: u64) -> Result<chain::Draw> {
        Ok(chain::Draw {
            seed: self.window_key(salt)?,
            temperature: self.request.sampler.temperature,
        })
    }

    /// Reads the tree and picks how many of its proposals to verify.
    fn plan_row_tree(&mut self, draft: TreeDraft) -> Result<TreeWindow> {
        let history_before = self.history.len();
        let host_sync_started = Instant::now();
        let confidence = draft.confidence.to_vec::<f32>()?;
        let mut parents = vec![-1_i32];
        parents.extend(draft.tree_parents.to_vec::<i32>()?);
        let drafted = if self.lookup_rows() {
            draft.proposals.to_vec::<u32>()?
        } else {
            Vec::new()
        };
        self.counters.host_sync_us = self
            .counters
            .host_sync_us
            .saturating_add(elapsed_us(host_sync_started));
        let offered = confidence.len().min(draft.remaining);
        let (width, reach) = self
            .path_width_policy()
            .map_or((offered, vec![1.0; offered + 1]), |policy| {
                policy.tree_width(&confidence[..offered], &parents[1..=offered])
            });
        Ok(TreeWindow {
            window_started: draft.window_started,
            stage_clock: draft.stage_clock,
            current_token: draft.current_token,
            remaining: draft.remaining,
            common: draft.common,
            rejecting: draft.rejecting,
            draws: draft.draws,
            started: draft.started,
            history_before,
            start: i32::try_from(history_before - 1)? + self.rope_delta,
            width: width.clamp(1, offered.max(1)),
            reach,
            confidence,
            parents,
            ids: draft.ids,
            drafted,
            lookup: None,
            chain: Vec::new(),
            ahead: 0,
            chain_only: false,
            token_draws: None,
            row_uniforms: Vec::new(),
            uniforms: None,
            snapshots: Vec::new(),
        })
    }

    /// Whether this request's trees may take a lookup chain (see
    /// [`Self::offer_lookup_rows`]).
    fn lookup_rows(&self) -> bool {
        self.model.dflash2_lookup_rows()
    }

    /// Tokens of the history the request has written itself.
    fn written(&self) -> usize {
        self.history
            .len()
            .saturating_sub(self.request.prompt_ids.len())
    }

    /// Joins to a request's tree the tokens that followed an earlier
    /// occurrence of its latest ones: a request that repeats text finds there
    /// what the drafter's window and block do not reach. The chain shares the
    /// drafter's rows as far as they agree and goes on below the last of
    /// them, in the rows the tree leaves and in as many of the drafter's
    /// least likely ones as this request's chains have earned: where both
    /// went on from one row, how often the target took the chain's token.
    /// The target picks every row's token as it does without the chain, a
    /// sampled one by the row's draw, and a row of the chain is kept where it
    /// holds that token: the output is the same text, or a draw from the same
    /// distribution.
    fn offer_lookup_rows(&mut self, window: &mut TreeWindow) -> Result<()> {
        let most = self.row_tree_nodes().min(window.remaining);
        let width = window.width;
        if !self.lookup_rows()
            || window.started.is_some()
            || window.drafted.len() < width
            || most < width
        {
            return Ok(());
        }
        // Read a window further: whether the occurrence goes on decides if
        // the next tree is drafted (see [`Self::lookup_goes_on`]).
        let Some(found) = self
            .lookup
            .chain(&self.history, self.written(), 2 * most + 1)
        else {
            return Ok(());
        };
        let chain = found[..found.len().min(most)].to_vec();
        let beyond = found.len() - chain.len();
        window.chain = found;
        let Some(super::dflash2_lookup::Joined {
            keep,
            from,
            shared,
            take,
        }) = super::dflash2_lookup::join(
            &window.parents,
            &window.drafted,
            width,
            &chain,
            most,
            // Half a window's worth of a chain's tokens taken one after
            // another: the request is copying, and the chain takes every
            // row below the path it shares with the tree.
            if self.lookup_streak >= LOOKUP_STREAK / 2 {
                1.0
            } else {
                self.lookup_trust
            },
        )
        else {
            return Ok(());
        };
        let t = StreamOrDevice::default();
        let kept = mlx::ops::indexing::slice_on(&window.ids, [0, 0], [1, keep as i32 + 1], t)?;
        let tokens: Array = (&chain[shared..shared + take], &[1, take as i32][..]).try_into()?;
        window.ids = mlx::ops::shape::concatenate_on(&[&kept, &tokens], 1, t)?;
        window.parents.truncate(keep + 1);
        window.parents.push(from as i32);
        window
            .parents
            .extend((keep + 1..keep + take).map(|row| row as i32));
        window.confidence.truncate(keep);
        window.confidence.resize(keep + take, 0.0);
        window.width = keep + take;
        window.lookup = Some((keep, from));
        window.ahead = chain.len() - (shared + take) + beyond;
        Ok(())
    }

    /// A window of a lookup chain alone, for a request that has taken a
    /// window's worth of its chains' tokens one after another: it is copying
    /// text, and the chain holds what a tree would. No tree is drafted for
    /// such a window (see [`Self::lookup_goes_on`]); one that was is dropped.
    /// Its rows' context waits for the next draft with the context before
    /// it. The chain is the one [`Self::offer_lookup_rows`] would join to a
    /// tree; after two windows' worth of its tokens the window is as wide as
    /// the target verifies a chain.
    fn lookup_window(&mut self, current_token: u32) -> Result<Option<TreeWindow>> {
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        let tree = self.row_tree_nodes().min(remaining);
        if tree == 0
            || !self.lookup_rows()
            || self.lookup_streak < LOOKUP_STREAK
            || self.pending_context_hidden.shape_at(1) > LOOKUP_PENDING_ROWS
        {
            return Ok(None);
        }
        let wide = self
            .model
            .dflash2_chain_window_rows()
            .saturating_sub(1)
            .min(remaining);
        let Some(chain) =
            self.lookup
                .chain(&self.history, self.written(), wide.max(tree) + tree + 1)
        else {
            return Ok(None);
        };
        let most = if self.lookup_streak >= 2 * LOOKUP_STREAK && chain.len() >= wide {
            wide.max(tree)
        } else {
            tree
        };
        if chain.len() < most {
            return Ok(None);
        }
        if self.chained.take().is_some() {
            // The tree drafted behind the last window took its context in.
            let t = StreamOrDevice::default();
            let width = self.pending_context_hidden.shape_at(2);
            self.pending_context_hidden = mlx::ops::indexing::slice_on(
                &self.pending_context_hidden,
                [0, 0, 0],
                [1, 0, width],
                t,
            )?;
        }
        let mut ids = vec![current_token];
        ids.extend(&chain[..most]);
        let ids: Array = (ids.as_slice(), &[1, i32::try_from(most)? + 1][..]).try_into()?;
        let history_before = self.history.len();
        Ok(Some(TreeWindow {
            window_started: Instant::now(),
            stage_clock: StageClock::start()?,
            current_token,
            remaining,
            common: false,
            rejecting: false,
            draws: None,
            started: None,
            history_before,
            start: i32::try_from(history_before - 1)? + self.rope_delta,
            width: most,
            reach: vec![1.0; most + 1],
            confidence: vec![0.0; most],
            parents: (-1..i32::try_from(most)?).collect(),
            ids,
            drafted: Vec::new(),
            lookup: Some((0, 0)),
            ahead: chain.len() - most,
            chain,
            chain_only: true,
            token_draws: None,
            row_uniforms: Vec::new(),
            uniforms: None,
            snapshots: Vec::new(),
        }))
    }

    /// Whether the window after this one is expected to be a lookup chain
    /// alone: this one holds a chain up to its last row, the chain's
    /// occurrence goes on for another window, and the request is copying
    /// (see [`Self::lookup_window`]). No tree is then drafted behind this
    /// window's verify; if the next window turns out to need one, it drafts
    /// it first.
    fn lookup_goes_on(&self, window: &TreeWindow) -> bool {
        let most = self.row_tree_nodes();
        window.lookup.is_some()
            && window.width == most
            && window.ahead > most
            && self.lookup_streak >= LOOKUP_STREAK
    }

    /// Settles the window's rows and readies the caches for its verify.
    fn open_row_tree(&mut self, window: &mut TreeWindow) -> Result<()> {
        let t = StreamOrDevice::default();
        let rows = window.width + 1;
        let rows_i32 = i32::try_from(rows)?;
        let parents = &mut window.parents;
        parents.truncate(rows);
        let mut depths = vec![0_i32; rows];
        for row in 1..rows {
            depths[row] = depths[parents[row] as usize] + 1;
        }
        // One uniform for each output position, whichever window reaches it:
        // the rows' logits do not depend on the windows either, so a seed
        // gives the same text however the widths fall. Rows at the same depth
        // are alternatives for one position.
        let sampling_started = Instant::now();
        if !self.request.sampler.is_greedy() {
            let draws = TokenDraws::peek(&self.prng_state, rows)?;
            window.row_uniforms = depths
                .iter()
                .map(|&depth| draws.uniforms()[depth as usize])
                .collect();
            window.uniforms = Some((window.row_uniforms.as_slice(), &[rows_i32][..]).try_into()?);
            window.token_draws = Some(draws);
        }
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_started));
        StageClock::mark(&mut window.stage_clock, "draft", &[&window.ids])?;
        window.snapshots = self
            .target_cache
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for layer in &mut self.target_cache {
            layer.begin_speculative_prefix_capture()?;
        }
        window.ids = mlx::ops::indexing::slice_on(&window.ids, [0, 0], [1, rows_i32], t)?;
        Ok(())
    }

    /// Submits the target's picks after every row, and the next tree on the
    /// path they take.
    fn pick_row_tree(
        &mut self,
        window: &TreeWindow,
        context_hidden: Array,
        logits: Array,
    ) -> Result<TreeHead> {
        let t = StreamOrDevice::default();
        let rows = window.width + 1;
        let rows_i32 = i32::try_from(rows)?;
        let sampler = self.request.sampler;
        let rejecting = window.rejecting;
        let uniforms = &window.uniforms;
        let sampling_started = Instant::now();
        // The target's token after every row, and whether the device's pick
        // is the sampler's.
        let (picked, certain) = match uniforms {
            None => (argmax_last(&logits)?, None),
            Some(uniforms) => {
                let width = logits.shape_at(2);
                let filters = chain::WindowSampling {
                    temperature: sampler.temperature,
                    top_k: sampler.top_k.unwrap_or(0),
                    top_p: sampler.top_p.unwrap_or(1.0),
                    min_p: sampler.min_p.unwrap_or(0.0),
                };
                let logits = logits.reshape(&[rows_i32, width][..])?;
                let sampled = match &window.draws {
                    Some(draws) if rejecting => {
                        let key = self.window_key(TEST_SALT)?;
                        let seeds: Vec<u32> = (0..rows as u64)
                            .flat_map(|row| {
                                let seed = position_bits(key, row);
                                [seed as u32, (seed >> 32) as u32]
                            })
                            .collect();
                        let seeds = Array::try_from((seeds.as_slice(), [rows_i32, 2]))?;
                        // A lookup chain's rows are none the drafter drew.
                        let drawn = window.lookup.map_or(rows_i32, |(kept, _)| kept as i32 + 1);
                        chain::reject_window_on(&logits, &seeds, filters, draws, drawn, t)?
                    }
                    _ => chain::sample_window_on(&logits, uniforms, filters, t)?,
                };
                let (tokens, certain) =
                    sampled.ok_or_else(|| anyhow!("DFlash2 window sampling layout"))?;
                (tokens, Some(certain))
            }
        };
        let picked = picked.reshape(&[1, rows_i32][..])?;
        // A constrained request checks what each row's filters can keep
        // against its grammar: the candidates the device read for the rows.
        let candidates = match (&self.constraint, uniforms) {
            (Some(_), Some(_)) => {
                let width = logits.shape_at(2);
                Some(
                    chain::window_candidates_on(
                        &logits.reshape(&[rows_i32, width][..])?,
                        sampler.top_k.unwrap_or(0),
                        t,
                    )?
                    .ok_or_else(|| anyhow!("DFlash2 window candidates layout"))?,
                )
            }
            _ => None,
        };
        // A row a draw of whose own a constrained, unseeded request has to
        // take again draws it apart from the window's.
        let repick_key = if rejecting && self.constraint.is_some() {
            Some(self.window_key(REPICK_SALT)?)
        } else {
            None
        };
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_started));
        let schedule_started = Instant::now();
        let mut outputs = vec![&picked, &context_hidden];
        outputs.extend(certain.as_ref());
        if let Some((ids, values)) = &candidates {
            outputs.extend([ids, values]);
        }
        mlx::transforms::async_eval(&outputs)?;
        let proposals = mlx::ops::indexing::slice_on(&window.ids, [0, 1], [1, rows_i32], t)?;
        // The path's context rows in order, filled up behind it.
        let mut next = None;
        // A chain-only window leaves the draft its context rows to take in
        // together: the tree after it is drafted when its window starts.
        if window.remaining > rows && !window.chain_only && !self.lookup_goes_on(window) {
            let parents: Array = (window.parents.as_slice(), &[rows_i32][..]).try_into()?;
            let (kept, anchor, path) = chain::resolve_tree_on(&proposals, &parents, &picked, t)?;
            let context = mlx::ops::indexing::take_on(&context_hidden, &path, 1, t)?;
            let draw = if window.rejecting {
                Some(self.tree_draw(DRAW_SALT ^ NEXT_SALT)?)
            } else {
                None
            };
            next = Some(NextDraft {
                anchor,
                context,
                kept,
                draw,
            });
        }
        self.counters.verify_schedule_us = self
            .counters
            .verify_schedule_us
            .saturating_add(elapsed_us(schedule_started));
        Ok(TreeHead {
            context_hidden,
            logits,
            proposals,
            picked,
            certain,
            candidates,
            repick_key,
            next,
        })
    }

    /// Submits the trees that follow several windows; each is the one its
    /// request drafts alone.
    fn draft_next_row_trees(
        streams: &mut [&mut Self],
        heads: &mut [(usize, TreeWindow, TreeHead)],
    ) -> Result<Vec<Option<ChainedDraft>>> {
        let started = Instant::now();
        let mut next: Vec<Option<ChainedDraft>> = heads.iter().map(|_| None).collect();
        let mut shape = None;
        let mut owners = Vec::with_capacity(heads.len());
        let mut lanes = Vec::with_capacity(heads.len());
        let mut of = heads.iter_mut().enumerate().peekable();
        let mut pair = None;
        for (index, stream) in streams.iter_mut().enumerate() {
            let Some((at, (_, window, head))) = of.next_if(|(_, (own, _, _))| *own == index) else {
                continue;
            };
            let Some(draft) = head.next.take() else {
                continue;
            };
            pair = Some((stream.model, stream.draft));
            let own = [stream.block_size - 1, stream.row_tree_nodes()];
            anyhow::ensure!(
                shape.is_none_or(|shape| shape == own),
                "requests that share a window draft trees of one size"
            );
            shape = Some(own);
            owners.push((at, draft.draw.is_some()));
            lanes.push(DFlash2DraftLane {
                anchor: draft.anchor,
                context: draft.context,
                kept: Some(draft.kept),
                common: window.common,
                draw: draft.draw,
                cache: &mut stream.draft_cache,
            });
        }
        if let (Some((model, draft)), Some(shape)) = (pair, shape) {
            let drafts =
                draft.propose_rows_on(model, shape, &mut lanes, StreamOrDevice::default())?;
            if let Some(drafts) = drafts {
                mlx::transforms::async_eval(&drafts.iter().flatten().collect::<Vec<_>>())?;
                for ((at, drawn), rows) in owners.into_iter().zip(drafts) {
                    next[at] = Some(ChainedDraft::from_rows(rows, drawn));
                }
            }
        }
        for (index, _, _) in heads.iter() {
            let counters = &mut streams[*index].counters;
            counters.verify_schedule_us = counters
                .verify_schedule_us
                .saturating_add(elapsed_us(started));
        }
        Ok(next)
    }

    /// Reads the picks, commits the path they take and appends its tokens.
    /// `shared`: the pass verified other requests' windows too.
    fn commit_row_tree(
        &mut self,
        window: TreeWindow,
        head: TreeHead,
        next: Option<ChainedDraft>,
        shared: bool,
    ) -> Result<()> {
        let t = StreamOrDevice::default();
        let TreeWindow {
            window_started,
            mut stage_clock,
            current_token,
            remaining,
            history_before,
            width,
            confidence,
            parents,
            lookup,
            chain,
            chain_only,
            token_draws,
            row_uniforms,
            uniforms,
            snapshots,
            ..
        } = window;
        let TreeHead {
            context_hidden,
            logits,
            proposals,
            picked,
            certain,
            candidates,
            repick_key,
            next: _,
        } = head;
        let rows = width + 1;
        let rows_i32 = i32::try_from(rows)?;
        let host_sync_started = Instant::now();
        let proposals = proposals.to_vec::<u32>()?;
        let mut picked = picked.to_vec::<u32>()?;
        let row_certain = certain.map(|rows| rows.to_vec::<u32>()).transpose()?;
        let mut certain = row_certain
            .as_ref()
            .is_none_or(|rows| rows.iter().all(|&row| row == 1));
        let candidates = candidates
            .map(|(ids, values)| {
                Ok::<_, anyhow::Error>((ids.to_vec::<u32>()?, values.to_vec::<f32>()?))
            })
            .transpose()?;
        self.counters.host_sync_us = self
            .counters
            .host_sync_us
            .saturating_add(elapsed_us(host_sync_started));
        StageClock::mark(&mut stage_clock, "head", &[])?;
        if let (false, Some(uniforms), None) = (certain, &uniforms, &self.constraint) {
            // Ties at the top-k cutoff reach past the candidates read: sample
            // the window in full and drop the chained draft.
            let sampling_started = Instant::now();
            picked = prepare_dflash2_exact_sampling(&logits, self.request.sampler, width, true)?
                .expect("exact sampling requested")
                .sample(&uniforms.to_vec()?)?;
            self.counters.sampling_us = self
                .counters
                .sampling_us
                .saturating_add(elapsed_us(sampling_started));
        }
        let mut path = vec![0_i32];
        if let Some(constraint) = self.constraint.as_ref() {
            // The device picked every row's token from the unmasked logits.
            // Along the path, a pick stands where every token the row's
            // filters can keep is one the grammar allows, as the masked
            // logits then give the same token; a row that fails is picked
            // again from its masked logits, and the chained draft dropped if
            // that changes its token.
            let sampling_started = Instant::now();
            let sampler = self.request.sampler;
            let filters = chain::WindowSampling {
                temperature: sampler.temperature,
                top_k: sampler.top_k.unwrap_or(0),
                top_p: sampler.top_p.unwrap_or(1.0),
                min_p: sampler.min_p.unwrap_or(0.0),
            };
            let mut scratch = constraint.fork();
            let mut last = 0_usize;
            let mut changed = false;
            let mut masks = 0_usize;
            loop {
                // What the grammar allows of the row's candidates.
                let allowed = match &candidates {
                    Some((ids, values)) => {
                        let each = ids.len() / rows;
                        let (ids, values) = (
                            &ids[last * each..(last + 1) * each],
                            &values[last * each..(last + 1) * each],
                        );
                        let mut allowed = Vec::with_capacity(each);
                        for &token in ids {
                            allowed.push(scratch.allows(token)?);
                        }
                        Some((ids, values, allowed))
                    }
                    None => None,
                };
                let stands = match &allowed {
                    None => scratch.allows(picked[last])?,
                    Some((_, values, allowed)) => row_certain
                        .as_ref()
                        .is_some_and(|rows| rows[last] == 1)
                        .then(|| chain::kept_candidates(values, filters.top_k))
                        .flatten()
                        .is_some_and(|kept| allowed[..kept].iter().all(|&allowed| allowed)),
                };
                if !stands {
                    let uniform = match repick_key {
                        Some(key) => position_uniform(key, last as u64),
                        None => row_uniforms.get(last).copied().unwrap_or(0.0),
                    };
                    // The masked row's pick from the candidates that stay,
                    // or from the whole row where they do not settle it.
                    let token = allowed.and_then(|(ids, values, allowed)| {
                        let (ids, values): (Vec<u32>, Vec<f32>) = ids
                            .iter()
                            .zip(values)
                            .zip(&allowed)
                            .filter(|(_, &allowed)| allowed)
                            .map(|((&id, &value), _)| (id, value))
                            .unzip();
                        chain::sample_candidates(&ids, &values, filters, uniform)
                    });
                    let token = match token {
                        Some(token) => token,
                        None => {
                            masks += 1;
                            constrained_row_token(
                                &logits,
                                last,
                                &scratch.compute_mask()?,
                                sampler,
                                uniform,
                            )?
                        }
                    };
                    changed |= token != picked[last];
                    picked[last] = token;
                }
                let Some(row) = (last + 1..rows).find(|&row| {
                    parents[row] as usize == last && proposals[row - 1] == picked[last]
                }) else {
                    break;
                };
                scratch.commit_token(proposals[row - 1])?;
                path.push(i32::try_from(row)?);
                last = row;
                if self.request.stop_token_ids.contains(&proposals[row - 1]) {
                    break;
                }
            }
            certain = !changed;
            window_trace(
                || serde_json::json!({"kind": "constraint", "rows": path.len(), "masks": masks}),
            );
            self.counters.sampling_us = self
                .counters
                .sampling_us
                .saturating_add(elapsed_us(sampling_started));
        } else {
            for row in 1..rows {
                let last = path[path.len() - 1];
                if parents[row] == last && proposals[row - 1] == picked[last as usize] {
                    path.push(i32::try_from(row)?);
                }
            }
        }
        let accepted = path.len() - 1;
        if let Some(draws) = &token_draws {
            draws.commit(&mut self.prng_state, path.len())?;
        }
        let kept_i32 = i32::try_from(path.len())?;
        let rollback_started = Instant::now();
        self.model
            .dflash2_commit_tree_on(&mut self.target_cache, &snapshots, &path, t)?;
        let context = if accepted == width && path == (0..rows_i32).collect::<Vec<_>>() {
            context_hidden
        } else {
            let path: Array = (path.as_slice(), &[kept_i32][..]).try_into()?;
            mlx::ops::indexing::take_on(&context_hidden, &path, 1, t)?
        };
        self.pending_context_hidden = if chain_only {
            // No draft has taken in the context that was pending.
            mlx::ops::shape::concatenate_on(&[&self.pending_context_hidden, &context], 1, t)?
        } else {
            context
        };
        if let Some(next) = next {
            let rejected = rows - path.len();
            if certain {
                self.draft_cache.trim_newest(rejected, t)?;
                self.chained = Some(next);
            } else {
                // Leave the newest context row to the next draft, which needs
                // at least one.
                self.draft_cache.trim_newest(rejected + 1, t)?;
                let width = self.pending_context_hidden.shape_at(2);
                self.pending_context_hidden = mlx::ops::indexing::slice_on(
                    &self.pending_context_hidden,
                    [0, kept_i32 - 1, 0],
                    [1, kept_i32, width],
                    t,
                )?;
            }
        }
        self.counters.rollback_us = self
            .counters
            .rollback_us
            .saturating_add(elapsed_us(rollback_started));
        if stage_clock.is_some() {
            let arrays = cache_barrier_arrays(&self.target_cache, &self.pending_context_hidden);
            StageClock::mark(&mut stage_clock, "commit", &arrays)?;
        }
        let kept_proposals: Vec<u32> = path[1..]
            .iter()
            .map(|&row| proposals[row as usize - 1])
            .collect();
        if uniforms.is_some() {
            let targets: Vec<u32> = path.iter().map(|&row| picked[row as usize]).collect();
            let drawn = resolve_exact_deterministic_target_tokens(&kept_proposals, &targets)?
                .exact_sampling();
            let total = &mut self.counters.exact_sampling;
            total.windows = total.windows.saturating_add(drawn.windows);
            total.acceptance_draws = total
                .acceptance_draws
                .saturating_add(drawn.acceptance_draws);
            total.residual_corrections = total
                .residual_corrections
                .saturating_add(drawn.residual_corrections);
            total.bonus_samples = total.bonus_samples.saturating_add(drawn.bonus_samples);
        }
        self.counters.windows += 1;
        self.counters.tree_windows += 1;
        self.counters.tree_drafted_nodes += width;
        self.counters.drafted_tokens += width;
        self.counters.accepted_draft_tokens += accepted;
        self.counters.rollback_count += usize::from(accepted < width);
        self.note_first_accept(accepted > 0);
        let mut append = kept_proposals;
        append.push(picked[path[accepted] as usize]);
        if !chain.is_empty() {
            // The window's tokens are the chain's as far as it reaches, or
            // the target left it.
            let compared = append.len().min(chain.len());
            self.lookup_streak = if append[..compared] == chain[..compared] {
                self.lookup_streak + compared
            } else {
                0
            };
        }
        if let Some(stop) = append
            .iter()
            .position(|token| self.request.stop_token_ids.contains(token))
        {
            append.truncate(stop + 1);
        }
        append.truncate(remaining);
        if holds_reserved_token(&append, self.draft.reserved_mask_token()) {
            return Err(anyhow!(
                "DFlash2 verification emitted the reserved mask token"
            ));
        }
        let committed = append.len();
        for token in append {
            commit_constraint_token(&mut self.constraint, token)?;
            self.history.push(token);
            self.pending_tokens.push_back(token);
        }
        StageClock::finish(
            stage_clock,
            "row-tree",
            width,
            accepted,
            committed,
            history_before,
        );
        let window_us = elapsed_us(window_started);
        self.counters.window_us = self.counters.window_us.saturating_add(window_us);
        window_trace(|| {
            serde_json::json!({
                "context": history_before,
                "kind": "tree",
                "anchor": current_token,
                "draft": proposals,
                "parents": parents,
                "confidence": confidence,
                "target": picked,
                "path": path,
                "accepted": accepted,
                "committed": committed,
                "window_us": window_us,
                "shared": shared,
                "lookup": lookup.map(|(kept, from)| [kept, from]),
                "chain_only": chain_only,
            })
        });
        self.record_budget_window(width, window_us, DFlash2WindowRole::Exploit);
        // The first window also drafts over the prompt's context.
        // A shared pass's time is not that of this request's rows.
        let steady = self.counters.windows > 1 && !shared;
        // The drafter's rows alone tell of its path probabilities.
        let drafted = lookup.map_or(width, |(kept, _)| kept);
        // A chain-only window has none, and not the cost of a drafted one.
        if let Some(policy) = self.path_policy.as_mut().filter(|_| !chain_only) {
            policy.observe_tree(
                &confidence[..drafted],
                &parents[1..=drafted],
                drafted,
                width,
                &path,
                window_us,
                steady,
            );
        }
        if chain_only {
            // The share of the chain's tokens the target took before the
            // first it did not.
            let took = if accepted == width {
                1.0
            } else {
                accepted as f64 / (accepted + 1) as f64
            };
            self.lookup_trust += 0.25 * (took - self.lookup_trust);
        } else if let Some((kept, from)) = lookup {
            // The path reached the row the chain hangs from: what it took
            // there, the chain's token or another.
            if let Some(at) = path.iter().position(|&row| row as usize == from) {
                let took = path.get(at + 1).is_some_and(|&row| row as usize > kept);
                self.lookup_trust += 0.25 * (f64::from(u8::from(took)) - self.lookup_trust);
            }
        }
        Ok(())
    }

    fn fill_window(&mut self, current_token: u32) -> Result<()> {
        let window_started = Instant::now();
        let counters_before = self.counters.clone();
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        if remaining == 0 {
            return Ok(());
        }
        let mut stage_clock = StageClock::start()?;
        let history_before = self.history.len();
        let mask_token = self.draft.config().dflash_config.mask_token_id;
        let reserved_mask = self.draft.reserved_mask_token();
        let gated = self.dspark_window_policy().is_some();
        let draft_len = if gated {
            // The first text of a response waits for its first window: keep
            // that window narrow.
            let widest = if self.counters.windows == 0 {
                DSparkWindowPolicy::FIRST_WINDOW_WIDTH
            } else {
                DSparkWindowPolicy::MAX_WIDTH
            };
            self.verify_capabilities
                .max_draft_tokens(1)
                .unwrap_or(0)
                .min(self.block_size - 1)
                .min(widest)
                .min(remaining)
        } else if self.path_width_policy().is_some() {
            self.verify_capabilities
                .max_draft_tokens(1)
                .unwrap_or(0)
                .min(self.block_size - 1)
                .min(remaining)
        } else {
            self.current_draft_budget().min(remaining)
        };
        DFlash2VerifyPlan::build(&self.verify_capabilities, 1, draft_len)?;
        let draft_started = Instant::now();
        let confidence_verify = self.confidence_verify_policy();
        let by_path = !gated && self.path_width_policy().is_some();
        // Gated DSpark windows project the proposal block in stages and stop
        // once the remaining positions would not be verified. When the first
        // proposal agrees with the continuation of an earlier occurrence of
        // the last tokens in the prompt, that continuation is proposed instead.
        let mut copying = false;
        let staged = if gated {
            let target = StreamOrDevice::default();
            let anchor: Array = (&[current_token][..], &[1_i32, 1][..]).try_into()?;
            let mut block = self
                .draft
                .dspark_begin(
                    self.model,
                    &anchor,
                    &self.pending_context_hidden,
                    &mut self.draft_cache,
                    draft_len,
                    target,
                )?
                .ok_or_else(|| anyhow!("DSpark window policy without a DSpark drafter"))?;
            let mut confidence: Vec<f32> = Vec::with_capacity(draft_len);
            let mut width = 0;
            let mut copied = None;
            for stage in [1, 3, draft_len] {
                let stage = stage.min(draft_len);
                if stage <= confidence.len() {
                    continue;
                }
                self.draft
                    .dspark_extend(self.model, &mut block, stage, target)?;
                let fresh: Vec<&Array> = block.confidence[confidence.len()..stage].iter().collect();
                let host_sync_started = Instant::now();
                confidence
                    .extend(mlx::ops::shape::concatenate_on(&fresh, 0, target)?.to_vec::<f32>()?);
                if stage == 1 {
                    let first = block.tokens[0].item::<u32>()?;
                    copied =
                        prompt_continuation(&self.request.prompt_ids, &self.history, draft_len)
                            .filter(|tokens| {
                                tokens[0] == first && !holds_reserved_token(tokens, reserved_mask)
                            })
                            .and_then(|tokens| {
                                let width = self.dspark_window_policy()?.copy_width(tokens.len());
                                (width > 0).then(|| tokens[..width].to_vec())
                            });
                }
                self.counters.host_sync_us = self
                    .counters
                    .host_sync_us
                    .saturating_add(elapsed_us(host_sync_started));
                if copied.is_some() {
                    break;
                }
                // Unprojected positions count as certain: when even that does
                // not widen the verify, the projected prefix decides.
                let mut optimistic = confidence.clone();
                optimistic.resize(draft_len, 0.0);
                width = self
                    .dspark_window_policy()
                    .map_or(draft_len, |policy| policy.draft_width(&optimistic));
                if width <= confidence.len() {
                    break;
                }
            }
            self.counters.draft_build_us = self
                .counters
                .draft_build_us
                .saturating_add(elapsed_us(draft_started));
            if let Some(tokens) = copied {
                copying = true;
                DFlash2VerifyPlan::build(&self.verify_capabilities, 1, tokens.len())?;
                let array: Array =
                    (tokens.as_slice(), &[1, i32::try_from(tokens.len())?][..]).try_into()?;
                Some((array, confidence))
            } else {
                let width = width.min(confidence.len());
                if width == 0 {
                    // No proposal is worth a verify row: an ordinary decode
                    // step, whose target context replaces the rows the block
                    // consumed.
                    return self
                        .fill_ordinary_window(current_token, Some((window_started, confidence)));
                }
                DFlash2VerifyPlan::build(&self.verify_capabilities, 1, width)?;
                let tokens: Vec<&Array> = block.tokens[..width].iter().collect();
                Some((mlx::ops::shape::stack_on(&tokens, 1, target)?, confidence))
            }
        } else {
            None
        };
        let draft_len = staged
            .as_ref()
            .map_or(draft_len, |(tokens, _)| tokens.shape_at(1) as usize);
        let chained = self.chained.take();
        anyhow::ensure!(
            chained.is_none() || by_path,
            "DFlash2 chained draft outside the path-width windows"
        );
        let (draft_tokens_arr, confidence) = if let Some((tokens, _)) = &staged {
            (tokens.clone(), None)
        } else if let Some(ChainedDraft {
            tokens, confidence, ..
        }) = chained
        {
            let width = i32::try_from(draft_len)?;
            let t = StreamOrDevice::default();
            (
                mlx::ops::indexing::slice_on(&tokens, [0, 0], [1, width], t)?,
                Some(mlx::ops::indexing::slice_on(&confidence, [0], [width], t)?),
            )
        } else {
            let mut block = Vec::with_capacity(draft_len + 1);
            block.push(current_token);
            block.resize(draft_len + 1, mask_token);
            let block_arr: Array = (&block[..], &[1_i32, block.len() as i32][..]).try_into()?;
            self.draft.propose_greedy_with_confidence_on(
                self.model,
                &block_arr,
                &self.pending_context_hidden,
                &mut self.draft_cache,
                StreamOrDevice::default(),
                confidence_verify.is_some() || by_path || window_trace_enabled(),
            )?
        };
        let trace_confidence = confidence.clone();
        self.counters.draft_build_us = self
            .counters
            .draft_build_us
            .saturating_add(elapsed_us(draft_started));
        if usize::try_from(draft_tokens_arr.shape().as_slice()[1])? != draft_len {
            return Err(anyhow!(
                "DFlash2 draft returned shape {:?} for budget {draft_len}",
                draft_tokens_arr.shape().as_slice()
            ));
        }
        // Confidence verify: only the leading confident draft tokens enter
        // the verify (the rest could only be rejected or never reached).
        // Reading the confidence waits for the draft, which the verify needs
        // anyway; a window's draft width is then its verified prefix.
        let mut gated_confidence = staged.map(|(_, confidence)| confidence);
        // The verify's first layer runs over every proposal while the host
        // waits for the probabilities and picks how many to verify.
        let head_start = if by_path && confidence.is_some() {
            self.settle_target_cache()?;
            let current: Array = (&[current_token][..], &[1_i32, 1][..]).try_into()?;
            let ids = mlx::ops::shape::concatenate_on(
                &[&current, &draft_tokens_arr],
                1,
                StreamOrDevice::default(),
            )?;
            let parents: Vec<i32> = (-1..i32::try_from(draft_len)?).collect();
            self.model.dflash2_start_verify_on(
                &ids,
                &Array::try_from((parents.as_slice(), [parents.len() as i32]))?,
                &self.target_cache,
                StreamOrDevice::default(),
            )?
        } else {
            None
        };
        let (draft_tokens_arr, draft_len) = match (confidence_verify, confidence) {
            (gate, Some(confidence)) if gate.is_some() || by_path => {
                let host_sync_started = Instant::now();
                let confidence = confidence.to_vec::<f32>()?;
                self.counters.host_sync_us = self
                    .counters
                    .host_sync_us
                    .saturating_add(elapsed_us(host_sync_started));
                let rows = match (gate, self.path_width_policy()) {
                    (None, Some(policy)) => {
                        let rows = policy.width(&confidence[..draft_len.min(confidence.len())]);
                        gated_confidence = Some(confidence);
                        rows
                    }
                    (gate, _) => confident_prefix_len(
                        &confidence[..draft_len.min(confidence.len())],
                        gate.map_or(0.0, |(threshold, _)| threshold),
                    ),
                };
                if rows < draft_len {
                    DFlash2VerifyPlan::build(&self.verify_capabilities, 1, rows)?;
                    (
                        mlx::ops::indexing::slice_on(
                            &draft_tokens_arr,
                            &[0_i32, 0][..],
                            &[1_i32, i32::try_from(rows)?][..],
                            StreamOrDevice::default(),
                        )?,
                        rows,
                    )
                } else {
                    (draft_tokens_arr, draft_len)
                }
            }
            _ => (draft_tokens_arr, draft_len),
        };
        // One uniform per verify row, drawn once the window's width is final:
        // a gated or confidence-trimmed window verifies fewer rows than it
        // first allowed.
        let sampling_prepare_started = Instant::now();
        let exact_draws = if self.request.sampler.temperature > 0.0
            && !self.request.sampler.uses_position_keyed_v1()
            && !self.request.sampler.requires_sampling_history()
        {
            Some(TokenDraws::peek(&self.prng_state, draft_len + 1)?)
        } else {
            None
        };
        let exact_sampling_uniforms = exact_draws.as_ref().map(TokenDraws::array).transpose()?;
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_prepare_started));
        StageClock::mark(&mut stage_clock, "draft", &[&draft_tokens_arr])?;
        let draft_schedule_started = Instant::now();
        mlx::transforms::async_eval(&[&draft_tokens_arr])?;
        self.counters.draft_schedule_us = self
            .counters
            .draft_schedule_us
            .saturating_add(elapsed_us(draft_schedule_started));
        // A previous tree's commit runs behind this draft.
        self.settle_target_cache()?;
        let verify_started = Instant::now();
        let current_arr: Array = (&[current_token][..], &[1_i32, 1][..]).try_into()?;
        let verify_arr = mlx::ops::shape::concatenate_on(
            &[&current_arr, &draft_tokens_arr],
            1,
            StreamOrDevice::default(),
        )?;
        let verify_len = draft_len + 1;
        let verify_start = i32::try_from(self.history.len() - 1)? + self.rope_delta;
        let verify_positions = self
            .model
            .dflash2_verify_positions(verify_start, i32::try_from(verify_len)?)?;
        let snapshots = self
            .target_cache
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect::<Result<Vec<_>>>()?;
        for layer in &mut self.target_cache {
            layer.begin_speculative_prefix_capture()?;
        }
        let target_mode = dflash2_target_forward_mode(self.request.sampler);
        let captures = &self.draft.config().dflash_config.target_layer_ids;
        let t = StreamOrDevice::default();
        let cache = Some(&mut self.target_cache[..]);
        let verified = match head_start {
            None if self.m1.is_some() && (1..=3).contains(&draft_len) => {
                let verifier = self
                    .model
                    .dflash2_m1_paged()
                    .context("missing M1 verifier")?;
                let output = verifier.forward_m1(
                    DFlash2TargetForwardMode::GreedyVerify,
                    &verify_arr,
                    &verify_positions,
                    &mut self.target_cache,
                    captures,
                )?;
                if let Some(m1) = &mut self.m1 {
                    m1.stats.merged += 1;
                }
                output
            }
            Some(start) => self.model.dflash2_forward_started_on(
                start,
                &verify_arr,
                &verify_positions,
                cache,
                captures,
                target_mode,
                t,
            )?,
            None => self.model.dflash2_forward_target_on(
                &verify_arr,
                &verify_positions,
                cache,
                captures,
                target_mode,
                t,
            )?,
        };
        self.counters.verify_build_us = self
            .counters
            .verify_build_us
            .saturating_add(elapsed_us(verify_started));
        StageClock::mark(
            &mut stage_clock,
            "verify",
            &[&verified.hidden, &verified.context_hidden],
        )?;
        let projection_started = Instant::now();
        // DFlash2 has its own product-stable target projection. Do not arm the
        // MTP verify-QMM candidate here: its MSG route is throughput-oriented
        // and does not preserve the ordinary Q=1 accumulation tree.
        let verified_logits = self
            .model
            .dflash2_project_hidden_on(&verified.hidden, StreamOrDevice::default())?;
        let constrained_draft_tokens = if self.constraint.is_some() {
            // The GPU runs the verify while the host walks the grammar.
            mlx::transforms::async_eval(&[&verified_logits])?;
            let host_sync_started = Instant::now();
            let tokens = draft_tokens_arr.to_vec::<u32>()?;
            self.counters.host_sync_us = self
                .counters
                .host_sync_us
                .saturating_add(elapsed_us(host_sync_started));
            Some(tokens)
        } else {
            None
        };
        let verified_logits = constrain_dflash2_verified_logits(
            self.constraint.as_ref(),
            &verified_logits,
            constrained_draft_tokens.as_deref().unwrap_or_default(),
        )?;
        let verified_tokens_arr = self
            .request
            .sampler
            .is_greedy()
            .then(|| argmax_last(&verified_logits))
            .transpose()?;
        self.counters.projection_build_us = self
            .counters
            .projection_build_us
            .saturating_add(elapsed_us(projection_started));
        let sampling_prepare_started = Instant::now();
        // A small top-k reads its candidates back instead of sorting the
        // vocabulary for every row; ties at the cutoff take the full pipeline.
        let chain_sampling = match &exact_sampling_uniforms {
            Some(uniforms)
                if by_path
                    && self.constraint.is_none()
                    && chain::takes_top_k(self.request.sampler.top_k.unwrap_or(0)) =>
            {
                let dims = verified_logits.shape().as_slice().to_vec();
                let sampler = &self.request.sampler;
                chain::sample_window_on(
                    &verified_logits.reshape(&[dims[1], dims[2]][..])?,
                    uniforms,
                    chain::WindowSampling {
                        temperature: sampler.temperature,
                        top_k: sampler.top_k.unwrap_or(0),
                        top_p: sampler.top_p.unwrap_or(1.0),
                        min_p: sampler.min_p.unwrap_or(0.0),
                    },
                    StreamOrDevice::default(),
                )?
            }
            _ => None,
        };
        let compact_sampling =
            if by_path && exact_sampling_uniforms.is_some() && chain_sampling.is_none() {
                let dims = verified_logits.shape().as_slice().to_vec();
                CompactTopKRows::prepare(
                    &vec![&self.request.sampler; draft_len + 1],
                    &verified_logits.reshape(&[dims[1], dims[2]][..])?,
                    &vec![&[][..]; draft_len + 1],
                )?
            } else {
                None
            };
        let prepared_sampling = prepare_dflash2_exact_sampling(
            &verified_logits,
            self.request.sampler,
            draft_len,
            exact_sampling_uniforms.is_some()
                && compact_sampling.is_none()
                && chain_sampling.is_none(),
        )?;
        let device_sampled_tokens = match (&prepared_sampling, &exact_sampling_uniforms) {
            (Some(prepared), Some(uniforms)) => prepared.sample_on_device(uniforms)?,
            _ => None,
        };
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_prepare_started));
        let verify_schedule_started = Instant::now();
        if let Some((tokens, certain)) = chain_sampling.as_ref() {
            mlx::transforms::async_eval(&[tokens, certain, &verified.context_hidden])?;
        } else if let Some(verified_tokens_arr) = verified_tokens_arr.as_ref() {
            mlx::transforms::async_eval(&[verified_tokens_arr, &verified.context_hidden])?;
        } else if let (Some(rows), Some(uniforms)) = (&compact_sampling, &exact_sampling_uniforms) {
            mlx::transforms::async_eval(&[rows.payload(), uniforms, &verified.context_hidden])?;
        } else if let Some(sampled) = device_sampled_tokens.as_ref() {
            mlx::transforms::async_eval(&[sampled, &verified.context_hidden])?;
        } else if let (Some(prepared_sampling), Some(exact_sampling_uniforms)) =
            (prepared_sampling.as_ref(), exact_sampling_uniforms.as_ref())
        {
            if let (Some(compact_probabilities), Some(compact_indices)) = (
                prepared_sampling.compact_probabilities(),
                prepared_sampling.compact_indices(),
            ) {
                mlx::transforms::async_eval(&[
                    compact_probabilities,
                    compact_indices,
                    exact_sampling_uniforms,
                    &verified.context_hidden,
                ])?;
            } else {
                mlx::transforms::async_eval(&[
                    prepared_sampling.probabilities(),
                    exact_sampling_uniforms,
                    &verified.context_hidden,
                ])?;
            }
        } else {
            mlx::transforms::async_eval(&[&verified_logits, &verified.context_hidden])?;
        }
        self.counters.verify_schedule_us = self
            .counters
            .verify_schedule_us
            .saturating_add(elapsed_us(verify_schedule_started));
        // Draft the next window behind this verify: the device resolves which
        // proposals stand, so it does not wait for the host in between.
        let chain_tokens = chain_sampling
            .as_ref()
            .map(|(tokens, _)| tokens)
            .or(verified_tokens_arr.as_ref());
        let next_chain = match chain_tokens {
            Some(target)
                if by_path
                    && self.constraint.is_none()
                    && remaining > draft_len + 1
                    && draft_len > 0 =>
            {
                let t = StreamOrDevice::default();
                let width = i32::try_from(draft_len)?;
                let (kept, anchor) = chain::resolve_on(
                    &draft_tokens_arr.reshape(&[1, width][..])?,
                    &target.reshape(&[1, width + 1][..])?,
                    t,
                )?;
                let proposals = self
                    .verify_capabilities
                    .max_draft_tokens(1)
                    .unwrap_or(0)
                    .min(self.block_size - 1);
                let next = self.draft.propose_chained_on(
                    self.model,
                    &anchor,
                    proposals,
                    &verified.context_hidden,
                    &kept,
                    &mut self.draft_cache,
                    t,
                )?;
                if let Some((tokens, confidence)) = &next {
                    mlx::transforms::async_eval(&[tokens, confidence])?;
                }
                next.map(|(tokens, confidence)| ChainedDraft {
                    tokens,
                    parents: None,
                    confidence,
                    draws: None,
                })
            }
            _ => None,
        };
        let host_sync_started = Instant::now();
        let draft_tokens = match constrained_draft_tokens {
            Some(tokens) => tokens,
            None => draft_tokens_arr.to_vec()?,
        };
        let greedy_verified_tokens = verified_tokens_arr
            .as_ref()
            .map(Array::to_vec::<u32>)
            .transpose()?;
        self.counters.host_sync_us = self
            .counters
            .host_sync_us
            .saturating_add(elapsed_us(host_sync_started));
        StageClock::mark(&mut stage_clock, "head", &[])?;
        if holds_reserved_token(&draft_tokens, reserved_mask) {
            return Err(anyhow!(
                "DFlash2 draft emitted reserved mask token {mask_token}"
            ));
        }
        let sampling_started = Instant::now();
        let mut chain_holds = true;
        let resolution = if let (Some((tokens, certain)), Some(uniforms)) =
            (&chain_sampling, &exact_sampling_uniforms)
        {
            let target_tokens = if certain.to_vec::<u32>()?.iter().all(|&row| row == 1) {
                tokens.to_vec::<u32>()?
            } else {
                // Ties at the top-k cutoff reach past the candidates read:
                // sample the window in full and drop the chained draft.
                chain_holds = false;
                prepare_dflash2_exact_sampling(
                    &verified_logits,
                    self.request.sampler,
                    draft_len,
                    true,
                )?
                .expect("exact sampling requested")
                .sample(&uniforms.to_vec()?)?
            };
            resolve_exact_deterministic_target_tokens(&draft_tokens, &target_tokens)?
        } else if let (Some(rows), Some(uniforms)) = (compact_sampling, &exact_sampling_uniforms) {
            let uniforms = uniforms.to_vec()?;
            let target_tokens = match rows.sample(&uniforms)? {
                Some(tokens) => tokens,
                None => prepare_dflash2_exact_sampling(
                    &verified_logits,
                    self.request.sampler,
                    draft_len,
                    true,
                )?
                .expect("exact sampling requested")
                .sample(&uniforms)?,
            };
            resolve_exact_deterministic_target_tokens(&draft_tokens, &target_tokens)?
        } else if let Some(sampled) = device_sampled_tokens {
            resolve_exact_deterministic_target_tokens(&draft_tokens, &sampled.to_vec::<u32>()?)?
        } else if let (Some(prepared_sampling), Some(exact_sampling_uniforms)) =
            (prepared_sampling, exact_sampling_uniforms)
        {
            let uniforms = exact_sampling_uniforms.to_vec()?;
            let target_tokens = prepared_sampling.sample(&uniforms)?;
            resolve_exact_deterministic_target_tokens(&draft_tokens, &target_tokens)?
        } else {
            resolve_dflash2_window(
                &draft_tokens,
                greedy_verified_tokens.as_deref(),
                &verified_logits,
                self.request.sampler,
                &self.history,
                &mut self.prng_state,
            )?
        };
        if let Some(draws) = &exact_draws {
            draws.commit(&mut self.prng_state, resolution.tokens_to_append.len())?;
        }
        self.counters.sampling_us = self
            .counters
            .sampling_us
            .saturating_add(elapsed_us(sampling_started));

        self.counters.windows += 1;
        self.counters.drafted_tokens += draft_tokens.len();
        self.counters.accepted_draft_tokens += resolution.accepted_draft_len;
        self.counters.exact_sampling.windows = self
            .counters
            .exact_sampling
            .windows
            .saturating_add(resolution.exact_sampling().windows);
        self.counters.exact_sampling.acceptance_draws = self
            .counters
            .exact_sampling
            .acceptance_draws
            .saturating_add(resolution.exact_sampling().acceptance_draws);
        self.counters.exact_sampling.residual_corrections = self
            .counters
            .exact_sampling
            .residual_corrections
            .saturating_add(resolution.exact_sampling().residual_corrections);
        self.counters.exact_sampling.bonus_samples = self
            .counters
            .exact_sampling
            .bonus_samples
            .saturating_add(resolution.exact_sampling().bonus_samples);
        if resolution.needs_rollback {
            self.counters.rollback_count += 1;
        }

        let accepted_len = resolution.accepted_verify_input_len;
        let rollback_started = Instant::now();
        let committed_context = if resolution.needs_rollback {
            self.model.dflash2_restore_target_prefix_on(
                &mut self.target_cache,
                &snapshots,
                accepted_len,
                StreamOrDevice::default(),
            )?;
            slice_sequence_prefix(
                &verified.context_hidden,
                i32::try_from(accepted_len)?,
                StreamOrDevice::default(),
            )?
        } else {
            for layer in &mut self.target_cache {
                layer.discard_speculative_prefix_capture();
            }
            verified.context_hidden
        };
        self.pending_context_hidden = committed_context;
        if let Some(next) = next_chain {
            let t = StreamOrDevice::default();
            let rejected = draft_len + 1 - accepted_len;
            if chain_holds {
                self.draft_cache.trim_newest(rejected, t)?;
                self.chained = Some(next);
            } else {
                // Leave the newest context row to the next draft, which needs
                // at least one.
                self.draft_cache.trim_newest(rejected + 1, t)?;
                let rows = i32::try_from(accepted_len)?;
                let width = self.pending_context_hidden.shape_at(2);
                self.pending_context_hidden = mlx::ops::indexing::slice_on(
                    &self.pending_context_hidden,
                    [0, rows - 1, 0],
                    [1, rows, width],
                    t,
                )?;
            }
        }
        self.counters.rollback_us = self
            .counters
            .rollback_us
            .saturating_add(elapsed_us(rollback_started));
        if stage_clock.is_some() {
            let arrays = cache_barrier_arrays(&self.target_cache, &self.pending_context_hidden);
            StageClock::mark(&mut stage_clock, "commit", &arrays)?;
        }

        let accepted_draft_len = resolution.accepted_draft_len;
        if !copying {
            self.note_first_accept(accepted_draft_len > 0);
        }
        let mut tokens_to_append = resolution.tokens_to_append;
        if let Some(stop_index) = tokens_to_append
            .iter()
            .position(|token| self.request.stop_token_ids.contains(token))
        {
            tokens_to_append.truncate(stop_index + 1);
        }
        tokens_to_append.truncate(remaining);
        if let Some(constraint) = self.constraint.as_ref() {
            constraint.truncate_invalid_speculative_bonus(&mut tokens_to_append)?;
        }
        if holds_reserved_token(&tokens_to_append, reserved_mask) {
            return Err(anyhow!(
                "DFlash2 verification emitted reserved mask token {mask_token}"
            ));
        }
        let committed_tokens = tokens_to_append.len();
        for token in tokens_to_append {
            commit_constraint_token(&mut self.constraint, token)?;
            self.history.push(token);
            self.pending_tokens.push_back(token);
        }
        StageClock::finish(
            stage_clock,
            "linear",
            draft_tokens.len(),
            accepted_draft_len,
            self.history.len() - history_before,
            history_before,
        );
        let window_us = elapsed_us(window_started);
        self.counters.window_us = self.counters.window_us.saturating_add(window_us);
        window_trace(|| {
            serde_json::json!({
                "context": history_before,
                "kind": if copying { "copy" } else { "draft" },
                "anchor": current_token,
                "draft": draft_tokens,
                "confidence": gated_confidence.clone().or_else(|| {
                    trace_confidence.as_ref().and_then(|c| c.to_vec::<f32>().ok())
                }),
                "target": greedy_verified_tokens,
                "accepted": accepted_draft_len,
                "committed": committed_tokens,
                "pending_context": self.pending_context_hidden.shape_at(1),
                "window_us": window_us,
            })
        });
        if gated {
            self.record_budget_window(draft_len, window_us, DFlash2WindowRole::Exploit);
            // The first window of a width can include a one-time cost.
            let steady = self.counters.budget_windows[draft_len] > 1;
            if let Some(policy) = self.dspark_policy.as_mut() {
                policy.observe(
                    gated_confidence.as_deref().filter(|_| !copying),
                    draft_len,
                    accepted_draft_len,
                    window_us,
                    steady,
                );
            }
            return Ok(());
        }
        if by_path {
            self.record_budget_window(draft_len, window_us, DFlash2WindowRole::Exploit);
            // The first window also drafts over the prompt's context.
            let steady = self.counters.windows > 1;
            if let (Some(policy), Some(confidence)) =
                (self.path_policy.as_mut(), gated_confidence.as_deref())
            {
                policy.observe(confidence, draft_len, accepted_draft_len, window_us, steady);
            }
            return Ok(());
        }
        self.observe_adaptive_window(MtpDraftPolicyWindow::from_measured_components(
            draft_tokens.len(),
            accepted_draft_len,
            committed_tokens,
            window_us,
            self.history.len().saturating_sub(committed_tokens),
            1,
            self.counters
                .draft_build_us
                .saturating_sub(counters_before.draft_build_us)
                .saturating_add(
                    self.counters
                        .draft_schedule_us
                        .saturating_sub(counters_before.draft_schedule_us),
                ),
            self.counters
                .verify_build_us
                .saturating_sub(counters_before.verify_build_us)
                .saturating_add(
                    self.counters
                        .verify_schedule_us
                        .saturating_sub(counters_before.verify_schedule_us),
                ),
            self.counters
                .projection_build_us
                .saturating_sub(counters_before.projection_build_us),
            self.counters
                .sampling_us
                .saturating_sub(counters_before.sampling_us),
            self.counters
                .host_sync_us
                .saturating_sub(counters_before.host_sync_us),
            self.counters
                .rollback_us
                .saturating_sub(counters_before.rollback_us),
        ));
        Ok(())
    }

    /// Budget that overrides the adaptive policy: the experimental fixed
    /// budget, or the solo budget once this request has run ragged windows
    /// (a request left alone at the end of a batch keeps drafting instead of
    /// calibrating the single-request policy from scratch).
    fn fixed_draft_budget(&self) -> Option<usize> {
        self.experimental_fixed_budget.or_else(|| {
            self.ragged_solo_budget
                .filter(|_| self.counters.ragged_linear_windows > 0)
                .filter(|_| !self.adaptive_group_cost)
        })
    }

    /// The confidence-verify policy of this request's single-request greedy
    /// linear windows: (threshold, draft width), when it applies.
    fn confidence_verify_policy(&self) -> Option<(f32, usize)> {
        self.confidence_verify.filter(|_| {
            self.fixed_draft_budget().is_none()
                && self.request.sampler.temperature <= 0.0
                && !self.request.sampler.uses_position_keyed_v1()
                && self.constraint.is_none()
        })
    }

    fn current_draft_budget(&self) -> usize {
        self.fixed_draft_budget()
            .or_else(|| self.m1.as_ref().map(|m| m.width()))
            .unwrap_or_else(|| {
                self.confidence_verify_policy()
                    .map(|(_, width)| width)
                    .unwrap_or_else(|| self.draft_policy.current_budget())
            })
    }

    fn observe_adaptive_window(&mut self, window: MtpDraftPolicyWindow) {
        let fixed = self.fixed_draft_budget().is_some();
        let role = if fixed || self.m1.is_some() {
            DFlash2WindowRole::Exploit
        } else {
            self.draft_policy.window_role()
        };
        self.record_budget_window(
            window.attempted_draft_tokens,
            window.measured_window_us(),
            role,
        );
        if fixed {
            return;
        }
        if let Some(m1) = &mut self.m1 {
            let old = m1.width();
            m1.observe(
                window.measured_window_us(),
                window.committed_tokens,
                window.accepted_draft_tokens,
                window.context_tokens,
                self.request
                    .max_new_tokens
                    .saturating_sub(self.history.len() - self.request.prompt_ids.len()),
            );
            self.counters.draft_budget_changes += usize::from(old != m1.width());
            return;
        }
        let change = self.draft_policy.observe(window);
        if change.reduced || change.increased {
            self.counters.draft_budget_changes =
                self.counters.draft_budget_changes.saturating_add(1);
        }
    }

    fn record_budget_window(&mut self, width: usize, window_us: u64, role: DFlash2WindowRole) {
        if self.counters.budget_windows.len() <= width {
            self.counters.budget_windows.resize(width + 1, 0);
            self.counters.budget_window_us.resize(width + 1, 0);
        }
        self.counters.budget_windows[width] += 1;
        self.counters.budget_window_us[width] =
            self.counters.budget_window_us[width].saturating_add(window_us);
        match role {
            DFlash2WindowRole::Probe => self.counters.budget_probe_windows += 1,
            DFlash2WindowRole::Calibrate => self.counters.budget_calibration_windows += 1,
            DFlash2WindowRole::Exploit => {}
        }
    }

    /// The path-probability width policy when it drives this request's
    /// single-request linear windows.
    fn path_width_policy(&self) -> Option<&PathWidthPolicy> {
        self.path_policy.as_ref().filter(|_| {
            self.fixed_draft_budget().is_none()
                && self.confidence_verify_policy().is_none()
                && self.dspark_policy.is_none()
        })
    }

    /// The DSpark verify-width policy when it drives this request's windows.
    fn dspark_window_policy(&self) -> Option<&DSparkWindowPolicy> {
        self.dspark_policy.as_ref().filter(|_| {
            self.fixed_draft_budget().is_none() && self.confidence_verify_policy().is_none()
        })
    }

    /// An ordinary decode step. `drafted` is the start of a DSpark window
    /// whose proposal was not worth verifying, with the proposal confidences:
    /// that proposal consumed the pending target context.
    fn fill_ordinary_window(
        &mut self,
        current_token: u32,
        drafted: Option<(Instant, Vec<f32>)>,
    ) -> Result<()> {
        self.settle_target_cache()?;
        let window_started = drafted
            .as_ref()
            .map_or_else(Instant::now, |(started, _)| *started);
        let remaining = self
            .request
            .max_new_tokens
            .saturating_sub(self.emitted_new_tokens);
        if remaining == 0 {
            return Ok(());
        }
        DFlash2VerifyPlan::build(&self.verify_capabilities, 1, 0)?;
        let context_tokens = self.history.len();
        let input: Array = (&[current_token][..], &[1_i32, 1][..]).try_into()?;
        let positions =
            build_position_ids(i32::try_from(self.history.len() - 1)? + self.rope_delta, 1)?;
        let verify_started = Instant::now();
        // Only a terminal decision can discard draft taps. A paused pair
        // must still be able to consume the consecutive context on resume.
        let terminal = self.m1.as_ref().is_some_and(|m| m.stats.stopped);
        let taps = &self.draft.config().dflash_config.target_layer_ids;
        let output = if self.m1.is_some() {
            self.model
                .dflash2_m1_paged()
                .context("missing M1 verifier")?
                .forward_m1(
                    DFlash2TargetForwardMode::OrdinaryDecode,
                    &input,
                    &positions,
                    &mut self.target_cache,
                    if terminal { &[] } else { taps },
                )?
        } else {
            self.model.dflash2_forward_target_on(
                &input,
                &positions,
                Some(&mut self.target_cache),
                taps,
                DFlash2TargetForwardMode::OrdinaryDecode,
                StreamOrDevice::default(),
            )?
        };
        let verify_build_us = elapsed_us(verify_started);
        self.counters.verify_build_us = self
            .counters
            .verify_build_us
            .saturating_add(verify_build_us);

        let projection_started = Instant::now();
        let logits = self
            .model
            .dflash2_project_hidden_on(&output.hidden, StreamOrDevice::default())?;
        let row = logits.reshape((logits.shape().as_slice()[2],))?;
        let row = match self.constraint.as_mut() {
            Some(constraint) => {
                // The GPU runs the step while the host walks the grammar.
                mlx::transforms::async_eval(&[&row, &output.context_hidden])?;
                apply_token_mask(&row, &constraint.compute_mask()?)?
            }
            None => row,
        };
        let projection_build_us = elapsed_us(projection_started);
        self.counters.projection_build_us = self
            .counters
            .projection_build_us
            .saturating_add(projection_build_us);
        let sampling_started = Instant::now();
        let next_token = if self.request.sampler.uses_position_keyed_v1()
            && self.request.sampler.temperature > 0.0
        {
            let rows = row.reshape(&[1_i32, row.shape().as_slice()[0]][..])?;
            sample_position_keyed_v1_batch(
                &[&self.request.sampler],
                &rows,
                &[self.history.as_slice()],
                &[u32::try_from(self.history.len())?],
            )?
            .item::<u32>()?
        } else {
            self.request
                .sampler
                .sample(&row, &self.history, &mut self.prng_state)?
        };
        if !terminal {
            mlx::transforms::eval(&[&output.context_hidden])?;
        }
        let sampling_us = elapsed_us(sampling_started);
        self.counters.sampling_us = self.counters.sampling_us.saturating_add(sampling_us);

        let ordinary_context_hidden = output.context_hidden;
        self.pending_context_hidden = if terminal {
            ordinary_context_hidden.clone()
        } else {
            retain_context_tail(
                drafted.is_none().then_some(&self.pending_context_hidden),
                &ordinary_context_hidden,
                // A d=0 probe is bounded to a handful of windows. Keep every raw
                // target context produced during the probe so its original
                // positions remain contiguous with the paused draft cache; the
                // draft cache performs its own sliding eviction when resumed.
                // The window-cost policy never settles on budget 0 (it probes a
                // drafting window within a bounded interval), so this context stays
                // bounded and is consumed by the next drafting window.
                i32::MAX,
                StreamOrDevice::default(),
            )?
        };
        commit_constraint_token(&mut self.constraint, next_token)?;
        self.history.push(next_token);
        self.pending_tokens.push_back(next_token);
        self.counters.windows = self.counters.windows.saturating_add(1);
        self.counters.ordinary_windows = self.counters.ordinary_windows.saturating_add(1);
        let window_us = elapsed_us(window_started);
        self.counters.window_us = self.counters.window_us.saturating_add(window_us);
        window_trace(|| {
            serde_json::json!({
                "context": context_tokens,
                "kind": if drafted.is_some() { "draft" } else { "ordinary" },
                "anchor": current_token,
                "draft": [],
                "confidence": drafted.as_ref().map(|(_, confidence)| confidence),
                "target": [next_token], "accepted": 0, "committed": 1, "window_us": window_us,
            })
        });
        if self.dspark_window_policy().is_some() {
            self.record_budget_window(0, window_us, DFlash2WindowRole::Exploit);
            let steady = self.counters.budget_windows[0] > 1;
            if let Some(policy) = self.dspark_policy.as_mut() {
                match drafted {
                    Some((_, confidence)) => {
                        policy.observe(Some(&confidence), 0, 0, window_us, steady)
                    }
                    None => policy.observe_paused(window_us),
                }
            }
            return Ok(());
        }
        self.observe_adaptive_window(MtpDraftPolicyWindow::from_measured_components(
            0,
            0,
            1,
            window_us,
            context_tokens,
            1,
            0,
            verify_build_us,
            projection_build_us,
            sampling_us,
            0,
            0,
        ));
        if self.m1.is_none() && self.draft_policy.uses_ordinary_decode() {
            // A completed d=0 probe never re-enters the speculative path. Drop
            // the accumulated raw target context; the target cache is already
            // authoritative for continued ordinary decoding.
            self.pending_context_hidden = ordinary_context_hidden;
        }
        Ok(())
    }
}

struct DFlash2TreeResolution {
    accepted_nodes: Vec<usize>,
    bonus_token: u32,
    row: usize,
}

fn resolve_tree_tokens(
    tree: &DFlash2DraftTree,
    paths: &[Vec<usize>],
    verify_len: usize,
    target_tokens: &[u32],
) -> Result<DFlash2TreeResolution> {
    anyhow::ensure!(
        target_tokens.len() == paths.len().saturating_mul(verify_len),
        "DFlash2 tree target token count {} != {} rows * {verify_len}",
        target_tokens.len(),
        paths.len()
    );
    let mut representative = vec![None; tree.tokens.len()];
    for (row, path) in paths.iter().enumerate() {
        for (position, &node) in path.iter().enumerate() {
            representative[node].get_or_insert((row, position + 1));
        }
    }
    anyhow::ensure!(
        representative.iter().all(Option::is_some),
        "DFlash2 tree has a node absent from every leaf path"
    );
    let mut accepted = Vec::new();
    let mut parent = -1_i32;
    loop {
        let (row, prediction_position) = if parent < 0 {
            (0, 0)
        } else {
            representative[parent as usize].expect("validated tree representative")
        };
        let prediction = target_tokens[row * verify_len + prediction_position];
        let child = tree
            .parents
            .iter()
            .enumerate()
            .find(|(node, candidate_parent)| {
                **candidate_parent == parent && tree.tokens[*node] == prediction
            })
            .map(|(node, _)| node);
        let Some(child) = child else {
            return Ok(DFlash2TreeResolution {
                accepted_nodes: accepted,
                bonus_token: prediction,
                row,
            });
        };
        accepted.push(child);
        parent = child as i32;
    }
}

fn sample_tree_position_keyed_targets(
    logits: &Array,
    sampler: ironmlx_core::sampler::Sampler,
    history: &[u32],
    tree: &DFlash2DraftTree,
    paths: &[Vec<usize>],
    verify_len: usize,
) -> Result<Array> {
    let shape = logits.shape();
    let dims = shape.as_slice();
    anyhow::ensure!(
        dims.len() == 3 && dims[0] as usize == paths.len() && dims[1] as usize == verify_len,
        "DFlash2 tree logits must be [{},{verify_len},V], got {dims:?}",
        paths.len()
    );
    let rows = paths.len().saturating_mul(verify_len);
    let flat = logits.reshape(&[i32::try_from(rows)?, dims[2]][..])?;
    let mut histories = Vec::with_capacity(rows);
    let mut positions = Vec::with_capacity(rows);
    let start = u32::try_from(history.len())?;
    for path in paths {
        for position in 0..verify_len {
            let mut prefix = Vec::with_capacity(history.len() + position);
            prefix.extend_from_slice(history);
            prefix.extend(path.iter().take(position).map(|&node| tree.tokens[node]));
            histories.push(prefix);
            positions.push(
                start
                    .checked_add(u32::try_from(position)?)
                    .ok_or_else(|| anyhow!("DFlash2 tree sampling position overflow"))?,
            );
        }
    }
    let sampler_refs = vec![&sampler; rows];
    let history_refs = histories.iter().map(Vec::as_slice).collect::<Vec<_>>();
    sample_position_keyed_v1_batch(&sampler_refs, &flat, &history_refs, &positions)?
        .reshape(&[i32::try_from(paths.len())?, i32::try_from(verify_len)?][..])
        .map_err(Into::into)
}

/// Controlled constructor failure after real cache allocation. This hook is
/// absent from production builds and never alters the governor or limits.
#[cfg(any(test, feature = "test-support"))]
fn diagnostic_construction_cache(
    cache: Vec<ironmlx_lm::core::cache::layer::LayerCache>,
    width: i32,
) -> Result<Vec<ironmlx_lm::core::cache::layer::LayerCache>> {
    static REMAINING: std::sync::OnceLock<std::sync::atomic::AtomicUsize> =
        std::sync::OnceLock::new();
    let remaining = REMAINING.get_or_init(|| {
        std::sync::atomic::AtomicUsize::new(
            std::env::var("IRONMLX_DIAGNOSTIC_DFLASH2_CONSTRUCTION_FAILURES")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(0),
        )
    });
    if remaining
        .try_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |count| count.checked_sub(1),
        )
        .is_ok()
    {
        tracing::warn!(
            width,
            "controlled DFlash2 constructor failure after real cache allocation"
        );
        return Err(anyhow!("injected native allocation failure")
            .context(format!("DFlash2 initial target cache width={width}")));
    }
    Ok(cache)
}

fn ensure_dflash2_request_not_cancelled(is_cancelled: Option<&dyn Fn() -> bool>) -> Result<()> {
    if is_cancelled.is_some_and(|is_cancelled| is_cancelled()) {
        anyhow::bail!("DFlash2 request cancelled");
    }
    Ok(())
}

/// A cancelled prefill says how far it got: `position` prompt tokens are in
/// the target cache, `restored` of them from the prefix cache.
fn dflash2_prefill_cancelled(position: i32, prompt_len: usize, restored: usize) -> anyhow::Error {
    anyhow!("DFlash2 request cancelled").context(format!(
        "prefill stopped at {position} of {prompt_len} prompt tokens \
         ({restored} restored from the prefix cache)"
    ))
}

fn materialize_dflash2_target_cache_prefix(
    target_cache: &[LayerCache],
    expected_cached_len: i32,
) -> Result<()> {
    let Some((entry, cached_len)) = prefix_entry_for_row(target_cache, 0)? else {
        anyhow::bail!("DFlash2 restored target cache is empty");
    };
    anyhow::ensure!(
        cached_len == expected_cached_len,
        "DFlash2 restored target offset {cached_len} != artifact offset {expected_cached_len}"
    );
    entry.eval()
}

/// The uniform in `[0, 1)` a request with `key` samples `position` with
/// (SplitMix64 of the two).
fn position_uniform(key: u64, position: u64) -> f32 {
    (position_bits(key, position) >> 40) as f32 / (1_u32 << 24) as f32
}

/// The 64 bits [`position_uniform`] takes its uniform from.
fn position_bits(key: u64, position: u64) -> u64 {
    let mix = |x: u64| {
        let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    mix(mix(key) ^ position)
}

/// Tokens of a request's lookup chains the target has to have taken one
/// after another, a window's worth, for its next window to be a chain alone
/// with no tree drafted for it.
const LOOKUP_STREAK: usize = 16;
/// Most context rows that wait for a draft while windows are chains alone.
const LOOKUP_PENDING_ROWS: i32 = 512;

/// Streams of a request's key: the noise a window's draft draws its tree
/// with, the one drafted behind a verify, and its rows' rejection tests.
const DRAW_SALT: u64 = 0x6472_6177_5f74_7265;
const NEXT_SALT: u64 = 0x6e65_7874_5f77_696e;
const TEST_SALT: u64 = 0x7465_7374_5f72_6f77;
const REPICK_SALT: u64 = 0x7265_7069_636b_5f72;

/// Run a response's first pick once, sampled, so its kernels exist before
/// the first request.
pub fn prewarm_first_sample(vocab: i32) -> Result<()> {
    let logits = Array::zeros([1, 1, vocab], mlx::Dtype::Bfloat16)?;
    let sampler = ironmlx_core::sampler::Sampler::greedy()
        .with_temperature(1.0)
        .with_top_k(20)
        .with_top_p(0.95);
    let mut state = mlx::random::key(0)?;
    sample_initial_token(&logits, sampler, &[0], &mut state, &mut None)?;
    // A constrained request writes its masks into the logits.
    let masked = mlx::ops::indexing::put_along_axis(
        &logits.reshape(&[-1][..])?,
        &Array::zeros([16], mlx::Dtype::Uint32)?,
        &Array::zeros([16], mlx::Dtype::Bfloat16)?,
        0,
    )?;
    mlx::transforms::eval(&[&masked])?;
    Ok(())
}

fn sample_initial_token(
    logits: &Array,
    sampler: ironmlx_core::sampler::Sampler,
    history: &[u32],
    prng_state: &mut Array,
    constraint: &mut Option<ConstraintSession>,
) -> Result<u32> {
    // The prefill behind `logits` is evaluated: a failed Neural Engine share
    // left NaN there.
    ironmlx_lm::nn::dense_ane_ffn_check()?;
    let shape = logits.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] != 1 || dims[1] != 1 {
        return Err(anyhow!(
            "DFlash2 initial logits must be [1,1,V], got {dims:?}"
        ));
    }
    let row = logits.reshape((dims[2],))?;
    let row = match constraint {
        Some(session) => apply_token_mask(&row, &session.compute_mask()?)?,
        None => row,
    };
    if sampler.uses_position_keyed_v1() && sampler.temperature > 0.0 {
        let rows = row.reshape(&[1_i32, dims[2]][..])?;
        let token = sample_position_keyed_v1_batch(
            &[&sampler],
            &rows,
            &[history],
            &[u32::try_from(history.len())?],
        )?;
        return token.item::<u32>().map_err(Into::into);
    }
    sampler.sample(&row, history, prng_state)
}

/// The token a constrained window row takes from its masked logits: `row`
/// of `logits` (`[1, rows, vocab]`), by the request's sampler and `uniform`.
fn constrained_row_token(
    logits: &Array,
    row: usize,
    mask: &ironmlx_lm::core::constrained::SimpleVob,
    sampler: ironmlx_core::sampler::Sampler,
    uniform: f32,
) -> Result<u32> {
    let (row, width) = (i32::try_from(row)?, logits.shape_at(2));
    let logits = mlx::ops::indexing::slice(logits, [0, row, 0], [1, row + 1, width])?;
    let masked =
        apply_token_mask(&logits.reshape(&[width][..])?, mask)?.reshape(&[1_i32, 1, width][..])?;
    let tokens = if sampler.is_greedy() {
        argmax_last(&masked)?.to_vec::<u32>()?
    } else {
        prepare_dflash2_exact_sampling(&masked, sampler, 0, true)?
            .expect("exact sampling requested")
            .sample(&[uniform])?
    };
    tokens
        .first()
        .copied()
        .ok_or_else(|| anyhow!("DFlash2 constrained row produced no token"))
}

fn constrain_dflash2_verified_logits(
    constraint: Option<&ConstraintSession>,
    logits: &Array,
    draft_tokens: &[u32],
) -> Result<Array> {
    match constraint {
        Some(constraint) => apply_speculative_token_masks(
            logits,
            &[Some(constraint.speculative_masks(draft_tokens)?)],
        ),
        None => Ok(logits.clone()),
    }
}

fn commit_constraint_token(constraint: &mut Option<ConstraintSession>, token: u32) -> Result<()> {
    if let Some(constraint) = constraint {
        constraint.commit_token(token)?;
    }
    Ok(())
}

fn dflash2_target_forward_mode(
    sampler: ironmlx_core::sampler::Sampler,
) -> DFlash2TargetForwardMode {
    if sampler.is_greedy() {
        DFlash2TargetForwardMode::GreedyVerify
    } else {
        DFlash2TargetForwardMode::SampledVerify
    }
}

fn prepare_dflash2_exact_sampling(
    target_logits: &Array,
    sampler: ironmlx_core::sampler::Sampler,
    draft_len: usize,
    exact_sampling: bool,
) -> Result<Option<PreparedTargetTokenSampling>> {
    if !exact_sampling {
        return Ok(None);
    }
    let shape = target_logits.shape();
    let dims = shape.as_slice();
    let positions = draft_len + 1;
    anyhow::ensure!(
        dims.len() == 3 && dims[0] == 1 && dims[1] as usize == positions,
        "prepared DFlash2 target logits must be [1, {positions}, V], got {dims:?}"
    );
    let rows = target_logits.reshape(&[i32::try_from(positions)?, dims[2]][..])?;
    let sampler_refs = vec![&sampler; positions];
    let empty_histories = vec![&[][..]; positions];
    prepare_target_tokens_with_uniforms_batch(&sampler_refs, &rows, &empty_histories).map(Some)
}

fn resolve_dflash2_window(
    draft_tokens: &[u32],
    greedy_verified_tokens: Option<&[u32]>,
    target_logits: &Array,
    sampler: ironmlx_core::sampler::Sampler,
    history: &[u32],
    prng_state: &mut Array,
) -> Result<SpeculativeResolution> {
    if sampler.is_greedy() {
        let target_tokens = greedy_verified_tokens
            .ok_or_else(|| anyhow!("DFlash2 greedy verification tokens are absent"))?;
        return resolve_speculative_tokens(draft_tokens, target_tokens);
    }
    if sampler.uses_position_keyed_v1() && sampler.temperature > 0.0 {
        let target_tokens =
            sample_dflash2_position_keyed_targets(target_logits, sampler, history, draft_tokens)?;
        return resolve_exact_deterministic_target_tokens(draft_tokens, &target_tokens);
    }
    if sampler.temperature > 0.0 {
        return resolve_exact_deterministic_target_logits(
            draft_tokens,
            target_logits,
            sampler,
            history,
            prng_state,
        );
    }
    let target_tokens = sample_logits_positions(target_logits, sampler, history, prng_state)?;
    resolve_speculative_tokens(draft_tokens, &target_tokens)
}

fn sample_dflash2_position_keyed_targets(
    target_logits: &Array,
    sampler: ironmlx_core::sampler::Sampler,
    history: &[u32],
    draft_tokens: &[u32],
) -> Result<Vec<u32>> {
    let shape = target_logits.shape();
    let dims = shape.as_slice();
    let positions = draft_tokens.len() + 1;
    anyhow::ensure!(
        dims.len() == 3 && dims[0] == 1 && dims[1] as usize == positions,
        "position-keyed DFlash2 target logits must be [1,{positions},V], got {dims:?}"
    );
    let rows = target_logits.reshape(&[i32::try_from(positions)?, dims[2]][..])?;
    let histories = (0..positions)
        .map(|position| {
            let mut prefix = Vec::with_capacity(history.len() + position);
            prefix.extend_from_slice(history);
            prefix.extend_from_slice(&draft_tokens[..position]);
            prefix
        })
        .collect::<Vec<_>>();
    let history_refs = histories.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let sampler_refs = vec![&sampler; positions];
    let start = u32::try_from(history.len())?;
    let absolute_positions = (0..positions)
        .map(|position| {
            start
                .checked_add(position as u32)
                .ok_or_else(|| anyhow!("sampling position overflow"))
        })
        .collect::<Result<Vec<_>>>()?;
    let sampled =
        sample_position_keyed_v1_batch(&sampler_refs, &rows, &history_refs, &absolute_positions)?;
    sampled.to_vec::<u32>().map_err(Into::into)
}

fn sequence_len(array: &Array) -> Result<i32> {
    let shape = array.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] != 1 {
        return Err(anyhow!(
            "DFlash2 expected single-row [1,S,H] tensor, got {dims:?}"
        ));
    }
    Ok(dims[1])
}

fn sequence_len_batched(array: &Array) -> Result<i32> {
    let shape = array.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] <= 0 {
        return Err(anyhow!(
            "DFlash2 expected batched [B,S,H] tensor, got {dims:?}"
        ));
    }
    Ok(dims[1])
}

/// Bytes the process must free before a prefix save fits under the
/// governor's soft watermark, where admission starts to shed the cache and
/// reject requests.
fn prefix_save_shortfall(stored_bytes: usize) -> usize {
    memory_shortfall(stored_bytes, |snapshot| snapshot.soft_watermark_bytes)
}

/// Bytes the process must free before a prefill chunk's working memory fits
/// under the governor's hard watermark: the margin below the ceiling covers
/// what the estimate misses.
fn prefill_chunk_shortfall(working_bytes: usize) -> usize {
    memory_shortfall(working_bytes, |snapshot| snapshot.hard_watermark_bytes)
}

/// Bytes the process must free before `bytes` more fit under `limit`.
/// Buffers MLX holds for reuse are returned first: they count as usage but
/// are not needed.
fn memory_shortfall(
    bytes: usize,
    limit: fn(&crate::core::process_memory::MemoryGovernorSnapshot) -> usize,
) -> usize {
    let governor = crate::core::process_memory::global_process_memory_governor();
    let shortfall = |snapshot: crate::core::process_memory::MemoryGovernorSnapshot| {
        if snapshot.effective_ceiling_bytes == 0 {
            return 0;
        }
        snapshot
            .current_usage_bytes
            .saturating_add(bytes)
            .saturating_sub(limit(&snapshot))
    };
    let needed = shortfall(governor.sample_process());
    if needed == 0 {
        return 0;
    }
    mlx::transforms::clear_cache();
    shortfall(governor.refresh_after_release(&mut |snapshot| shortfall(*snapshot) == 0))
}

fn array_payload_bytes(array: &Array) -> usize {
    array.size().saturating_mul(array.dtype().byte_size())
}

fn slice_batch_row(array: &Array, row: usize, target: StreamOrDevice) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || row >= dims[0] as usize {
        return Err(anyhow!(
            "DFlash2 cannot slice batch row {row} from shape {dims:?}"
        ));
    }
    mlx::ops::indexing::slice_strided_on(
        array,
        &[row as i32, 0, 0][..],
        &[row as i32 + 1, dims[1], dims[2]][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

/// Whether `tokens` hold the drafter's reserved mask token, when it has one.
fn holds_reserved_token(tokens: &[u32], reserved: Option<u32>) -> bool {
    reserved.is_some_and(|mask| tokens.contains(&mask))
}

fn materialize_dflash2_draft_tokens(
    draft_tokens: &Array,
    batch_size: usize,
    draft_len: usize,
    reserved: Option<u32>,
) -> Result<Vec<Vec<u32>>> {
    let flat = draft_tokens.to_vec::<u32>()?;
    let rows = flat
        .chunks_exact(draft_len)
        .map(<[u32]>::to_vec)
        .collect::<Vec<_>>();
    anyhow::ensure!(
        rows.len() == batch_size && flat.len() == batch_size.saturating_mul(draft_len),
        "DFlash2 B={batch_size} draft host result has invalid length {}",
        flat.len()
    );
    for tokens in &rows {
        anyhow::ensure!(
            !holds_reserved_token(tokens, reserved),
            "DFlash2 draft emitted reserved mask token {reserved:?}"
        );
    }
    Ok(rows)
}

fn slice_sequence_position(hidden: &Array, position: i32, target: StreamOrDevice) -> Result<Array> {
    let shape = hidden.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] != 1 || position < 0 || position >= dims[1] {
        return Err(anyhow!(
            "DFlash2 cannot slice position {position} from hidden shape {dims:?}"
        ));
    }
    mlx::ops::indexing::slice_strided_on(
        hidden,
        &[0_i32, position, 0][..],
        &[1_i32, position + 1, dims[2]][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

fn slice_sequence_position_batched(
    hidden: &Array,
    position: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let shape = hidden.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] <= 0 || position < 0 || position >= dims[1] {
        return Err(anyhow!(
            "DFlash2 cannot slice batched position {position} from hidden shape {dims:?}"
        ));
    }
    mlx::ops::indexing::slice_strided_on(
        hidden,
        &[0_i32, position, 0][..],
        &[dims[0], position + 1, dims[2]][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

fn slice_sequence_prefix(hidden: &Array, length: i32, target: StreamOrDevice) -> Result<Array> {
    let shape = hidden.shape();
    let dims = shape.as_slice();
    if dims.len() != 3 || dims[0] != 1 || length <= 0 || length > dims[1] {
        return Err(anyhow!(
            "DFlash2 cannot slice prefix {length} from hidden shape {dims:?}"
        ));
    }
    mlx::ops::indexing::slice_strided_on(
        hidden,
        &[0_i32, 0, 0][..],
        &[1_i32, length, dims[2]][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

/// Return a continuation from this request's prompt. The small bounded scan
/// avoids building a second prompt index on the latency-critical prefill path.
fn prompt_continuation<'a>(prompt: &'a [u32], history: &[u32], limit: usize) -> Option<&'a [u32]> {
    const MATCH: usize = 4;
    let prompt = &prompt[prompt.len().saturating_sub(8192)..];
    let suffix = history.get(history.len().checked_sub(MATCH)?..)?;
    let searchable = prompt.get(..prompt.len().checked_sub(1)?)?;
    let at = searchable
        .windows(MATCH)
        .rposition(|candidate| candidate == suffix)?
        + MATCH;
    let continuation = &prompt[at..prompt.len().min(at + limit)];
    (continuation.len() >= 2).then_some(continuation)
}

fn retain_context_tail(
    previous: Option<&Array>,
    next: &Array,
    limit: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let combined = match previous {
        Some(previous) => mlx::ops::shape::concatenate_on(&[previous, next], 1, target)?,
        None => next.clone(),
    };
    let len = sequence_len(&combined)?;
    if len <= limit {
        return Ok(combined);
    }
    let shape = combined.shape();
    let hidden = shape.as_slice()[2];
    mlx::ops::indexing::slice_strided_on(
        &combined,
        &[0_i32, len - limit, 0][..],
        &[1_i32, len, hidden][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

fn retain_context_tail_batched(
    previous: Option<&Array>,
    next: &Array,
    limit: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let combined = match previous {
        Some(previous) => mlx::ops::shape::concatenate_on(&[previous, next], 1, target)?,
        None => next.clone(),
    };
    let len = sequence_len_batched(&combined)?;
    if len <= limit {
        return Ok(combined);
    }
    let shape = combined.shape();
    let dims = shape.as_slice();
    mlx::ops::indexing::slice_strided_on(
        &combined,
        &[0_i32, len - limit, 0][..],
        &[dims[0], len, dims[2]][..],
        &[1_i32, 1, 1][..],
        target,
    )
    .map_err(Into::into)
}

/// Largest linear draft budget a long-context tree window replaces.
const LONG_TREE_MAX_BUDGET: usize = 5;

/// First-token acceptance below which a long-context window verifies a
/// flat tree.
const LONG_TREE_FIRST_ACCEPT: f64 = 0.6;

/// Diagnostic-only DFlash2 window stage accounting
/// (`IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_STAGES=1`): evaluates and synchronizes
/// at stage boundaries and records the wall time of each stage. It removes
/// CPU/GPU overlap, so stage times attribute work but are not production
/// timings. Default off; never enabled by a serving profile.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize)]
pub struct WindowStageRecord {
    pub kind: &'static str,
    pub stages: Vec<(&'static str, u64)>,
    pub drafted: usize,
    pub accepted: usize,
    pub emitted: usize,
    pub context: usize,
}

static WINDOW_STAGE_RECORDS: std::sync::Mutex<Vec<WindowStageRecord>> =
    std::sync::Mutex::new(Vec::new());

/// Diagnostic-only: drain the recorded window stages.
#[doc(hidden)]
pub fn take_window_stage_records() -> Vec<WindowStageRecord> {
    std::mem::take(&mut *WINDOW_STAGE_RECORDS.lock().expect("stage records"))
}

/// Diagnostic-only (`IRONMLX_DIAGNOSTIC_RAGGED_TIMELINE=1`): record host
/// timestamps (microseconds since the window start) of a ragged window's
/// phases without synchronizing.
fn ragged_timeline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("IRONMLX_DIAGNOSTIC_RAGGED_TIMELINE").as_deref() == Ok("1"))
}

/// Draft length of a ragged linear window of `width` rows sharing the draft
/// budget `base` (`DFLASH2_RAGGED_FILL_ROWS`, with `DFLASH2_RAGGED_TAIL` so a
/// row near its limit keeps only the tokens it still needs): narrower windows
/// draft more, up to the fill rows in all and the draft block. Depends on the
/// width only, so every row's tokens are those of the budget-`base` path
/// (verify rows are width-invariant).
fn ragged_window_draft_len(base: usize, width: usize, block_size: usize) -> usize {
    static FILL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let fill = *FILL.get_or_init(|| {
        ironmlx_core::m5_profile::setting(
            ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_FILL_ROWS,
        )
        .and_then(|v| v.parse().ok())
        .filter(|_| ragged_tail_requested())
    });
    match fill {
        Some(rows) if width > 0 && base > 0 => base
            .max((rows / width).saturating_sub(1))
            .min(block_size.saturating_sub(1).max(base)),
        _ => base,
    }
}

/// M5 profile setting `DFLASH2_RAGGED_TAIL`: rows with fewer remaining
/// tokens than the draft budget stay in the ragged batch; the window keeps
/// only the tokens they still need.
fn ragged_tail_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_TAIL)
    })
}

/// Argmax over the vocabulary of verify logits: the many-threadgroup kernel
/// (identical result for finite logits) when it applies, else MLX.
fn argmax_last(logits: &Array) -> Result<Array> {
    match ironmlx_lm::nn::fast_argmax::argmax_last_on(logits, StreamOrDevice::default())? {
        Some(tokens) => Ok(tokens),
        None => Ok(mlx::ops::reduction::argmax(logits, -1, false)?),
    }
}

/// M5 profile setting `DFLASH2_GPU_COMMIT`.
fn gpu_commit_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::DFLASH2_GPU_COMMIT)
    })
}

/// Diagnostic-only (`IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_TRACE=<path>`): append
/// one JSON line per single-request window without synchronizing.
fn window_trace(record: impl FnOnce() -> serde_json::Value) {
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let file = FILE.get_or_init(|| {
        let path = std::env::var_os("IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_TRACE")?;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(std::sync::Mutex::new)
    });
    if let Some(file) = file {
        use std::io::Write;
        let _ = writeln!(file.lock().expect("window trace"), "{}", record());
    }
}

fn window_trace_enabled() -> bool {
    std::env::var_os("IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_TRACE").is_some()
}

fn window_stages_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_STAGES").as_deref() == Ok("1")
    })
}

struct StageClock {
    last: Instant,
    stages: Vec<(&'static str, u64)>,
}

impl StageClock {
    fn start() -> Result<Option<Self>> {
        if !window_stages_enabled() {
            return Ok(None);
        }
        mlx::transforms::synchronize()?;
        Ok(Some(Self {
            last: Instant::now(),
            stages: Vec::new(),
        }))
    }

    /// Records the stage's wall time and, as `<stage>_exec`, the part spent
    /// in evaluation and synchronization (the rest is host graph building
    /// with the GPU idle since the previous boundary).
    fn mark(clock: &mut Option<Self>, stage: &'static str, arrays: &[&Array]) -> Result<()> {
        if let Some(clock) = clock.as_mut() {
            let built = Instant::now();
            if !arrays.is_empty() {
                mlx::transforms::eval(arrays)?;
            }
            mlx::transforms::synchronize()?;
            let now = Instant::now();
            clock
                .stages
                .push((stage, (now - clock.last).as_micros() as u64));
            let exec = match stage {
                "draft" => "draft_exec",
                "verify" => "verify_exec",
                "head" => "head_exec",
                "commit" => "commit_exec",
                _ => "other_exec",
            };
            clock.stages.push((exec, (now - built).as_micros() as u64));
            clock.last = now;
        }
        Ok(())
    }

    fn finish(
        clock: Option<Self>,
        kind: &'static str,
        drafted: usize,
        accepted: usize,
        emitted: usize,
        context: usize,
    ) {
        if let Some(clock) = clock {
            WINDOW_STAGE_RECORDS
                .lock()
                .expect("stage records")
                .push(WindowStageRecord {
                    kind,
                    stages: clock.stages,
                    drafted,
                    accepted,
                    emitted,
                    context,
                });
        }
    }
}

fn cache_barrier_arrays<'a>(cache: &'a [LayerCache], extra: &'a Array) -> Vec<&'a Array> {
    let mut arrays: Vec<&Array> = cache
        .iter()
        .flat_map(LayerCache::diagnostic_buffers)
        .collect();
    arrays.push(extra);
    arrays
}

/// Diagnostic-only: with `IRONMLX_DIAGNOSTIC_DFLASH2_RAGGED_DRAFT_CHECK=1`,
/// every ragged window also runs the former per-row draft path on cloned
/// draft caches and compares its tokens with the batched proposal.
fn ragged_draft_check_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IRONMLX_DIAGNOSTIC_DFLASH2_RAGGED_DRAFT_CHECK").as_deref() == Ok("1")
    })
}

static RAGGED_DRAFT_CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RAGGED_DRAFT_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn per_row_ragged_drafts<M: DFlash2Target>(
    rows: &[&mut DFlash2TextGenerationStream<'_, M>],
    current_tokens: &[u32],
    verify_len: usize,
    mask_token: u32,
) -> Result<Array> {
    let target = StreamOrDevice::default();
    let mut drafts = Vec::with_capacity(rows.len());
    for (row, &current_token) in rows.iter().zip(current_tokens) {
        let mut block = vec![current_token];
        block.resize(verify_len, mask_token);
        let block_arr: Array = (&block[..], &[1_i32, i32::try_from(verify_len)?][..]).try_into()?;
        let mut cache = row.draft_cache.clone();
        drafts.push(row.draft.propose_greedy_on(
            row.model,
            &block_arr,
            &row.pending_context_hidden,
            &mut cache,
            target,
        )?);
    }
    let refs = drafts.iter().collect::<Vec<_>>();
    Ok(mlx::ops::shape::concatenate_on(&refs, 0, target)?)
}

fn record_ragged_draft_check(reference: &Array, batched: &Array) -> Result<()> {
    use std::sync::atomic::Ordering;
    let expected = reference.to_vec::<u32>()?;
    let actual = batched.to_vec::<u32>()?;
    let checks = RAGGED_DRAFT_CHECKS.fetch_add(1, Ordering::Relaxed) + 1;
    if expected != actual {
        let mismatches = RAGGED_DRAFT_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!(
            diagnostic = "dflash2_ragged_draft_check",
            checks,
            mismatches,
            ?expected,
            ?actual,
            "ragged batched draft differs from the per-row draft"
        );
    } else if checks.is_multiple_of(100) {
        tracing::warn!(
            diagnostic = "dflash2_ragged_draft_check",
            checks,
            mismatches = RAGGED_DRAFT_MISMATCHES.load(Ordering::Relaxed),
            "ragged batched draft check summary"
        );
    }
    Ok(())
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Diagnostic-only memory phase record. Reads counters; never evaluates arrays,
/// adds barriers or changes graph roots. Enabled by
/// `IRONMLX_DIAGNOSTIC_MEMORY_PHASES=1`.
fn prefill_chunk_cache_reset_requested() -> bool {
    static REQUESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUESTED.get_or_init(|| {
        let enabled = ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::PREFILL_CHUNK_CACHE_RESET,
        );
        if enabled {
            tracing::info!("prefill chunk cache reset enabled");
        }
        enabled
    })
}

/// Diagnostic-only prefill phase timing, enabled by
/// `IRONMLX_DIAGNOSTIC_DFLASH2_PREFILL_PHASES=1`. Reads the clock only at the
/// prefill's existing synchronization points; adds no evaluation.
struct PrefillPhaseDiagnostic {
    last: Instant,
    /// (phase, size, elapsed us, MLX active MiB, MLX cache MiB, footprint MiB)
    phases: Vec<(&'static str, i32, u64, usize, usize, usize)>,
}

pub(crate) fn prefill_phase_diagnostic_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IRONMLX_DIAGNOSTIC_DFLASH2_PREFILL_PHASES").as_deref() == Ok("1")
    })
}

impl PrefillPhaseDiagnostic {
    fn start() -> Option<Self> {
        prefill_phase_diagnostic_enabled().then(|| Self {
            last: Instant::now(),
            phases: Vec::new(),
        })
    }

    fn mark(this: &mut Option<Self>, phase: &'static str, size: i32) {
        if let Some(this) = this {
            let now = Instant::now();
            let us = u64::try_from((now - this.last).as_micros()).unwrap_or(u64::MAX);
            // Counter reads only; no evaluation.
            let memory = mlx::memory::snapshot();
            let footprint = super::process_memory::macos_phys_footprint_bytes().unwrap_or(0);
            this.phases.push((
                phase,
                size,
                us,
                memory.active_bytes >> 20,
                memory.cache_bytes >> 20,
                footprint >> 20,
            ));
            this.last = Instant::now();
        }
    }

    fn finish(
        this: Option<Self>,
        execution: DFlash2PrefillExecution,
        prompt_len: usize,
        hit_tokens: usize,
    ) {
        if let Some(this) = this {
            let phases = this
                .phases
                .iter()
                .map(|(phase, size, us, active, cache, footprint)| {
                    format!("{phase}:{size}:{us}:{active}:{cache}:{footprint}")
                })
                .collect::<Vec<_>>()
                .join(",");
            tracing::warn!(
                diagnostic = "dflash2_prefill_phases",
                execution = ?execution,
                prompt_len,
                hit_tokens,
                phases,
                "diagnostic prefill phases; not a formal measurement"
            );
        }
    }
}

fn memory_phase_diagnostic(phase: &str, position: i32, prompt_len: usize) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED
        .get_or_init(|| std::env::var("IRONMLX_DIAGNOSTIC_MEMORY_PHASES").as_deref() == Ok("1"))
    {
        return;
    }
    let memory = mlx::memory::snapshot();
    let (prepared_count, prepared_bytes) = ironmlx_lm::nn::m5_prepared_totals();
    let (shared_stores, shared_to_tiled, shared_to_native) =
        ironmlx_lm::nn::shared_weight_layout_totals();
    tracing::warn!(
        diagnostic = "memory_phase",
        phase,
        position,
        prompt_len,
        active_bytes = memory.active_bytes,
        cache_bytes = memory.cache_bytes,
        peak_bytes = memory.peak_bytes,
        footprint_bytes = super::process_memory::macos_phys_footprint_bytes().unwrap_or(0),
        m5_prepared_count = prepared_count,
        m5_prepared_bytes = prepared_bytes,
        shared_stores,
        shared_to_tiled,
        shared_to_native,
        "diagnostic memory phase; not a formal resource measurement"
    );
}

fn dflash2_prefill_chunk_len(
    remaining: i32,
    requested_chunk_size: usize,
    position: i32,
    execution: DFlash2PrefillExecution,
) -> i32 {
    let ordinary_chunk = if requested_chunk_size == 0 {
        remaining
    } else {
        (requested_chunk_size as i32).min(remaining)
    };
    if execution == DFlash2PrefillExecution::SchedulerB1
        && position == 0
        && ordinary_chunk == remaining
        && remaining > 1
    {
        remaining - 1
    } else {
        ordinary_chunk
    }
}

/// Tokens the prefill chunk starting at `position` covers. It ends at the
/// chat turn boundary when it would reach past it, so the state there can be
/// saved for the next turn. An image prompt's chunk never splits an image's
/// pad run and absorbs a short final text tail, except across that boundary:
/// the tail there is the generation suffix, and no pad run reaches into it.
///
/// `preserve_scheduler_split` (Flash) keeps the ordinary scheduler's
/// `[N-1] + [1]` image prefill: absorbing the final token would silently turn
/// that single-chunk split into `[N]`.
fn dflash2_next_prefill_chunk_len(
    prompt_ids: &[u32],
    position: i32,
    requested_chunk_size: usize,
    execution: DFlash2PrefillExecution,
    turn_boundary: Option<i32>,
    image_token_id: Option<i32>,
    preserve_scheduler_split: bool,
) -> i32 {
    let prompt_len = i32::try_from(prompt_ids.len()).unwrap_or(i32::MAX);
    let up_to_boundary = |chunk_len: i32| match turn_boundary {
        Some(boundary) if position < boundary => chunk_len.min(boundary - position),
        _ => chunk_len,
    };
    let remaining = prompt_len - position;
    let chunk_len = up_to_boundary(dflash2_prefill_chunk_len(
        remaining,
        requested_chunk_size,
        position,
        execution,
    ));
    let Some(image_token_id) = image_token_id else {
        return chunk_len;
    };
    if preserve_scheduler_split
        && execution == DFlash2PrefillExecution::SchedulerB1
        && position == 0
        && remaining > 1
        && chunk_len == remaining - 1
        && (requested_chunk_size == 0 || remaining as usize <= requested_chunk_size)
    {
        return chunk_len;
    }
    up_to_boundary(
        extend_vl_chunk_end_for_image_pad(
            prompt_ids,
            image_token_id,
            position,
            position + chunk_len,
        ) - position,
    )
}

fn should_cache_dflash2_prefill_boundary(
    prompt_len: i32,
    position: i32,
    chunk_len: i32,
    requested_chunk_size: usize,
    execution: DFlash2PrefillExecution,
) -> bool {
    let next_position = position + chunk_len;
    if next_position == prompt_len {
        return true;
    }
    let next_remaining = prompt_len - next_position;
    let next_chunk_len = dflash2_prefill_chunk_len(
        next_remaining,
        requested_chunk_size,
        next_position,
        execution,
    );
    next_position + next_chunk_len == prompt_len
}

fn rate_per_second(tokens: usize, elapsed_us: u64) -> f64 {
    if elapsed_us == 0 {
        0.0
    } else {
        tokens as f64 * 1_000_000.0 / elapsed_us as f64
    }
}

#[cfg(test)]
#[path = "dflash2_moe_tests.rs"]
mod moe_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn dspark_prompt_copy_uses_only_an_earlier_continuation_and_honors_the_budget() {
        let prompt = [9, 1, 2, 3, 4, 11, 12, 1, 2, 3, 4, 21, 22, 23];
        assert_eq!(
            prompt_continuation(&prompt, &[8, 1, 2, 3, 4], 2),
            Some(&[21, 22][..])
        );
        assert_eq!(prompt_continuation(&prompt, &[1, 2, 3, 4], 1), None);
        assert_eq!(prompt_continuation(&prompt, &[4, 21, 22, 23], 7), None);
        assert_eq!(prompt_continuation(&prompt, &[1, 2, 3], 7), None);
    }

    #[test]
    fn flash_image_prefill_keeps_scheduler_tail_but_retains_chunked_absorption() {
        let mut prompt = vec![1; 91];
        prompt[4..68].fill(42);
        let plan = |requested, execution, preserve| {
            dflash2_next_prefill_chunk_len(
                &prompt,
                0,
                requested,
                execution,
                None,
                Some(42),
                preserve,
            )
        };
        assert_eq!(plan(2048, DFlash2PrefillExecution::SchedulerB1, true), 90);
        assert_eq!(plan(0, DFlash2PrefillExecution::SchedulerB1, true), 90);
        assert_eq!(plan(16, DFlash2PrefillExecution::SchedulerB1, true), 91);
        assert_eq!(plan(2048, DFlash2PrefillExecution::SchedulerB1, false), 91);
        assert_eq!(
            plan(90, DFlash2PrefillExecution::GenerationStream, true),
            91
        );
    }

    #[test]
    #[serial]
    fn fixed_budget_is_capped_by_the_configured_block_size() {
        let name = ironmlx_core::m5_profile::settings::DFLASH2_FIXED_BUDGET;
        let previous = std::env::var(name).ok();
        std::env::set_var(name, "7");
        let small_block = experimental_fixed_budget(3);
        let full_block = experimental_fixed_budget(7);
        match previous {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
        assert_eq!(small_block.expect("block 4"), Some(3));
        assert_eq!(full_block.expect("block 8"), Some(7));
    }

    #[test]
    fn automatic_block_size_uses_checkpoint_width_up_to_q8() {
        assert_eq!(
            resolve_dflash2_block_size(None, 4, DEFAULT_DFLASH2_BLOCK_SIZE_CAP).expect("Q4 auto"),
            DFlash2BlockSizeResolution {
                checkpoint_block_size: 4,
                block_size: 4,
                explicit: false,
            }
        );
        assert_eq!(
            resolve_dflash2_block_size(None, 8, DEFAULT_DFLASH2_BLOCK_SIZE_CAP)
                .expect("Q8 auto")
                .block_size,
            8
        );
        assert_eq!(
            resolve_dflash2_block_size(None, 32, DEFAULT_DFLASH2_BLOCK_SIZE_CAP)
                .expect("b32 remains Q8 by default")
                .block_size,
            8
        );
    }

    #[test]
    fn explicit_block_size_preserves_q16_opt_in_and_checkpoint_guard() {
        let q16 = resolve_dflash2_block_size(Some(16), 32, DEFAULT_DFLASH2_BLOCK_SIZE_CAP)
            .expect("explicit Q16");
        assert_eq!(q16.block_size, 16);
        assert!(q16.explicit);
        assert!(resolve_dflash2_block_size(Some(16), 8, DEFAULT_DFLASH2_BLOCK_SIZE_CAP).is_err());
        assert!(resolve_dflash2_block_size(Some(1), 8, DEFAULT_DFLASH2_BLOCK_SIZE_CAP).is_err());
    }

    fn assert_array_exact(label: &str, expected: &Array, actual: &Array) {
        assert_eq!(expected.shape(), actual.shape(), "{label} shape");
        let expected = mlx::ops::cast::astype(expected, mlx::Dtype::Float32)
            .expect("cast expected")
            .to_vec::<f32>()
            .expect("read expected");
        let actual = mlx::ops::cast::astype(actual, mlx::Dtype::Float32)
            .expect("cast actual")
            .to_vec::<f32>()
            .expect("read actual");
        if expected != actual {
            let mut mismatch_count = 0_usize;
            let mut first_mismatch = None;
            let mut max_abs_diff = 0.0_f32;
            for (index, (&left, &right)) in expected.iter().zip(&actual).enumerate() {
                if left != right {
                    mismatch_count += 1;
                    first_mismatch.get_or_insert((index, left, right));
                    max_abs_diff = max_abs_diff.max((left - right).abs());
                }
            }
            panic!(
                "{label}: mismatch_count={mismatch_count} first={first_mismatch:?} max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_position_keyed_tree_matches_linear_dflash2() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::{dflash2::DFlash2DraftModel, Qwen35Model};
        use ironmlx_lm::{core::loader::Loader, core::tokenizer::Tokenizer};

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        for (label, sampler, position_keyed_sampling) in [
            ("greedy", Sampler::greedy(), false),
            (
                "position-keyed",
                Sampler::greedy()
                    .with_temperature(0.7)
                    .with_top_p(0.9)
                    .with_seed(20_260_928),
                true,
            ),
        ] {
            let request = GenerateRequest {
                priority: Default::default(),
                prompt_ids: vec![151_644, 872, 198, 3_838],
                max_new_tokens: 64,
                sampler,
                stop_token_ids: Vec::new(),
                prefill_chunk_size: 0,
                decode_cadence_mid_chunk_cap: 1,
                kv_cache_turboquant_bits: None,
                pixel_values: None,
                image_grid_thw: None,
                image_spatial_merge_size: 2,
                image_token_id: 248_056,
                constraint: None,
            };
            let mut linear = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request.clone(),
                4,
                DFlash2P2Options {
                    tree_max_nodes: 0,
                    position_keyed_sampling,
                },
            )
            .expect("linear stream");
            let mut tree = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request,
                4,
                DFlash2P2Options {
                    tree_max_nodes: DFlash2DraftTree::MAX_NODES,
                    position_keyed_sampling,
                },
            )
            .expect("tree stream");
            for step in 0..64 {
                let expected = linear
                    .next_token()
                    .expect("linear token")
                    .map(|event| (event.token, event.finish_reason));
                let actual = tree
                    .next_token()
                    .expect("tree token")
                    .map(|event| (event.token, event.finish_reason));
                assert_eq!(actual, expected, "{label} tree divergence at step {step}");
            }
        }
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_disk_restored_prefix_matches_memory_hit() {
        use ironmlx_lm::models::{dflash2::DFlash2DraftModel, Qwen35Model};
        use ironmlx_lm::{core::loader::Loader, core::tokenizer::Tokenizer};

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        super::moe_tests::assert_disk_restored_prefix_matches_memory_hit(
            &target, &draft, &tokenizer,
        );
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and block-16-capable DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_b32_q16_linear_matches_ordinary_generation() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::{dflash2::DFlash2DraftModel, Qwen35Model};
        use ironmlx_lm::{core::loader::Loader, core::tokenizer::Tokenizer};

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        assert!(
            draft.config().dflash_config.block_size >= 16,
            "Q16 qualification requires a checkpoint block size of at least 16"
        );

        let request = |sampler| GenerateRequest {
            priority: Default::default(),
            prompt_ids: vec![151_644, 872, 198, 3_838],
            max_new_tokens: 64,
            sampler,
            stop_token_ids: Vec::new(),
            prefill_chunk_size: 0,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: 248_056,
            constraint: None,
        };
        {
            let mut ordinary = crate::core::generate::GenerationStream::new_text_only(
                &target,
                &tokenizer,
                request(Sampler::greedy()),
            )
            .expect("ordinary stream");
            let mut dflash = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request(Sampler::greedy()),
                16,
                DFlash2P2Options {
                    tree_max_nodes: 0,
                    position_keyed_sampling: false,
                },
            )
            .expect("Q16 DFlash2 stream");
            for step in 0..64 {
                let expected = ordinary
                    .next_token()
                    .expect("ordinary token")
                    .map(|event| (event.token, event.finish_reason));
                let actual = dflash
                    .next_token()
                    .expect("Q16 DFlash2 token")
                    .map(|event| (event.token, event.finish_reason));
                assert_eq!(actual, expected, "greedy Q16 divergence at step {step}");
            }
            let metrics = dflash.metrics();
            assert_eq!(metrics.block_size, 16);
            assert_eq!(metrics.generated_tokens, 64);
            assert!(metrics.windows > 0, "greedy executed no draft windows");
            assert!(
                metrics.drafted_tokens >= 15,
                "greedy did not execute an initial fifteen-token Q16 draft"
            );
        }

        let sampled = Sampler::greedy()
            .with_temperature(0.7)
            .with_top_p(0.9)
            .with_seed(20_260_928);
        {
            // Position-keyed sampling is a DFlash2 opt-in rather than the
            // ordinary stream's stateful sampling contract. Use Q8 as the
            // width-independent oracle for the same absolute positions.
            let mut q8 = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request(sampled),
                8,
                DFlash2P2Options {
                    tree_max_nodes: 0,
                    position_keyed_sampling: true,
                },
            )
            .expect("Q8 position-keyed DFlash2 stream");
            let mut q16 = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request(sampled),
                16,
                DFlash2P2Options {
                    tree_max_nodes: 0,
                    position_keyed_sampling: true,
                },
            )
            .expect("Q16 position-keyed DFlash2 stream");
            for step in 0..64 {
                let expected = q8
                    .next_token()
                    .expect("Q8 position-keyed token")
                    .map(|event| (event.token, event.finish_reason));
                let actual = q16
                    .next_token()
                    .expect("Q16 position-keyed token")
                    .map(|event| (event.token, event.finish_reason));
                assert_eq!(
                    actual, expected,
                    "position-keyed Q8/Q16 divergence at step {step}"
                );
            }
            let metrics = q16.metrics();
            assert!(
                metrics.drafted_tokens >= 15,
                "position-keyed sampling did not execute an initial fifteen-token Q16 draft"
            );
        }

        let mut stateful = DFlash2TextGenerationStream::new_text_only_with_options(
            &target,
            &draft,
            &tokenizer,
            request(sampled),
            16,
            DFlash2P2Options::default(),
        )
        .expect("Q16 stateful-exact DFlash2 stream");
        for _ in 0..64 {
            stateful
                .next_token()
                .expect("Q16 stateful-exact token")
                .expect("Q16 stateful-exact stream ended early");
        }
        let metrics = stateful.metrics();
        assert_eq!(metrics.generated_tokens, 64);
        assert!(metrics.exact_sampling_windows > 0);
        assert!(
            metrics.drafted_tokens >= 15,
            "stateful exact sampling did not execute an initial fifteen-token Q16 draft"
        );
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_batched_prefill_matches_scheduler_b1_exactly() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::dflash2::DFlash2DraftModel;
        use ironmlx_lm::models::Qwen35Model;
        use {ironmlx_lm::core::loader::Loader, ironmlx_lm::core::tokenizer::Tokenizer};

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        let request = |prompt_ids: Vec<u32>| GenerateRequest {
            priority: Default::default(),
            prompt_ids,
            max_new_tokens: 256,
            sampler: Sampler::greedy(),
            stop_token_ids: Vec::new(),
            prefill_chunk_size: 0,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: 248_056,
            constraint: None,
        };
        let requests = vec![
            request(vec![151_644, 872, 198, 3_838]),
            request(vec![151_644, 872, 198, 10_264]),
        ];
        let mut references = requests
            .iter()
            .cloned()
            .map(|request| {
                DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
                    &target,
                    &draft,
                    &tokenizer,
                    request,
                    DFlash2ExecutionOptions {
                        block_size: 4,
                        p2: DFlash2P2Options::default(),
                    },
                    None,
                    &|| false,
                )
                .expect("B1 DFlash2 prefill")
            })
            .collect::<Vec<_>>();
        let mut batched =
            DFlash2TextGenerationStream::new_scheduler_bn_text_only_with_cancellation(
                &target,
                &draft,
                &tokenizer,
                requests,
                4,
                DFlash2P2Options::default(),
                &|_| false,
            )
            .expect("batched DFlash2 prefill");
        eprintln!(
            "dflash2_prefill_timing b1_row_us={:?} batched_us={}",
            references
                .iter()
                .map(|stream| stream.prefill_us)
                .collect::<Vec<_>>(),
            batched[0].prefill_us
        );

        for row in 0..2 {
            assert_eq!(
                references[row].history, batched[row].history,
                "row {row} history"
            );
            assert_array_exact(
                &format!("row {row} retained target context"),
                &references[row].pending_context_hidden,
                &batched[row].pending_context_hidden,
            );
        }
        for step in 0..256 {
            for row in 0..2 {
                let expected = references[row]
                    .next_token()
                    .expect("B1 token")
                    .map(|event| (event.token, event.finish_reason));
                let actual = batched[row]
                    .next_token()
                    .expect("batched-prefill token")
                    .map(|event| (event.token, event.finish_reason));
                assert_eq!(expected, actual, "row {row} step {step}");
            }
        }
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_dflash2_b4_windows_are_row_exact_and_greedy_matches_scheduler_b1() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::dflash2::DFlash2DraftModel;
        use ironmlx_lm::models::Qwen35Model;
        use {
            ironmlx_lm::core::chat_template::Message, ironmlx_lm::core::loader::Loader,
            ironmlx_lm::core::tokenizer::Tokenizer,
        };

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        let prompt = tokenizer
            .apply_chat_template(
                &[Message {
                    role: "user".to_owned(),
                    content: "Use Rust language to write a function for computing the nth Fibonacci number. Explain overflow handling and include tests for n = 0, 1, 10, and 93."
                        .to_owned(),
                }],
                true,
                Some(&serde_json::json!({"enable_thinking": false})),
            )
            .expect("render benchmark chat prompt");
        let prompt_ids = tokenizer
            .encode(&prompt, false)
            .expect("encode benchmark chat prompt");
        eprintln!("dflash2_b4_exact_prompt_tokens={}", prompt_ids.len());
        for (case, max_new_tokens, sampler) in [
            ("greedy", 64, Sampler::greedy()),
            (
                "sampled",
                256,
                Sampler::greedy()
                    .with_temperature(0.7)
                    .with_top_p(0.9)
                    .with_seed(20_260_824),
            ),
        ] {
            let request = GenerateRequest {
                priority: Default::default(),
                prompt_ids: prompt_ids.clone(),
                max_new_tokens,
                sampler,
                stop_token_ids: tokenizer.eos_token_ids().to_vec(),
                prefill_chunk_size: 0,
                decode_cadence_mid_chunk_cap: 1,
                kv_cache_turboquant_bits: None,
                pixel_values: None,
                image_grid_thw: None,
                image_spatial_merge_size: 2,
                image_token_id: 248_056,
                constraint: None,
            };
            let mut reference =
                DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
                    &target,
                    &draft,
                    &tokenizer,
                    request.clone(),
                    DFlash2ExecutionOptions {
                        block_size: 3,
                        p2: DFlash2P2Options::default(),
                    },
                    None,
                    &|| false,
                )
                .expect("B1 DFlash2 stream");
            let mut batched =
                DFlash2TextGenerationStream::new_scheduler_bn_text_only_with_cancellation(
                    &target,
                    &draft,
                    &tokenizer,
                    vec![request; 4],
                    3,
                    DFlash2P2Options::default(),
                    &|_| false,
                )
                .expect("B4 DFlash2 streams");
            let mut tensor_cache: Option<DFlash2TensorBatchCache> = None;

            for (row, stream) in batched.iter().enumerate() {
                assert_array_exact(
                    &format!("{case} B4 row {row} prefill context"),
                    &reference.pending_context_hidden,
                    &stream.pending_context_hidden,
                );
            }

            for step in 0..max_new_tokens {
                let expected = reference
                    .next_token()
                    .expect("B1 token")
                    .map(|event| (event.token, event.finish_reason));
                let mut first_b4 = None;
                for (row, stream) in batched.iter_mut().enumerate() {
                    let actual = stream
                        .next_token_deferred()
                        .expect("B4 token")
                        .map(|event| (event.token, event.finish_reason));
                    if case == "greedy" {
                        assert_eq!(expected, actual, "{case} row {row} step {step}");
                    }
                    if let Some(first_b4) = first_b4.as_ref() {
                        assert_eq!(first_b4, &actual, "{case} row {row} step {step}");
                    } else {
                        first_b4 = Some(actual);
                    }
                }
                let should_fill = if case == "greedy" {
                    expected
                        .as_ref()
                        .is_some_and(|(_, finish_reason)| finish_reason.is_none())
                } else {
                    first_b4.as_ref().is_some_and(|actual| {
                        actual
                            .as_ref()
                            .is_some_and(|(_, finish_reason)| finish_reason.is_none())
                    })
                };
                if should_fill {
                    let keys = batched
                        .iter()
                        .map(|stream| stream.tensor_batch_key().expect("batch key"))
                        .collect::<Vec<_>>();
                    if keys.iter().all(Option::is_some) {
                        assert!(keys.iter().all(|key| *key == keys[0]));
                        let mut rows = batched.iter_mut().collect::<Vec<_>>();
                        if keys[0].is_some_and(DFlash2TensorBatchKey::is_ordinary_decode) {
                            if let Some(cache) = tensor_cache.take() {
                                cache
                                    .scatter_to_rows(&mut rows)
                                    .expect("scatter B4 cache for Q1 control window");
                            }
                            for stream in rows {
                                stream
                                    .fill_deferred_window_b1()
                                    .expect("B1 ordinary control window");
                            }
                        } else {
                            tensor_cache = DFlash2TextGenerationStream::fill_deferred_window_bn(
                                &mut rows,
                                tensor_cache.take(),
                            )
                            .expect("B4 tensor window");
                        }
                    }
                    for row in 1..batched.len() {
                        assert_array_exact(
                            &format!("{case} B4 row {row} step {step} row-exact context"),
                            &batched[0].pending_context_hidden,
                            &batched[row].pending_context_hidden,
                        );
                    }
                    for (row, stream) in batched.iter().enumerate() {
                        if case == "greedy"
                            && reference.pending_context_hidden.shape()
                                == stream.pending_context_hidden.shape()
                        {
                            assert_array_exact(
                                &format!("{case} B4 row {row} step {step} aligned context"),
                                &reference.pending_context_hidden,
                                &stream.pending_context_hidden,
                            );
                        }
                        if stream.draft_policy.should_maintain_mtp_cache() {
                            let processed = stream
                                .draft_cache
                                .position_signature()
                                .expect("B4 draft position")
                                .0;
                            let pending = stream.pending_context_hidden.shape().as_slice()[1];
                            assert_eq!(
                                processed + pending,
                                i32::try_from(stream.history.len() - 1)
                                    .expect("B4 history position"),
                                "{case} B4 row {row} step {step} resumable draft position"
                            );
                        }
                    }
                }
            }
        }
    }

    fn test_prefix_artifact(
        token_ids: &[u32],
        fingerprint: &str,
        payload_bytes: usize,
        generation: u64,
    ) -> DFlash2PrefixArtifact {
        let hidden = Array::zeros((1_i32, 1_i32, 2_i32), mlx::Dtype::Float32).expect("hidden");
        DFlash2PrefixArtifact {
            id: generation,
            token_ids: token_ids.to_vec(),
            fingerprint: fingerprint.to_owned(),
            role: DFlash2PrefixRole::Boundary,
            layers: Vec::new(),
            kv: Vec::new(),
            window: Vec::new(),
            context: vec![DFlash2ContextRef {
                chunk: Rc::new(DFlash2ContextChunk {
                    hidden: hidden.clone(),
                    tokens: 1,
                    bytes: 0,
                }),
                start: 0,
                stop: 1,
            }],
            last_hidden: hidden,
            cached_len: i32::try_from(token_ids.len()).expect("cached len"),
            own_bytes: payload_bytes,
            generation,
        }
    }

    /// One full-attention layer whose K/V buffer is allocated `step` positions
    /// at a time, like a request's buffer sized for its whole output.
    fn test_dense_target_cache(step: i32) -> Vec<LayerCache> {
        vec![LayerCache::Full(
            ironmlx_lm::core::cache::kv_cache::KVCache::new(
                1,
                2,
                4,
                4,
                mlx::Dtype::Float32,
                1 << 20,
            )
            .with_step(step),
        )]
    }

    /// Append positions `start..stop`; position `p` holds the value `p`.
    fn append_test_positions(target_cache: &mut [LayerCache], start: i32, stop: i32) {
        let LayerCache::Full(kv) = &mut target_cache[0] else {
            panic!("dense layer");
        };
        let mut data = Vec::new();
        for _head in 0..2 {
            for position in start..stop {
                data.extend([position as f32; 4]);
            }
        }
        let update: Array = (data.as_slice(), (1_i32, 2_i32, stop - start, 4_i32))
            .try_into()
            .expect("update");
        let (keys, values) = kv
            .update_and_fetch(&update, &update, &[stop - start])
            .expect("append");
        mlx::transforms::eval(&[&keys, &values]).expect("eval append");
    }

    /// Context positions a test artifact retains.
    const TEST_CONTEXT_LIMIT: i32 = 24;

    /// Save `target_cache` at `token_ids`; context position `p` holds `p`.
    fn save_test_tokens(
        cache: &mut DFlash2PrefixCache,
        target_cache: &[LayerCache],
        token_ids: &[u32],
        parent: Option<u64>,
        role: DFlash2PrefixRole,
        shortfall: &dyn Fn(usize) -> usize,
    ) -> Option<u64> {
        let len = i32::try_from(token_ids.len()).expect("len");
        let tail: Vec<f32> = ((len - TEST_CONTEXT_LIMIT).max(0)..len)
            .flat_map(|position| [position as f32; 2])
            .collect();
        let context: Array = (
            tail.as_slice(),
            (1_i32, i32::try_from(tail.len() / 2).expect("tail"), 2_i32),
        )
            .try_into()
            .expect("context");
        let hidden = Array::zeros((1_i32, 1_i32, 2_i32), mlx::Dtype::Float32).expect("hidden");
        cache
            .insert(
                DFlash2PrefixSave {
                    token_ids,
                    fingerprint: &|_| "runtime".to_owned(),
                    role,
                    target_cache,
                    context_hidden: &context,
                    last_hidden: &hidden,
                    parent,
                },
                shortfall,
            )
            .expect("save")
    }

    /// Save a boundary at tokens `0..len`.
    fn save_test_prefix(
        cache: &mut DFlash2PrefixCache,
        target_cache: &[LayerCache],
        len: u32,
        parent: Option<u64>,
    ) -> Option<u64> {
        let token_ids: Vec<u32> = (0..len).collect();
        save_test_tokens(
            cache,
            target_cache,
            &token_ids,
            parent,
            DFlash2PrefixRole::Boundary,
            &|_| 0,
        )
    }

    /// A cache whose boundaries are also written to a store in a new
    /// temporary directory.
    fn test_disk_cache(name: &str) -> (DFlash2PrefixCache, std::path::PathBuf) {
        use crate::core::dflash2_prefix_store::{tests as store_tests, DFlash2DiskStore};
        let dir = store_tests::temp_root(name);
        let store =
            DFlash2DiskStore::open(&dir, &store_tests::test_identity(), None).expect("store");
        let writer = DFlash2PrefixWriter::spawn(store).expect("writer");
        let cache = DFlash2PrefixCache::new(1 << 30)
            .expect("cache")
            .with_disk(Some(writer));
        (cache, dir)
    }

    fn flush_disk(cache: &DFlash2PrefixCache) {
        cache.disk.as_ref().expect("disk").flush();
    }

    /// Restore the stored artifact for tokens `0..len` into a fresh cache;
    /// returns the first head's key value at every position and the context.
    fn restored_from_test_disk(
        cache: &mut DFlash2PrefixCache,
        len: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let prompt: Vec<u32> = (0..len).collect();
        let stored = cache
            .disk_candidate(&prompt, &|_| "runtime".to_owned(), 0)
            .ok_or_else(|| anyhow!("nothing stored"))?;
        let mut target_cache = test_dense_target_cache(256);
        let restored = cache.restore_from_disk(&stored, &mut target_cache, None, &|_| 0)?;
        let (entry, cached_len) = prefix_entry_for_row(&target_cache, 0)?.expect("restored");
        assert_eq!(cached_len, restored.cached_len);
        let PrefixLayerPayload::FullDense { k, .. } = &entry.main_layers[0] else {
            panic!("dense layer");
        };
        let positions = k
            .to_vec::<f32>()?
            .chunks(4)
            .take(usize::try_from(cached_len)?)
            .map(|position| position[0])
            .collect();
        let context = restored
            .context_tail
            .to_vec::<f32>()?
            .chunks(2)
            .map(|position| position[0])
            .collect();
        Ok((positions, context))
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_restores_from_disk_after_memory_eviction() {
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-restore");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 40);
        let first = save_test_prefix(&mut cache, &target_cache, 40, None);
        append_test_positions(&mut target_cache, 40, 50);
        save_test_prefix(&mut cache, &target_cache, 50, first).expect("saved");
        flush_disk(&cache);
        cache.shrink_to(0);
        assert!(cache.entries.is_empty());

        let (positions, context) = restored_from_test_disk(&mut cache, 50).expect("restore");
        assert_eq!(positions, test_positions(50));
        assert_eq!(context, test_context(50));
        let snapshot = cache.disk_snapshot().expect("disk");
        assert_eq!((snapshot.entries, snapshot.saves, snapshot.hits), (2, 2, 1));
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_uses_the_disk_only_for_a_longer_prefix() {
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-longer");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 50);
        save_test_prefix(&mut cache, &target_cache, 50, None).expect("saved");
        flush_disk(&cache);
        let prompt: Vec<u32> = (0..60).collect();
        let key = |_: usize| "runtime".to_owned();
        assert!(cache.disk_candidate(&prompt, &key, 50).is_none());
        assert_eq!(
            cache
                .disk_candidate(&prompt, &key, 40)
                .map(|stored| stored.cached_len),
            Some(50)
        );
        assert!(cache
            .disk_candidate(&prompt, &|_| "other".to_owned(), 0)
            .is_none());
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_writes_only_boundary_artifacts_to_disk() {
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-roles");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 20);
        let boundary = save_test_prefix(&mut cache, &target_cache, 20, None);
        append_test_positions(&mut target_cache, 20, 30);
        let tokens: Vec<u32> = (0..30).collect();
        save_test_tokens(
            &mut cache,
            &target_cache,
            &tokens,
            boundary,
            DFlash2PrefixRole::Prompt { reusable_len: 20 },
            &|_| 0,
        )
        .expect("saved");
        flush_disk(&cache);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.disk_snapshot().expect("disk").entries, 1);
        let stored = cache
            .disk_candidate(&tokens, &|_| "runtime".to_owned(), 0)
            .expect("boundary");
        assert_eq!(stored.cached_len, 20);
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_writes_only_new_positions_after_a_fold() {
        use crate::core::dflash2_prefix_store::tests::file_names;
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-fold");
        let mut target_cache = test_dense_target_cache(256);
        let mut parent = None;
        let saves = DFlash2PrefixCache::MAX_KV_SEGMENTS as u32 + 4;
        for turn in 1..=saves {
            let len = turn * 10;
            append_test_positions(&mut target_cache, len as i32 - 10, len as i32);
            parent = save_test_prefix(&mut cache, &target_cache, len, parent);
            flush_disk(&cache);
        }
        // The cache folded its chain; the store kept one file per save.
        assert!(test_artifact(&cache, parent.expect("saved")).kv.len() < saves as usize);
        let root = cache.disk.as_ref().expect("disk").store().root().to_owned();
        assert_eq!(file_names(&root.join("segments")).len(), saves as usize);
        cache.shrink_to(0);
        let (positions, context) =
            restored_from_test_disk(&mut cache, saves * 10).expect("restore");
        assert_eq!(positions, test_positions(saves as i32 * 10));
        assert_eq!(context, test_context(saves as i32 * 10));
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_saves_to_disk_when_memory_refuses_the_artifact() {
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-no-memory");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 40);
        save_test_prefix(&mut cache, &target_cache, 40, None).expect("saved");
        flush_disk(&cache);
        cache.shrink_to(0);
        append_test_positions(&mut target_cache, 40, 50);
        let tokens: Vec<u32> = (0..50).collect();
        // The whole prefix does not fit in memory; the ten new positions do.
        let saved = save_test_tokens(
            &mut cache,
            &target_cache,
            &tokens,
            None,
            DFlash2PrefixRole::Boundary,
            &|bytes| if bytes > 1500 { bytes } else { 0 },
        );
        assert_eq!(saved, None);
        assert!(cache.entries.is_empty());
        flush_disk(&cache);
        let (positions, context) = restored_from_test_disk(&mut cache, 50).expect("restore");
        assert_eq!(positions, test_positions(50));
        assert_eq!(context, test_context(50));
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefix_cache_falls_back_to_cold_prefill_on_a_bad_disk_entry() {
        use crate::core::dflash2_prefix_store::tests::file_names;
        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-bad");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 40);
        save_test_prefix(&mut cache, &target_cache, 40, None).expect("saved");
        flush_disk(&cache);
        cache.shrink_to(0);
        let segments = cache
            .disk
            .as_ref()
            .expect("disk")
            .store()
            .root()
            .join("segments");
        for name in file_names(&segments) {
            std::fs::remove_file(segments.join(name)).expect("remove");
        }
        assert!(restored_from_test_disk(&mut cache, 40).is_err());
        let prompt: Vec<u32> = (0..40).collect();
        assert!(cache
            .disk_candidate(&prompt, &|_| "runtime".to_owned(), 0)
            .is_none());
        assert_eq!(cache.disk_snapshot().expect("disk").invalid, 1);
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    fn test_artifact(cache: &DFlash2PrefixCache, id: u64) -> &DFlash2PrefixArtifact {
        cache
            .entries
            .iter()
            .find(|entry| entry.id == id)
            .expect("artifact")
    }

    /// The position every restored context row holds.
    fn restored_test_context(cache: &DFlash2PrefixCache, id: u64) -> Vec<f32> {
        let tail = test_artifact(cache, id).context_tail().expect("context");
        let values = tail.to_vec::<f32>().expect("context values");
        values.chunks(2).map(|position| position[0]).collect()
    }

    fn test_context(len: i32) -> Vec<f32> {
        ((len - TEST_CONTEXT_LIMIT).max(0)..len)
            .map(|position| position as f32)
            .collect()
    }

    /// The first head's key value at every restored position.
    fn restored_test_positions(cache: &DFlash2PrefixCache, id: u64) -> Vec<f32> {
        let artifact = test_artifact(cache, id);
        let mut target_cache = test_dense_target_cache(256);
        artifact.restore_into(&mut target_cache).expect("restore");
        let (entry, cached_len) = prefix_entry_for_row(&target_cache, 0)
            .expect("entry")
            .expect("restored state");
        assert_eq!(cached_len, artifact.cached_len);
        let PrefixLayerPayload::FullDense { k, .. } = &entry.main_layers[0] else {
            panic!("dense layer");
        };
        let values = k.to_vec::<f32>().expect("keys");
        values
            .chunks(4)
            .take(usize::try_from(cached_len).expect("len"))
            .map(|position| position[0])
            .collect()
    }

    fn test_positions(len: i32) -> Vec<f32> {
        (0..len).map(|position| position as f32).collect()
    }

    fn fixed_json_constraint() -> ConstraintSession {
        let tokenizer =
            ironmlx_lm::test_support::byte_level_constraint_tokenizer().expect("byte tokenizer");
        let plan = tokenizer
            .compile_json_output(&serde_json::json!({
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "const": "done"}
                },
                "required": ["answer"],
                "additionalProperties": false
            }))
            .expect("compile JSON constraint");
        plan.start_session().expect("start constraint")
    }

    /// A prompt whose output budget was cut to the room left fills the
    /// model's context exactly; its cache still has to be accepted.
    #[test]
    fn a_full_context_leaves_room_for_the_last_verify_window() {
        use ironmlx_lm::models::dflash2::cache_capacity_fits;
        const POSITIONS: u32 = 1_048_576;
        for (block_size, tree_max_nodes) in [(8, 0), (8, 15), (2, 0)] {
            let cap = |prompt| {
                i32::try_from(dflash2_target_cache_tokens(
                    prompt,
                    150,
                    block_size,
                    tree_max_nodes,
                ))
                .unwrap()
            };
            assert!(cache_capacity_fits(
                cap(POSITIONS as usize - 150),
                POSITIONS
            ));
            assert!(!cache_capacity_fits(cap(POSITIONS as usize), POSITIONS));
        }
        assert!(!cache_capacity_fits(0, POSITIONS));
    }

    #[test]
    fn target_cache_holds_a_full_verify_window_at_the_output_tail() {
        // The fixed-256 preflight failure: code-1 (62 prompt tokens) with a
        // logical-only capacity of 318 needed offset 305 + a 16-position tree
        // window = 321.
        assert!(305 + dflash2_verify_scratch_tokens(8, 15) > 62 + 256);
        for (block_size, tree_max_nodes) in [(8, 15), (8, 0), (4, 15), (16, 0), (16, 15), (2, 3)] {
            let width = dflash2_verify_scratch_tokens(block_size, tree_max_nodes);
            assert_eq!(width, block_size.max(tree_max_nodes + 1));
            for prompt_tokens in [1, 4, 62, 4096] {
                for max_new_tokens in [1, 2, 9, 256, 4000] {
                    let cap = dflash2_target_cache_tokens(
                        prompt_tokens,
                        max_new_tokens,
                        block_size,
                        tree_max_nodes,
                    );
                    assert!(cap >= prompt_tokens + max_new_tokens);
                    // A window runs only while output remains: the current
                    // token is uncommitted, so the committed offset is at most
                    // prompt + max_new - 1 before its temporary writes.
                    let last_offset = prompt_tokens + max_new_tokens - 1;
                    assert!(
                        last_offset + width <= cap,
                        "block {block_size} tree {tree_max_nodes} prompt {prompt_tokens} max_new {max_new_tokens}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_tensor_batch_reaches_output_tail_and_matches_b1() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::{dflash2::DFlash2DraftModel, Qwen35Model};
        use ironmlx_lm::{core::loader::Loader, core::tokenizer::Tokenizer};

        ironmlx_core::m5_profile::install(ironmlx_core::m5_profile::M5ProfileMode::Auto, true);
        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut loader =
            Loader::open(std::path::Path::new(&target_dir)).expect("target checkpoint");
        let tokenizer = Tokenizer::from_loader(&loader).expect("tokenizer");
        let target = Qwen35Model::from_loader_dflash2(&mut loader).expect("target model");
        let draft_loader =
            Loader::open_dflash2(std::path::Path::new(&draft_dir)).expect("draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("quantized draft model");
        let block_size = 8;
        let max_new_tokens = 256;
        // Exceed the 256-position allocation floor and prohibit early EOS.
        // Tree execution is explicitly off: this test must exercise tensor batches.
        let request = GenerateRequest {
            priority: Default::default(),
            prompt_ids: vec![151_644, 872, 198, 3_838],
            max_new_tokens,
            sampler: Sampler::greedy(),
            stop_token_ids: Vec::new(),
            prefill_chunk_size: 0,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: 248_056,
            constraint: None,
        };
        let expected_cap = i32::try_from(request.prompt_ids.len() + max_new_tokens + block_size)
            .expect("small test capacity");
        let mut reference =
            DFlash2TextGenerationStream::new_scheduler_b1_text_only_with_cancellation(
                &target,
                &draft,
                &tokenizer,
                request.clone(),
                DFlash2ExecutionOptions {
                    block_size,
                    p2: DFlash2P2Options::default(),
                },
                None,
                &|| false,
            )
            .expect("B1 reference");
        let mut batched =
            DFlash2TextGenerationStream::new_scheduler_bn_text_only_with_cancellation(
                &target,
                &draft,
                &tokenizer,
                vec![request; 4],
                block_size,
                DFlash2P2Options::default(),
                &|_| false,
            )
            .expect("B4 prefill");
        for row in &batched {
            assert_eq!(row.target_cache_cap, expected_cap);
            assert_eq!(row.current_draft_budget(), block_size - 1);
        }
        let mut cache: Option<DFlash2TensorBatchCache> = None;
        let mut tensor_windows = 0;
        let mut tail_tensor_windows = 0;
        for step in 0..max_new_tokens {
            let event = reference
                .next_token()
                .expect("B1 decode")
                .expect("B1 token");
            let expected = (event.token, event.finish_reason);
            assert_eq!(expected.1, (step + 1 == max_new_tokens).then_some("length"));
            for (row, stream) in batched.iter_mut().enumerate() {
                let event = stream
                    .next_token_deferred()
                    .expect("B4 decode")
                    .expect("B4 token");
                assert_eq!(
                    (event.token, event.finish_reason),
                    expected,
                    "row {row}, token {step}"
                );
            }
            if step + 1 == max_new_tokens {
                break;
            }
            let keys = batched
                .iter()
                .map(|row| row.tensor_batch_key().expect("batch key"))
                .collect::<Vec<_>>();
            if keys.iter().all(Option::is_none) {
                continue;
            }
            assert!(keys.iter().all(|key| *key == keys[0]));
            let key = keys[0].expect("all rows ready together");
            assert!(!key.is_ordinary_decode());
            assert!(
                key.supports_batch_width(4),
                "tail shape must support B4: {key:?}"
            );
            let mut rows = batched.iter_mut().collect::<Vec<_>>();
            cache = DFlash2TextGenerationStream::fill_deferred_window_bn(&mut rows, cache)
                .expect("B4 tensor window through the output tail");
            tensor_windows += 1;
            if max_new_tokens - (step + 1) <= block_size {
                tail_tensor_windows += 1;
            }
            let cache = cache
                .as_ref()
                .expect("identical rows retain the tensor cache");
            let mut full_layers = 0;
            for layer in &cache.target {
                if let LayerCache::Full(kv) = layer {
                    full_layers += 1;
                    assert_eq!(kv.cap(), expected_cap, "persistent tensor cache scratch");
                }
            }
            assert!(
                full_layers > 0,
                "must inspect the actual full-attention cache"
            );
        }
        assert!(tensor_windows > 0);
        assert!(
            tail_tensor_windows > 0,
            "must exercise tensor batching near the limit"
        );
        assert!(reference.next_token().expect("B1 exhausted").is_none());
        for row in &mut batched {
            assert!(row.next_token_deferred().expect("B4 exhausted").is_none());
            assert_eq!(row.metrics().generated_tokens, max_new_tokens);
            assert_eq!(row.metrics().tree_windows, 0);
        }
        eprintln!("tensor_tail: rows=4 tokens={max_new_tokens} cap={expected_cap} windows={tensor_windows} tail_windows={tail_tensor_windows}; all rows match B1 and end with length");
    }

    #[test]
    #[ignore = "loads the full local Qwen3.8 target and DFlash2 draft checkpoints"]
    #[serial(mlx_metal)]
    fn qwen38_tree_window_reaches_max_new_tokens_and_matches_linear() {
        use ironmlx_core::sampler::Sampler;
        use ironmlx_lm::models::{dflash2::DFlash2DraftModel, Qwen35Model};
        use ironmlx_lm::{core::loader::Loader, core::tokenizer::Tokenizer};

        // The serving path: the M5 profile (flat tf-v1 tree of 15 nodes,
        // fixed draft budget), installed before loading as `serve` does.
        ironmlx_core::m5_profile::install(ironmlx_core::m5_profile::M5ProfileMode::Auto, true);
        assert!(
            ironmlx_lm::models::dflash2::experimental_tree_profile(),
            "the M5 tf-v1 tree profile must be active for this test"
        );

        let target_dir = std::env::var("QWEN38_MODEL").expect("QWEN38_MODEL not set");
        let draft_dir = std::env::var("DFLASH2_MODEL").expect("DFLASH2_MODEL not set");
        let mut target_loader = Loader::open(std::path::Path::new(&target_dir))
            .expect("open Qwen3.8 target checkpoint");
        let tokenizer = Tokenizer::from_loader(&target_loader).expect("load tokenizer");
        let target =
            Qwen35Model::from_loader_dflash2(&mut target_loader).expect("load DFlash2 target");
        let draft_loader = Loader::open_dflash2(std::path::Path::new(&draft_dir))
            .expect("open DFlash2 draft checkpoint");
        let draft = DFlash2DraftModel::from_loader(&draft_loader, target.config(), Some(4))
            .expect("load runtime-quantized DFlash2 draft");
        // prompt + max_new = 260 exceeds the GPU capacity floor, so a
        // logical-only capacity is too small for the last tree windows; no
        // stop tokens, so every stream must end at the output limit.
        let max_new_tokens = 256;
        let request = GenerateRequest {
            priority: Default::default(),
            prompt_ids: vec![151_644, 872, 198, 3_838],
            max_new_tokens,
            sampler: Sampler::greedy(),
            stop_token_ids: Vec::new(),
            prefill_chunk_size: 0,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: 248_056,
            constraint: None,
        };
        let run = |tree_max_nodes: usize| {
            let mut stream = DFlash2TextGenerationStream::new_text_only_with_options(
                &target,
                &draft,
                &tokenizer,
                request.clone(),
                8,
                DFlash2P2Options {
                    tree_max_nodes,
                    position_keyed_sampling: false,
                },
            )
            .expect("DFlash2 stream");
            let mut events = Vec::new();
            while let Some(event) = stream
                .next_token()
                .unwrap_or_else(|error| panic!("tree {tree_max_nodes}: {error:#}"))
            {
                let done = event.finish_reason.is_some();
                events.push((event.token, event.finish_reason));
                if done {
                    break;
                }
            }
            (events, stream.metrics())
        };
        let (tree, tree_metrics) = run(DFlash2DraftTree::MAX_NODES);
        let (linear, _) = run(0);
        assert_eq!(tree.len(), max_new_tokens);
        assert_eq!(tree.last().unwrap().1, Some("length"));
        assert!(tree_metrics.tree_windows > 0, "tree windows did not run");
        assert!(
            tree_metrics.rollback_count > 0,
            "no rejected draft was rolled back"
        );
        assert_eq!(tree, linear, "tree output diverged from linear decoding");
    }

    /// An image prompt's chunk absorbs a short final text tail. At a chat
    /// turn boundary that tail is the generation suffix: the chunk ends at
    /// the boundary like a text prompt's, so the state there is saved and the
    /// next turn restores it.
    #[test]
    fn image_prompt_chunk_ends_at_the_turn_boundary() {
        const PAD: u32 = 42;
        let prompt = |text: usize| {
            let mut ids = vec![1_u32; 10];
            ids.extend([PAD; 8]);
            ids.extend(vec![2_u32; text]);
            ids.extend([7, 8]);
            ids
        };
        let chunk = |ids: &[u32], position, size, boundary, image| {
            dflash2_next_prefill_chunk_len(
                ids,
                position,
                size,
                DFlash2PrefillExecution::SchedulerB1,
                boundary,
                image,
                false,
            )
        };
        let ids = prompt(30);
        for image in [None, Some(PAD as i32)] {
            assert_eq!(chunk(&ids, 0, 2048, Some(48), image), 48, "{image:?}");
            assert_eq!(chunk(&ids, 48, 2048, Some(48), image), 2, "{image:?}");
        }
        // A chunk boundary a few tokens before the end: the tail is absorbed
        // up to the turn boundary, to the end without one.
        assert_eq!(chunk(&ids, 0, 40, Some(48), Some(PAD as i32)), 48);
        assert_eq!(chunk(&ids, 0, 40, None, Some(PAD as i32)), 50);
        // A pad run is still kept whole.
        let ids = prompt(200);
        assert_eq!(chunk(&ids, 0, 14, Some(218), Some(PAD as i32)), 18);
        assert_eq!(chunk(&ids, 0, 14, Some(218), None), 14);
    }

    #[test]
    fn cancellation_guard_is_fail_closed_only_when_signalled() {
        assert!(ensure_dflash2_request_not_cancelled(None).is_ok());
        assert!(ensure_dflash2_request_not_cancelled(Some(&|| false)).is_ok());
        let error = ensure_dflash2_request_not_cancelled(Some(&|| true))
            .expect_err("cancelled request must stop at the next safe boundary");
        assert_eq!(error.to_string(), "DFlash2 request cancelled");
    }

    #[test]
    fn p2_options_keep_stable_defaults_and_enforce_tree_cap() {
        let stable = DFlash2P2Options::default();
        assert_eq!(stable.tree_max_nodes, 0);
        assert!(!stable.position_keyed_sampling);
        stable.validate().expect("stable defaults");
        DFlash2P2Options {
            tree_max_nodes: DFlash2DraftTree::MAX_NODES,
            position_keyed_sampling: true,
        }
        .validate()
        .expect("maximum P2 tree");
        assert!(DFlash2P2Options {
            tree_max_nodes: DFlash2DraftTree::MAX_NODES + 1,
            position_keyed_sampling: false,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn qualification_tensor_q16_is_explicit_and_lane_bounded() {
        use ironmlx_lm::models::dflash2::DFlash2LaneKernelPack;

        let capabilities = DFlash2VerifyCapabilities {
            profile: "qwen35-affine4".to_owned(),
            row_bit_exact_qmm: true,
            row_bit_exact_attention: true,
            transactional_state_restore: true,
            supported_shapes: vec![DFlash2VerifyShape {
                batch_width: 2,
                verify_width: 8,
            }],
            lane_kernel_pack: Some(DFlash2LaneKernelPack {
                family: "qwen3.8-27b-dflash2".to_owned(),
                revision: 1,
                quant_bits: 4,
                quant_group_size: 64,
                max_lanes: 64,
                prepared_layout: "test".to_owned(),
                attention_layout: "test".to_owned(),
                state_layout: "test".to_owned(),
                layer_submit_interval: 4,
            }),
            flat_tree_max_nodes: 0,
            ragged_rows_only: false,
        };
        let stable = extend_batched_q16_qualification_capabilities(capabilities.clone(), false)
            .expect("stable capabilities");
        assert!(!stable.supports(2, 16));

        let qualification = extend_batched_q16_qualification_capabilities(capabilities, true)
            .expect("qualification capabilities");
        assert!(qualification.supports(2, 16));
        assert!(qualification.supports(4, 16));
        assert!(!qualification.supports(5, 16));
    }

    #[test]
    fn tree_resolution_follows_matching_branch_and_returns_leaf_bonus() {
        let tree = DFlash2DraftTree::new(vec![10, 11, 20, 21], vec![-1, -1, 0, 0]).expect("tree");
        let paths = tree.leaf_paths();
        assert_eq!(paths, vec![vec![1], vec![0, 2], vec![0, 3]]);
        let target_tokens = vec![
            10, 0, 0, // shared root prediction from row zero
            10, 21, 0, // representative for node 0 predicts node 3
            10, 21, 99, // representative for node 3 predicts the bonus
        ];
        let resolution =
            resolve_tree_tokens(&tree, &paths, 3, &target_tokens).expect("resolve accepted branch");
        assert_eq!(resolution.accepted_nodes, vec![0, 3]);
        assert_eq!(resolution.bonus_token, 99);
        assert_eq!(resolution.row, 2);

        let mut rejected = target_tokens;
        rejected[0] = 77;
        let resolution =
            resolve_tree_tokens(&tree, &paths, 3, &rejected).expect("resolve root miss");
        assert!(resolution.accepted_nodes.is_empty());
        assert_eq!(resolution.bonus_token, 77);
        assert_eq!(resolution.row, 0);
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_restores_the_longest_matching_runtime_artifact() {
        let mut cache = DFlash2PrefixCache::new(1024).expect("cache");
        cache.entries = vec![
            test_prefix_artifact(&[1, 2], "runtime-a", 64, 1),
            test_prefix_artifact(&[1, 2, 3, 4], "runtime-a", 96, 2),
            test_prefix_artifact(&[1, 2, 3, 4, 5], "runtime-b", 128, 3),
        ];
        cache.recount();

        let hit = cache
            .load_longest(&[1, 2, 3, 4, 9], &|_| "runtime-a".to_owned())
            .expect("longest hit");
        assert_eq!(hit.token_ids, vec![1, 2, 3, 4]);
        assert_eq!(cache.snapshot().hits, 1);

        assert!(cache
            .load_longest(&[1, 7], &|_| "runtime-a".to_owned())
            .is_none());
        assert_eq!(cache.snapshot().misses, 1);
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_pressure_shrink_evicts_least_recent_artifact() {
        let mut cache = DFlash2PrefixCache::new(1024).expect("cache");
        cache.entries = vec![
            test_prefix_artifact(&[1], "runtime", 100, 1),
            test_prefix_artifact(&[2], "runtime", 100, 2),
        ];
        cache.recount();

        assert_eq!(cache.shrink_to(100), 100);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.entries[0].token_ids, vec![2]);
        assert_eq!(cache.snapshot().evictions, 1);
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_pressure_shrink_spares_the_artifact_a_request_restores() {
        let mut cache = DFlash2PrefixCache::new(1024).expect("cache");
        cache.entries = vec![
            test_prefix_artifact(&[1], "runtime", 100, 1),
            test_prefix_artifact(&[1, 2], "runtime", 100, 2),
            test_prefix_artifact(&[1, 2, 3], "runtime", 100, 3),
        ];
        cache.recount();
        let spare = cache
            .longest_index(&[1, 5], &|_| "runtime".to_owned())
            .map(|index| cache.entries[index].id);
        assert_eq!(spare, Some(1));

        // The oldest artifact is the one restored: the newer ones go first.
        assert_eq!(cache.shrink_to_sparing(100, spare), 200);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.entries[0].token_ids, vec![1]);
        // It goes too when the others did not cover the need.
        assert_eq!(cache.shrink_to_sparing(50, spare), 100);
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn prefill_working_set_grows_with_the_chunk_and_its_context() {
        let mut working_set = PrefillWorkingSet::default();
        assert_eq!(working_set.estimate(2048, 2048), 0);

        // 1000 bytes a token, plus 1 byte a token for each context token.
        let bytes = |chunk: usize, context: usize| chunk * (1000 + context);
        working_set.observe(2048, 2048, bytes(2048, 2048));
        assert_eq!(working_set.estimate(2048, 16384), bytes(2048, 2048));
        working_set.observe(2048, 4096, bytes(2048, 4096));
        working_set.observe(2048, 8192, bytes(2048, 8192));
        assert_eq!(working_set.estimate(2048, 16384), bytes(2048, 16384));
        assert_eq!(working_set.estimate(200, 20000), bytes(200, 20000));

        // A shorter chunk's fixed costs do not enter the per-token figure.
        working_set.observe(1, 8193, 1 << 30);
        assert_eq!(working_set.estimate(2048, 16384), bytes(2048, 16384));
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_makes_room_for_a_prefill_chunk_sparing_the_request_lineage() {
        let mut cache = DFlash2PrefixCache::new(1024).expect("cache");
        cache.entries = vec![
            test_prefix_artifact(&[1], "runtime", 100, 1),
            test_prefix_artifact(&[1, 2], "runtime", 100, 2),
            test_prefix_artifact(&[1, 2, 3], "runtime", 100, 3),
        ];
        cache.recount();
        let lineage = Some(cache.entries[0].id);

        // Nothing is known about a chunk's working memory yet.
        cache.make_room_for_prefill_chunk(8, 8, 0, lineage, &|_| 150);
        assert_eq!(cache.entries.len(), 3);

        cache.prefill_working_set.observe(8, 8, 800);
        // The chunk fits: the cache is not asked.
        cache.make_room_for_prefill_chunk(8, 8, 50, lineage, &|needed| {
            assert_eq!(needed, 850);
            0
        });
        assert_eq!(cache.entries.len(), 3);
        // 150 bytes short: the two artifacts outside the lineage go.
        cache.make_room_for_prefill_chunk(8, 8, 0, lineage, &|_| 150);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.entries[0].token_ids, vec![1]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_artifact_shares_its_parent_kv_and_context() {
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 5);
        let first = save_test_prefix(&mut cache, &target_cache, 5, None).expect("first");
        append_test_positions(&mut target_cache, 5, 8);
        let second = save_test_prefix(&mut cache, &target_cache, 8, Some(first)).expect("second");

        // K/V is 2 heads x 4 dims x f32 for K and for V: 64 bytes a position;
        // context is 2 x f32: 8 bytes a position. Each is stored once.
        let own = |tokens: usize| 8 + tokens * std::mem::size_of::<u32>() + "runtime".len();
        let shared = 8 * 64 + 8 * 8;
        assert_eq!(cache.snapshot().bytes, own(5) + own(8) + shared);
        assert_eq!(test_artifact(&cache, second).context.len(), 2);
        assert_eq!(restored_test_positions(&cache, first), test_positions(5));
        assert_eq!(restored_test_positions(&cache, second), test_positions(8));
        assert_eq!(restored_test_context(&cache, first), test_context(5));
        assert_eq!(restored_test_context(&cache, second), test_context(8));

        // The shared positions stay while either artifact needs them.
        cache.entries.retain(|entry| entry.id == second);
        cache.recount();
        assert_eq!(cache.snapshot().bytes, own(8) + shared);
        assert_eq!(restored_test_positions(&cache, second), test_positions(8));
        assert_eq!(restored_test_context(&cache, second), test_context(8));
    }

    #[test]
    fn position_uniforms_are_uniform_and_keyed() {
        let mean = |key| {
            let draws: Vec<f32> = (0..20_000).map(|p| position_uniform(key, p)).collect();
            assert!(draws.iter().all(|u| (0.0..1.0).contains(u)));
            let low = draws.iter().filter(|u| **u < 0.1).count() as f32 / 20_000.0;
            assert!((low - 0.1).abs() < 0.01, "{low}");
            draws.iter().sum::<f32>() / 20_000.0
        };
        for key in [0, 1, 7 << 32, u64::MAX] {
            assert!((mean(key) - 0.5).abs() < 0.01);
        }
        assert_ne!(position_uniform(1, 5), position_uniform(2, 5));
        assert_eq!(position_uniform(1, 5), position_uniform(1, 5));
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_keeps_only_the_window_of_a_sliding_window_layer() {
        // One layer whose queries reach 7 positions back.
        let windowed = || -> Vec<LayerCache> {
            vec![LayerCache::Full(
                ironmlx_lm::core::cache::kv_cache::KVCache::new(
                    1,
                    2,
                    4,
                    4,
                    mlx::Dtype::Float32,
                    1 << 20,
                )
                .with_window(8, 0),
            )]
        };
        let restored = |cache: &DFlash2PrefixCache, id: u64| -> (i32, Vec<f32>) {
            let artifact = test_artifact(cache, id);
            let mut target_cache = windowed();
            artifact.restore_into(&mut target_cache).expect("restore");
            let LayerCache::Full(kv) = &target_cache[0] else {
                panic!("dense layer");
            };
            assert_eq!(kv.offsets(), &[artifact.cached_len]);
            let (entry, _) = prefix_entry_for_row(&target_cache, 0)
                .expect("entry")
                .expect("restored state");
            let PrefixLayerPayload::FullDense { k, .. } = &entry.main_layers[0] else {
                panic!("dense layer");
            };
            let held = k.shape().as_slice()[2] as usize;
            let values = k.to_vec::<f32>().expect("keys");
            (
                kv.bases()[0],
                values.chunks(4).take(held).map(|p| p[0]).collect(),
            )
        };
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");
        let mut target_cache = windowed();
        append_test_positions(&mut target_cache, 0, 20);
        let first = save_test_prefix(&mut cache, &target_cache, 20, None).expect("first");
        append_test_positions(&mut target_cache, 20, 23);
        let second = save_test_prefix(&mut cache, &target_cache, 23, Some(first)).expect("second");

        assert!(test_artifact(&cache, first).kv.is_empty());
        assert_eq!(
            restored(&cache, first),
            (13, (13..20).map(|p| p as f32).collect())
        );
        assert_eq!(
            restored(&cache, second),
            (16, (16..23).map(|p| p as f32).collect())
        );
        // The second window is the last four positions of the first and
        // three new ones: 7 + 3 positions of 64 bytes are held, once.
        assert_eq!(test_artifact(&cache, second).window.len(), 2);
        let own = |tokens: usize| 8 + tokens * std::mem::size_of::<u32>() + "runtime".len();
        // Context is 8 bytes a position: 20 positions, then 3 more.
        assert_eq!(cache.snapshot().bytes, own(20) + own(23) + 10 * 64 + 23 * 8);

        // A position past the window of every artifact left is released.
        append_test_positions(&mut target_cache, 23, 40);
        let third = save_test_prefix(&mut cache, &target_cache, 40, Some(second)).expect("third");
        assert_eq!(test_artifact(&cache, third).window.len(), 1);
        cache.entries.retain(|entry| entry.id == third);
        cache.recount();
        assert_eq!(
            restored(&cache, third),
            (33, (33..40).map(|p| p as f32).collect())
        );
        // The context tail still refers to chunks of all three saves.
        assert_eq!(cache.snapshot().bytes, own(40) + 7 * 64 + 40 * 8);
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_stores_the_window_of_a_sliding_window_layer_on_disk() {
        use crate::core::dflash2_prefix_store::tests::file_names;
        // A layer that keeps its whole history and one whose queries reach
        // 7 positions back.
        let layers = || -> Vec<LayerCache> {
            [0, 8]
                .into_iter()
                .map(|window| {
                    LayerCache::Full(
                        ironmlx_lm::core::cache::kv_cache::KVCache::new(
                            1,
                            2,
                            4,
                            4,
                            mlx::Dtype::Float32,
                            1 << 20,
                        )
                        .with_window(window, 0),
                    )
                })
                .collect()
        };
        let append = |target_cache: &mut [LayerCache], start: i32, stop: i32| {
            for layer in target_cache.chunks_mut(1) {
                append_test_positions(layer, start, stop);
            }
        };
        // The first head's key value at every position each layer holds.
        let held = |target_cache: &[LayerCache]| -> Vec<Vec<f32>> {
            let (entry, _) = prefix_entry_for_row(target_cache, 0)
                .expect("entry")
                .expect("state");
            entry
                .main_layers
                .iter()
                .map(|layer| {
                    let PrefixLayerPayload::FullDense { k, .. } = layer else {
                        panic!("dense layer");
                    };
                    let positions = k.shape().as_slice()[2] as usize;
                    let values = k.to_vec::<f32>().expect("keys");
                    values.chunks(4).take(positions).map(|p| p[0]).collect()
                })
                .collect()
        };
        let restore = |cache: &mut DFlash2PrefixCache, len: u32| -> Vec<Vec<f32>> {
            let prompt: Vec<u32> = (0..len).collect();
            let stored = cache
                .disk_candidate(&prompt, &|_| "runtime".to_owned(), 0)
                .expect("stored");
            let mut target_cache = layers();
            let restored = cache
                .restore_from_disk(&stored, &mut target_cache, None, &|_| 0)
                .expect("restore");
            assert_eq!(restored.cached_len, len as i32);
            held(&target_cache)
        };
        let range =
            |start: i32, stop: i32| -> Vec<f32> { (start..stop).map(|p| p as f32).collect() };

        let (mut cache, dir) = test_disk_cache("dflash2-cache-disk-window");
        let root = cache
            .disk
            .as_ref()
            .expect("disk")
            .store()
            .root()
            .to_path_buf();
        let mut target_cache = layers();
        append(&mut target_cache, 0, 20);
        let first = save_test_prefix(&mut cache, &target_cache, 20, None).expect("first");
        append(&mut target_cache, 20, 23);
        let second = save_test_prefix(&mut cache, &target_cache, 23, Some(first)).expect("second");
        append(&mut target_cache, 23, 40);
        save_test_prefix(&mut cache, &target_cache, 40, Some(second)).expect("third");
        flush_disk(&cache);
        // One window file per save: [13, 20), [20, 23), [33, 40).
        assert_eq!(file_names(&root.join("window")).len(), 3);
        cache.shrink_to(0);

        assert_eq!(restore(&mut cache, 20), vec![range(0, 20), range(13, 20)]);
        // The second window is the end of the first file and all of its own.
        assert_eq!(restore(&mut cache, 23), vec![range(0, 23), range(16, 23)]);
        assert_eq!(restore(&mut cache, 40), vec![range(0, 40), range(33, 40)]);
        drop(cache);
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_artifact_does_not_keep_the_request_buffer() {
        let mut cache = DFlash2PrefixCache::new(1 << 30).expect("cache");
        // 65536 positions x 64 bytes: a 4 MiB request buffer for 4 positions.
        let mut target_cache = test_dense_target_cache(65_536);
        append_test_positions(&mut target_cache, 0, 4);
        let id = save_test_prefix(&mut cache, &target_cache, 4, None).expect("saved");
        mlx::transforms::clear_cache();
        let with_request = mlx::memory::snapshot().active_bytes;
        drop(target_cache);
        mlx::transforms::clear_cache();
        let released = with_request.saturating_sub(mlx::memory::snapshot().active_bytes);
        assert!(
            released >= 4 << 20,
            "dropping the request released {released} bytes"
        );
        assert_eq!(restored_test_positions(&cache, id), test_positions(4));
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_folds_a_long_kv_chain_for_every_sharer() {
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");
        let mut target_cache = test_dense_target_cache(256);
        let mut parent = None;
        let turns = i32::try_from(DFlash2PrefixCache::MAX_KV_SEGMENTS).expect("turns") + 1;
        for turn in 0..turns {
            append_test_positions(&mut target_cache, turn * 2, turn * 2 + 2);
            let len = u32::try_from(turn * 2 + 2).expect("len");
            parent = save_test_prefix(&mut cache, &target_cache, len, parent);
            assert!(parent.is_some());
        }

        // The last save found a full chain: one segment now backs every
        // artifact the conversation kept.
        assert!(cache.entries.len() > crate::core::dflash2_prefix_store::RECENT_BOUNDARIES);
        let folded = cache.entries.last().expect("last").kv[0].segment.clone();
        assert_eq!(folded.tokens, turns * 2);
        for entry in &cache.entries {
            assert_eq!(entry.kv.len(), 1);
            assert!(Rc::ptr_eq(&entry.kv[0].segment, &folded));
            assert_eq!(entry.kv[0].tokens, entry.cached_len);
            assert_eq!(
                restored_test_positions(&cache, entry.id),
                test_positions(entry.cached_len)
            );
            assert_eq!(
                restored_test_context(&cache, entry.id),
                test_context(entry.cached_len)
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_stores_a_fragmented_context_tail_whole() {
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");
        let mut target_cache = test_dense_target_cache(256);
        let mut parent = None;
        // One position a save: every tail would share one chunk per save.
        for len in 1..=40_i32 {
            append_test_positions(&mut target_cache, len - 1, len);
            parent = save_test_prefix(
                &mut cache,
                &target_cache,
                u32::try_from(len).expect("len"),
                parent,
            );
            let id = parent.expect("saved");
            assert!(
                test_artifact(&cache, id).context.len() <= DFlash2PrefixCache::MAX_CONTEXT_CHUNKS
            );
            assert_eq!(restored_test_context(&cache, id), test_context(len));
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_keeps_a_bounded_set_of_conversation_positions() {
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");

        // Another conversation is left alone.
        let mut other_cache = test_dense_target_cache(256);
        append_test_positions(&mut other_cache, 0, 4);
        let other = save_test_tokens(
            &mut cache,
            &other_cache,
            &[9, 9, 9, 9],
            None,
            DFlash2PrefixRole::Prompt { reusable_len: 2 },
            &|_| 0,
        )
        .expect("other");

        // Every turn saves its boundary, then its whole prompt: the boundary
        // plus a generation suffix the next turn does not share.
        let mut parent = None;
        for turn in 1..=7_u32 {
            let boundary = turn * 10;
            let mut kv = test_dense_target_cache(256);
            append_test_positions(&mut kv, 0, boundary as i32);
            parent = save_test_prefix(&mut cache, &kv, boundary, parent);
            assert!(parent.is_some());
            let mut prompt: Vec<u32> = (0..boundary).collect();
            prompt.extend([900, 901]);
            append_test_positions(&mut kv, boundary as i32, boundary as i32 + 2);
            let saved = save_test_tokens(
                &mut cache,
                &kv,
                &prompt,
                parent,
                DFlash2PrefixRole::Prompt {
                    reusable_len: boundary as usize,
                },
                &|_| 0,
            );
            assert!(saved.is_some());
        }

        // Kept: the newest prompt, the three newest boundaries, and of the
        // older ones the shortest in 8..16, 16..32 and 32..64.
        let mut kept: Vec<usize> = cache
            .entries
            .iter()
            .filter(|entry| entry.id != other)
            .map(|entry| entry.token_ids.len())
            .collect();
        kept.sort_unstable();
        assert_eq!(kept, vec![10, 20, 40, 50, 60, 70, 72]);
        assert!(cache.entries.iter().any(|entry| entry.id == other));
        assert_eq!(cache.snapshot().evictions, 7);
        for entry in &cache.entries {
            if entry.id != other && entry.role == DFlash2PrefixRole::Boundary {
                assert_eq!(
                    restored_test_positions(&cache, entry.id),
                    test_positions(entry.cached_len)
                );
            }
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn prefix_cache_save_yields_to_a_memory_shortfall() {
        let mut cache = DFlash2PrefixCache::new(1 << 20).expect("cache");
        let mut target_cache = test_dense_target_cache(256);
        append_test_positions(&mut target_cache, 0, 4);
        let first = save_test_prefix(&mut cache, &target_cache, 4, None).expect("first");
        let mut other_cache = test_dense_target_cache(256);
        append_test_positions(&mut other_cache, 0, 4);
        let other = save_test_tokens(
            &mut cache,
            &other_cache,
            &[9, 9, 9, 9],
            None,
            DFlash2PrefixRole::Boundary,
            &|_| 0,
        )
        .expect("other");
        append_test_positions(&mut target_cache, 4, 6);

        // More than the cache can free without its parent: nothing is saved,
        // and the unrelated artifact was given up trying.
        let token_ids: Vec<u32> = (0..6).collect();
        let saved = save_test_tokens(
            &mut cache,
            &target_cache,
            &token_ids,
            Some(first),
            DFlash2PrefixRole::Boundary,
            &|_| usize::MAX,
        );
        assert_eq!(saved, None);
        assert!(cache.entries.iter().all(|entry| entry.id != other));
        assert_eq!(restored_test_positions(&cache, first), test_positions(4));

        // A shortfall the cache can cover keeps the save.
        let saved = save_test_tokens(
            &mut cache,
            &target_cache,
            &token_ids,
            Some(first),
            DFlash2PrefixRole::Boundary,
            &|_| 0,
        );
        assert!(saved.is_some());
    }

    #[test]
    #[serial(mlx_metal)]
    fn initial_sampling_masks_an_invalid_highest_logit() {
        let mut values = vec![-100.0_f32; 257];
        values[usize::from(b'x')] = 100.0;
        values[usize::from(b'{')] = 50.0;
        let logits: Array = (&values[..], &[1_i32, 1, 257][..])
            .try_into()
            .expect("logits");
        let mut key = mlx::random::key(0).expect("key");
        let mut constraint = Some(fixed_json_constraint());

        let token = sample_initial_token(
            &logits,
            ironmlx_core::sampler::Sampler::greedy(),
            &[],
            &mut key,
            &mut constraint,
        )
        .expect("sample constrained token");

        assert_eq!(token, u32::from(b'{'));
    }

    #[test]
    #[serial(mlx_metal)]
    fn verified_logits_apply_every_prefix_conditioned_constraint_mask() {
        let session = fixed_json_constraint();
        let draft = [u32::from(b'x'), u32::from(b'x')];
        let masks = session
            .speculative_masks(&draft)
            .expect("speculative masks");
        let allowed = masks
            .iter()
            .map(|mask| {
                (0_u32..257)
                    .find(|token| mask.is_allowed(*token))
                    .expect("allowed token")
            })
            .collect::<Vec<_>>();
        let mut values = vec![-100.0_f32; 3 * 257];
        for (step, token) in allowed.iter().copied().enumerate() {
            values[step * 257 + usize::try_from(token).expect("token index")] = 50.0;
            values[step * 257 + usize::from(b'x')] = 100.0;
        }
        let logits: Array = (&values[..], &[1_i32, 3, 257][..])
            .try_into()
            .expect("logits");

        let constrained = constrain_dflash2_verified_logits(Some(&session), &logits, &draft)
            .expect("constrained logits");
        let tokens = mlx::ops::reduction::argmax(&constrained, -1, false)
            .expect("argmax")
            .to_vec::<u32>()
            .expect("materialize tokens");

        assert_eq!(tokens, allowed);
        assert!(tokens.iter().all(|token| *token != u32::from(b'x')));
    }

    #[test]
    #[serial(mlx_metal)]
    fn retained_context_keeps_only_the_sliding_tail() {
        let first: Array = (&[1.0_f32, 2.0, 3.0, 4.0][..], &[1_i32, 2, 2][..])
            .try_into()
            .expect("first");
        let second: Array = (&[5.0_f32, 6.0, 7.0, 8.0][..], &[1_i32, 2, 2][..])
            .try_into()
            .expect("second");
        let retained = retain_context_tail(Some(&first), &second, 3, StreamOrDevice::default())
            .expect("retain")
            .to_vec::<f32>()
            .expect("materialize");
        assert_eq!(retained, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn confident_prefix_counts_leading_rows_above_the_threshold() {
        let p = |v: f32| v.ln();
        // Leading rows at or above the threshold, stopping at the first below.
        assert_eq!(
            confident_prefix_len(&[p(0.9), p(0.6), p(0.3), p(0.95)], 0.5),
            2
        );
        assert_eq!(confident_prefix_len(&[p(0.5), p(0.5), p(0.5)], 0.5), 3);
        // At least one row is verified even when nothing is confident.
        assert_eq!(confident_prefix_len(&[p(0.1), p(0.9)], 0.5), 1);
        assert_eq!(confident_prefix_len(&[], 0.5), 0);
        // A threshold of 1.0 verifies one row unless the draft is certain.
        assert_eq!(confident_prefix_len(&[p(0.99), p(0.99)], 1.0), 1);
        assert_eq!(confident_prefix_len(&[0.0, 0.0, p(0.5)], 1.0), 2);
    }

    #[test]
    fn target_prefill_preserves_the_selected_execution_morphology() {
        assert_eq!(
            dflash2_prefill_chunk_len(33, 2048, 0, DFlash2PrefillExecution::GenerationStream,),
            33
        );
        assert_eq!(
            dflash2_prefill_chunk_len(33, 2048, 0, DFlash2PrefillExecution::SchedulerB1,),
            32
        );
        assert_eq!(
            dflash2_prefill_chunk_len(1, 2048, 32, DFlash2PrefillExecution::SchedulerB1,),
            1
        );
        assert_eq!(
            dflash2_prefill_chunk_len(4097, 2048, 0, DFlash2PrefillExecution::SchedulerB1,),
            2048
        );
        assert_eq!(
            dflash2_prefill_chunk_len(33, 0, 0, DFlash2PrefillExecution::GenerationStream,),
            33
        );
    }

    #[test]
    fn prefix_cache_retains_only_penultimate_and_full_prefill_boundaries() {
        let execution = DFlash2PrefillExecution::SchedulerB1;
        assert!(!should_cache_dflash2_prefill_boundary(
            4097, 0, 2048, 2048, execution,
        ));
        assert!(should_cache_dflash2_prefill_boundary(
            4097, 2048, 2048, 2048, execution,
        ));
        assert!(should_cache_dflash2_prefill_boundary(
            4097, 4096, 1, 2048, execution,
        ));
        assert!(should_cache_dflash2_prefill_boundary(
            33, 0, 32, 2048, execution,
        ));
        assert!(should_cache_dflash2_prefill_boundary(
            33, 32, 1, 2048, execution,
        ));
    }

    #[test]
    #[serial(mlx_metal)]
    fn exact_sampling_same_seed_replays_dflash2_window_and_prng() {
        let logits: Array = (
            &[
                0.0_f32, 1.0, 2.0, 3.0, //
                3.0, 2.0, 1.0, 0.0, //
                0.5, 1.5, 2.5, 3.5,
            ][..],
            &[1_i32, 3, 4][..],
        )
            .try_into()
            .expect("logits");
        let sampler = ironmlx_core::sampler::Sampler::greedy()
            .with_temperature(0.8)
            .with_top_p(0.95)
            .with_seed(71);
        let mut key_a = mlx::random::key(sampler.seed).expect("key a");
        let mut key_b = mlx::random::key(sampler.seed).expect("key b");

        let resolution_a =
            resolve_dflash2_window(&[3, 0], None, &logits, sampler, &[1, 2], &mut key_a)
                .expect("resolution a");
        let resolution_b =
            resolve_dflash2_window(&[3, 0], None, &logits, sampler, &[1, 2], &mut key_b)
                .expect("resolution b");

        assert_eq!(resolution_a, resolution_b);
        assert_eq!(resolution_a.exact_sampling().windows, 1);
        assert!(resolution_a.exact_sampling().acceptance_draws > 0);
        assert_eq!(
            key_a.to_vec::<u32>().expect("key a values"),
            key_b.to_vec::<u32>().expect("key b values")
        );
    }

    #[test]
    #[serial(mlx_metal)]
    fn deterministic_penalty_sampling_uses_target_tokens_without_exact_draws() {
        let logits: Array = (
            &[
                0.0_f32, 4.0, 3.0, //
                0.0, 4.0, 3.0, //
                0.0, 4.0, 3.0,
            ][..],
            &[1_i32, 3, 3][..],
        )
            .try_into()
            .expect("logits");
        for sampler in [
            ironmlx_core::sampler::Sampler::greedy().with_repetition_penalty(2.0),
            ironmlx_core::sampler::Sampler::greedy().with_frequency_penalty(2.0),
            ironmlx_core::sampler::Sampler::greedy().with_presence_penalty(2.0),
        ] {
            let mut key = mlx::random::key(0).expect("key");
            let resolution =
                resolve_dflash2_window(&[1, 1], None, &logits, sampler, &[1], &mut key)
                    .expect("resolution");
            assert_eq!(resolution.tokens_to_append[0], 2);
            assert_eq!(resolution.accepted_draft_len, 0);
            assert_eq!(
                resolution.exact_sampling(),
                ExactSamplingCounters::default()
            );
        }
    }

    #[test]
    fn sampler_selects_greedy_or_sampled_target_mode() {
        assert_eq!(
            dflash2_target_forward_mode(ironmlx_core::sampler::Sampler::greedy()),
            DFlash2TargetForwardMode::GreedyVerify
        );
        assert_eq!(
            dflash2_target_forward_mode(
                ironmlx_core::sampler::Sampler::greedy().with_temperature(0.8)
            ),
            DFlash2TargetForwardMode::SampledVerify
        );
        assert_eq!(
            dflash2_target_forward_mode(
                ironmlx_core::sampler::Sampler::greedy().with_repetition_penalty(1.1)
            ),
            DFlash2TargetForwardMode::SampledVerify
        );
    }

    #[test]
    fn tensor_batch_key_selects_only_certified_group_widths() {
        let key = DFlash2TensorBatchKey {
            draft_len: 3,
            verify_start: 64,
            rope_delta: 0,
            context_len: 32,
            draft_processed: 32,
            draft_retained: 32,
            supported_batch_widths: (1_u64 << 1) | (1_u64 << 2) | (1_u64 << 4),
            sampled: false,
        };

        assert!(key.supports_batch_width(4));
        assert!(!key.supports_batch_width(3));
        assert_eq!(key.largest_supported_batch_width(4), 4);
        assert_eq!(key.largest_supported_batch_width(3), 2);
        assert_eq!(key.largest_supported_batch_width(1), 1);
    }
}
