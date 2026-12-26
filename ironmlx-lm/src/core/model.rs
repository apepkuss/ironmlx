//! Model-side inference operations and architecture metadata.
//!
//! Execution drivers consume this interface. Vision-specific operations live
//! in the extension trait [`super::vision::DenseVlMethods`].

use mlx::{Array, Dtype, StreamOrDevice};

use crate::core::cache::TurboQuantKVBits;

use crate::core::cache::layer::LayerCache;
use crate::Result;

/// What one sequence's cache holds: bytes that grow with every token, and
/// bytes held for the sequence whatever its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheCost {
    pub bytes_per_token: usize,
    pub fixed_bytes_per_sequence: usize,
}

/// Architecture metadata available without a concrete model configuration.
#[derive(Debug, Clone, Copy)]
pub struct ModelMeta {
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub hidden_size: i32,
    pub head_dim: Option<i32>,
    pub weight_bytes: usize,
    /// Maximum sequence length declared by the model configuration.
    pub max_position_embeddings: i32,
    /// VL vision spatial merge size (= VisionConfig.spatial_merge_size).
    /// Defaults to 2 for text-only models (unused when no images present).
    pub spatial_merge_size: i32,
    /// The model's own cache cost. `None`: every layer keeps BF16 K and V
    /// for every token ([`Self::uniform_kv_bytes_per_token`]), which
    /// overstates a model whose layers do not all do that.
    pub cache_cost: Option<CacheCost>,
    /// The model's own measured transient for a single-row prefill chunk.
    /// `None`: the generic estimate, which assumes every attention layer
    /// materializes its score matrix and so grows with the context.
    pub prefill_peak: Option<PrefillPeak>,
}

/// Transient memory one prefill chunk needs beyond what it writes to the
/// cache, for a model whose attention holds no context-sized score matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPeak {
    pub fixed_bytes: usize,
    /// Transient per chunk token, counted for at most `pass_tokens` tokens.
    pub bytes_per_token: usize,
    /// The most tokens one pass of the forward holds transients for: a
    /// model that runs a longer chunk in passes of this many tokens. 0: the
    /// whole chunk is one pass.
    pub pass_tokens: usize,
    /// Kept for every token of the chunk across passes, e.g. the passes'
    /// hidden states.
    pub bytes_per_chunk_token: usize,
    /// Transient per token already in the context, e.g. history that a
    /// chunk's append copies before the old buffer is released.
    pub bytes_per_context_token: usize,
    /// Transient per token of a pass for each token already in the context,
    /// e.g. a row of scores over the whole context. A shorter chunk holds
    /// less of it, which is what lets a chunk be shrunk to fit at a long
    /// context.
    pub bytes_per_token_per_context_token: usize,
    /// Persistent K/V a chunk appends per token, when the model knows it.
    /// 0: the uniform every-layer figure.
    pub kv_bytes_per_token: usize,
}

impl PrefillPeak {
    /// One single-sequence chunk of `query` tokens after `kv_len` context
    /// tokens, without the K/V the chunk appends.
    pub fn transient_bytes(&self, query: usize, kv_len: usize) -> usize {
        let pass = match self.pass_tokens {
            0 => query,
            pass => query.min(pass),
        };
        self.fixed_bytes
            .saturating_add(self.bytes_per_token.saturating_mul(pass))
            .saturating_add(self.bytes_per_chunk_token.saturating_mul(query))
            .saturating_add(self.bytes_per_context_token.saturating_mul(kv_len))
            .saturating_add(
                self.bytes_per_token_per_context_token
                    .saturating_mul(pass)
                    .saturating_mul(kv_len),
            )
    }
}

impl ModelMeta {
    /// BF16 K and V on every layer.
    pub fn uniform_kv_bytes_per_token(&self) -> usize {
        (self.num_hidden_layers.max(0) as usize)
            * (self.num_key_value_heads.max(0) as usize)
            * (self.effective_head_dim().max(0) as usize)
            * 2
            * 2
    }

    pub fn cache_cost(&self) -> CacheCost {
        self.cache_cost.unwrap_or(CacheCost {
            bytes_per_token: self.uniform_kv_bytes_per_token(),
            fixed_bytes_per_sequence: 0,
        })
    }

    /// The cost above counts two-byte K/V; a cache of a wider `dtype` holds
    /// proportionally more.
    pub fn with_cache_dtype(mut self, dtype: Dtype) -> Self {
        let width = dtype.byte_size() / 2;
        if width > 1 {
            let cost = self.cache_cost();
            self.cache_cost = Some(CacheCost {
                bytes_per_token: cost.bytes_per_token.saturating_mul(width),
                fixed_bytes_per_sequence: cost.fixed_bytes_per_sequence.saturating_mul(width),
            });
        }
        self
    }

    pub fn effective_head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

pub trait Model {
    /// Optional engine-owned M1 plan; other models and M5 retain their existing routes.
    fn m1_execution_plan(
        &self,
    ) -> Option<std::sync::Arc<ironmlx_core::m1_profile::M1ExecutionPlan>> {
        None
    }
    fn paging_telemetry(&self) -> Option<std::sync::Arc<super::paging_stats::PagingTelemetry>> {
        None
    }
    /// The checkpoint files the model still reads while it runs.
    #[cfg(unix)]
    fn checkpoint_files(&self) -> Option<std::sync::Arc<super::tensor_file::ModelTensorFiles>> {
        None
    }
    /// Distinguish arithmetic-changing backends in persistent prefix caches.
    fn execution_cache_fingerprint(&self) -> Option<String> {
        None
    }
    /// Drop weights held in memory only for speed, whose values the model
    /// can still read from its checkpoint, when the process is short of
    /// memory. Called between forwards; returns the bytes released.
    fn release_optional_residency(&self) -> Result<usize> {
        Ok(0)
    }
    /// Lazy, model-owned accelerator workspace reserved before first use.
    fn auxiliary_memory_bytes(&self) -> usize {
        0
    }

    /// The prefill chunk the scheduler should send for a configured
    /// `configured` tokens. A model that runs a longer chunk in passes of
    /// `configured` tokens, with the result of those chunks run one after
    /// another, can ask for a larger one; [`ModelMeta::prefill_peak`] must
    /// then describe those passes.
    fn prefill_chunk_tokens(&self, configured: usize) -> usize {
        configured
    }

    /// One stored prefix, excluding temporary workspace and concurrent rows.
    /// The effective metadata already reflects the selected KV representation.
    fn prefix_disk_cost(&self, meta: &ModelMeta, mtp: bool) -> CacheCost {
        let mut cost = meta.cache_cost();
        if mtp {
            // Estimate one extra draft attention layer and the last hidden row.
            let layer = meta.uniform_kv_bytes_per_token() / meta.num_hidden_layers.max(1) as usize;
            cost.bytes_per_token = cost.bytes_per_token.saturating_add(layer);
            cost.fixed_bytes_per_sequence = cost
                .fixed_bytes_per_sequence
                .saturating_add(2 * meta.hidden_size.max(0) as usize);
        }
        cost
    }

    /// Architecture-specific reservation including recurrent/auxiliary state
    /// and transactional overlap. None preserves the ordinary GQA estimate.
    fn scheduler_cache_cost() -> Option<(usize, usize)>
    where
        Self: Sized,
    {
        None
    }

    /// Instance-specific RAM cost for architectures with model-owned tiering.
    fn scheduler_resident_cache_cost(&self) -> Option<(usize, usize)>
    where
        Self: Sized,
    {
        Self::scheduler_cache_cost()
    }

    fn make_cache(&self, batch: i32, cap: i32, dtype: Dtype) -> Result<Vec<LayerCache>>;

    /// Caches made from now on keep every layer's whole K/V history, which
    /// saving and restoring a prefix needs. Only a model whose
    /// sliding-window layers otherwise keep just their window acts on it.
    /// Call before the first [`Self::make_cache`] and before reading
    /// [`Self::model_meta`].
    fn keep_full_kv_history(&self) {}

    /// Caches made from now on store K/V in the model's dense dtype, not in
    /// a quantized form of its own (a comparison against dense K/V). Call
    /// before the first [`Self::make_cache`] and before reading
    /// [`Self::model_meta`].
    fn use_dense_kv(&self) {}

    /// Whether this model's K/V stays dense when a prefix cache is
    /// configured, instead of moving to paged storage. A model whose
    /// attention reads K/V as one contiguous array would otherwise rebuild
    /// that array from the pages on every step. Its prefix entries share
    /// dense segments.
    fn prefix_cache_keeps_dense_kv(&self) -> bool {
        false
    }

    /// Whether this model's attention can read a TurboQuant K/V cache. A
    /// model that stores K/V in a form of its own cannot: the two storages
    /// would share one cache.
    fn supports_turboquant_kv(&self) -> bool {
        true
    }

    /// Cache cost of K/V stored as TurboQuant `bits`, from the model's own
    /// layer geometry. `None`: the model offers none, and memory accounting
    /// keeps [`ModelMeta::cache_cost`], the dense figure.
    fn turboquant_cache_cost(&self, _bits: TurboQuantKVBits) -> Option<CacheCost> {
        None
    }

    /// Weights the model built from the checkpoint while loading (fused
    /// projections) and holds in place of the loader's tensors. Resident
    /// pinning of the loader's tensors does not reach these buffers.
    fn derived_weight_arrays(&self) -> Vec<&Array> {
        Vec::new()
    }

    /// Dtype expected by this model's KV cache tensors.
    fn cache_dtype(&self) -> Dtype {
        Dtype::Bfloat16
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_on(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array>;

    #[allow(clippy::too_many_arguments)]
    fn batched_prefill(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        attention_mask: &Array,
        linear_attention_mask: &Array,
        per_row_lens: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array>;

    /// Batched prefill for rows that all occupy the full sequence dimension.
    ///
    /// With no right-padding, the model's regular causal forward is sufficient
    /// and avoids materializing a quadratic `[B, 1, T, T]` attention mask.
    #[allow(clippy::too_many_arguments)]
    fn batched_prefill_causal(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        self.forward_on(
            input_ids,
            position_ids,
            Some(per_row_lens),
            None,
            cache,
            target,
        )
    }

    /// Whether an equal-length text batch must preserve the single-row
    /// scheduler's `[N - 1] + [1]` prefill morphology for greedy-token parity.
    fn requires_split_batched_prefill_for_token_parity(&self) -> bool {
        false
    }

    /// Whether single-row prefill can project the final position directly
    /// from the last chunk, without forwarding that position separately.
    fn prefers_unsplit_b1_prefill(&self) -> bool {
        false
    }

    /// Keep B1 chunk boundaries and the final-token split while batching text.
    fn requires_b1_prefill_partition(&self) -> bool {
        false
    }

    /// Extend split-batch prefill to image rows, preserving each row's B1
    /// chunk boundaries before assembling the scheduler cache. Has an effect
    /// only when `requires_split_batched_prefill_for_token_parity` is true.
    /// Long image rows preserve B1 arithmetic with accelerators on or off.
    /// Compatible fixed-row accelerators run before cache rows are combined.
    /// Short prompts retain ordinary batching.
    fn prefers_row_isolated_prefill(&self, _prompt_tokens: usize) -> bool {
        false
    }

    fn requires_row_isolated_multimodal_prefill(&self) -> bool {
        false
    }

    /// Forward through embed + transformer + final RmsNorm, returning the
    /// hidden states (NOT projected to logits). Used by the chunked-prefill
    /// path for intermediate (non-last) chunks where only KV cache needs to
    /// be updated and logits are discarded.
    ///
    /// Signature matches `forward_on` but the return shape is `[B, S, hidden]`
    /// post-norm hidden state instead of `[B, 1, vocab]` last-position logits.
    #[allow(clippy::too_many_arguments)]
    fn forward_text_hidden(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        per_row_lens: Option<&[i32]>,
        decode_mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array>;

    /// Project post-norm hidden states at every sequence position to logits.
    /// Source-independent speculative verification uses the preserved
    /// `[B, S, V]` sequence dimension to check a complete draft window.
    fn project_hidden_on(&self, _hidden: &Array, _target: StreamOrDevice) -> Result<Array> {
        Err(anyhow::anyhow!(
            "full-sequence hidden projection is not implemented for {}",
            std::any::type_name::<Self>()
        ))
    }

    /// Whether caller-built MRoPE `position_ids` are semantically consumed by
    /// this model. Models returning `false` derive positions internally and
    /// may receive a reusable placeholder Array from generation/scheduler hot
    /// paths.
    fn requires_position_ids(&self) -> bool {
        true
    }

    /// Whether this model instance has qualified a multi-token speculative
    /// verify forward as greedy-token-equivalent to its ordinary single-token
    /// decode path for the requested execution shape.
    ///
    /// Cache rollback policy is independent of this capability. Full KV
    /// caches may trim accepted offsets, while mixed recurrent caches restore
    /// a transaction checkpoint and replay the accepted prefix. Quantized
    /// projection and attention kernels can still change numerical shape at
    /// `Q > 1` and flip an argmax, so models must opt in only after
    /// architecture-level token-parity qualification.
    fn supports_exact_batched_speculative_verify(
        &self,
        _batch_width: usize,
        _context_tokens: usize,
        _verify_width: usize,
    ) -> bool {
        false
    }

    /// Apply cache-layout qualification on top of the model's architecture
    /// and weight-quantization profile.
    ///
    /// TurboQuant can make a multi-token cache update numerically distinct
    /// from repeated q=1 updates even when the model forward itself is
    /// qualified. Models with such a restriction must fail closed here.
    fn supports_exact_batched_speculative_verify_for_kv_cache(
        &self,
        batch_width: usize,
        context_tokens: usize,
        verify_width: usize,
        _kv_bits: Option<TurboQuantKVBits>,
    ) -> bool {
        self.supports_exact_batched_speculative_verify(batch_width, context_tokens, verify_width)
    }

    /// Whether PromptLookup may fall back to a chain of q=1 verify forwards
    /// when exact batched verification is not qualified for the current
    /// shape. Architectures may disable this when production measurements
    /// show that sequential probing is consistently more expensive than
    /// ordinary decode.
    fn supports_sequential_prompt_lookup_verify(
        &self,
        _batch_width: usize,
        _context_tokens: usize,
        _verify_width: usize,
    ) -> bool {
        true
    }

    /// Clamp PromptLookup's configured proposal width to the largest draft
    /// window this model has qualified for production verification.
    ///
    /// The limit is applied before proposal construction so shared-MTP
    /// certification metadata and bonus tokens are derived from the same
    /// window that will be verified.
    fn max_prompt_lookup_draft_tokens(&self, configured_max_draft_tokens: usize) -> usize {
        configured_max_draft_tokens
    }

    /// Whether q=1 speculative verification must materialize each device
    /// result before host-side cache offsets advance to the next depth.
    ///
    /// Most architectures can retain the full sequential chain lazily. A
    /// model should opt in only when its cache/shared-state execution has
    /// demonstrated that deferred materialization changes greedy results.
    fn requires_eager_sequential_speculative_verify(&self) -> bool {
        false
    }

    /// Whether speculative rollback may keep the already-computed accepted
    /// prefix by trimming only Full-cache offsets.
    ///
    /// Models whose cache or attention implementation has not qualified that
    /// invariant must restore the base snapshot and replay accepted inputs.
    fn supports_speculative_accepted_prefix_trim(&self) -> bool {
        false
    }

    /// Maximum number of requests this model wants to admit into one fresh
    /// prefill batch for a prompt of `prompt_len` tokens.
    ///
    /// The default keeps the scheduler's existing behavior. Model
    /// implementations can lower this when their B>1 long-prefill path is
    /// slower than B=1 prefill plus rolling mid-admission.
    fn fresh_prefill_batch_limit(prompt_len: usize, b_max: usize) -> usize
    where
        Self: Sized,
    {
        let _ = prompt_len;
        b_max
    }

    /// When this model takes a VL prefill (images present), should the position
    /// ids be flat **sequential** (`build_position_ids`, all three MRoPE streams
    /// identical) rather than spatial 2-D MRoPE (`build_position_ids_vl`)?
    /// MiniCPM-V-4.6 uses sequential positions even with images (mlx-vlm
    /// `_set_position_state` = arange broadcast). Default `false` preserves the
    /// spatial-MRoPE behavior of Qwen3.5-VL / Gemma.
    fn vl_positions_sequential(&self) -> bool {
        false
    }

    fn model_meta(&self) -> ModelMeta;

    fn num_hidden_layers(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::{Model, ModelMeta};
    use mlx::Dtype;

    #[test]
    fn cache_cost_follows_the_cache_dtype() {
        let meta = ModelMeta {
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            hidden_size: 32,
            head_dim: None,
            weight_bytes: 0,
            max_position_embeddings: 128,
            spatial_merge_size: 2,
            cache_cost: None,
            prefill_peak: None,
        };
        let two_bytes = meta.cache_cost();
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            assert_eq!(meta.with_cache_dtype(dtype).cache_cost(), two_bytes);
        }
        assert_eq!(
            meta.with_cache_dtype(Dtype::Float32)
                .cache_cost()
                .bytes_per_token,
            2 * two_bytes.bytes_per_token
        );
    }

    fn _assert_trait_signature_exists<M: Model>(_: &M) {}
}
