//! Model-side MTP capability and model implementations. No scheduling policy or generation loops.

use super::cache::MtpCache;
use super::{Loader, Model};
use crate::core::cache::layer::{LayerCache, LayerCacheSnapshot};
use crate::models::{Qwen35Model, Qwen35MoeModel, Qwen35MoeMtp, Qwen36MoeModel};
use crate::nn::{Mtp, MtpStepOutput};
use crate::Result;
use anyhow::anyhow;
use mlx::{Array, Dtype, StreamOrDevice};

/// How the draft steps of a sampling row pick their tokens on the device: the
/// row's temperature, top-k, top-p and min-p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftSampling {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
}

impl DraftSampling {
    /// Largest top-k a device draft sampler has to keep.
    pub const MAX_TOP_K: u32 = 64;

    /// `None` for a sampler a device draft cannot follow: greedy, one that
    /// reads the token history, or one without a top-k of at most
    /// [`Self::MAX_TOP_K`].
    pub fn new(sampler: &ironmlx_core::sampler::Sampler) -> Option<Self> {
        let top_k = u32::try_from(sampler.top_k?).ok()?;
        let top_p = sampler.top_p.unwrap_or(1.0);
        let min_p = sampler.min_p.unwrap_or(0.0);
        (sampler.temperature > 0.0
            && sampler.temperature.is_finite()
            && !sampler.requires_sampling_history()
            && (1..=Self::MAX_TOP_K).contains(&top_k)
            && top_p > 0.0
            && min_p >= 0.0)
            .then_some(Self {
                temperature: sampler.temperature,
                top_k,
                top_p,
                min_p,
            })
    }
}

/// One draft step's candidates, read to the host: the next hidden state and
/// the score of each token id in `ids`.
pub struct MtpCandidateScores {
    pub hidden: Array,
    pub scores: Vec<f32>,
    pub ids: std::sync::Arc<[u32]>,
}

/// One request's verification window in a pass that several share.
pub struct MtpSharedWindow<'a> {
    /// `[1, tokens]`: the committed token, then the draft.
    pub ids: &'a Array,
    /// Position of the first token.
    pub start: i32,
    /// The request's own single-row cache.
    pub cache: &'a mut [LayerCache],
}

/// Narrow model capability required by single-request MTP speculative decoding.
pub trait MtpSpeculativeModel: Model {
    type MtpHead;

    /// Override the scheduler's adaptive MTP admission width when the model
    /// supports a wider batch. The configured scheduler capacity still applies.
    const MTP_ADMISSION_BATCH_LIMIT: Option<usize> = None;

    /// Decode steps the running requests take between two prefill chunks of a
    /// request that joins them. The joining request keeps its own chunk size,
    /// so it computes what it would alone, and prompts longer than a chunk
    /// are read one request at a time. `None` shortens the chunks instead,
    /// and long prompts wait for the running requests to finish.
    const MTP_JOIN_DECODE_STEPS: Option<usize> = None;

    /// [`Self::MTP_JOIN_DECODE_STEPS`] as this loaded model takes it: `None`
    /// on hosts where a whole chunk would stall the running requests.
    fn mtp_join_decode_steps(&self) -> Option<usize> {
        Self::MTP_JOIN_DECODE_STEPS
    }

    /// Allow independent exact sampling windows for multiple requests.
    /// Requires a row-isolated target cache and single-row verification
    /// equivalent to the model's normal batched decode.
    fn supports_rowwise_mtp_sampling(&self) -> bool {
        false
    }

    /// Most rows of a verification pass that several requests' windows can
    /// share through [`Self::forward_mtp_shared_windows_on`]; 0 if none can.
    fn mtp_shared_window_rows(&self) -> usize {
        0
    }

    /// Verify the windows of at least two requests in one pass, each at
    /// least two tokens long. A request's hidden states, one array of the
    /// result, and its cache are what its own window would leave, whichever
    /// requests share the pass. On error every cache is restored.
    fn forward_mtp_shared_windows_on(
        &self,
        _windows: &mut [MtpSharedWindow<'_>],
        _target: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        anyhow::bail!("this model has no shared MTP verification windows")
    }

    /// Compile what windows of at most `widest` tokens run, alone or up to
    /// `requests` of them in a pass, before the first of them.
    fn prewarm_mtp_windows_on(
        &self,
        _mtp: &Self::MtpHead,
        _requests: usize,
        _widest: usize,
        _target: StreamOrDevice,
    ) -> Result<()> {
        Ok(())
    }

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead>;

    fn make_mtp_cache(
        &self,
        mtp: &Self::MtpHead,
        batch: i32,
        cap: i32,
        dtype: Dtype,
    ) -> Result<MtpCache>;

    fn mtp_hidden_size(&self, mtp: &Self::MtpHead) -> i32;

    fn mtp_hidden_dtype(&self, mtp: &Self::MtpHead) -> Dtype;

    fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Model::project_hidden_on(self, hidden, target.into())
    }

    /// A verifier that processes the draft positions together can amortize a
    /// partially accepted window. Calibrate its cost across multiple windows.
    fn has_parallel_mtp_verifier(&self) -> bool {
        false
    }

    /// Some heads can materialize their cache without computing discarded logits
    /// or feed-forward outputs. Return true after committing the complete state.
    #[allow(clippy::too_many_arguments)]
    fn try_prime_mtp_cache_on(
        &self,
        _mtp: &Self::MtpHead,
        _hidden: &Array,
        _tokens: &Array,
        _positions: &Array,
        _cache: &mut MtpCache,
        _target: StreamOrDevice,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Exact target argmax when the request permits unconstrained greedy decoding.
    fn mtp_verified_argmax_on(
        &self,
        _mtp: &Self::MtpHead,
        _hidden: &Array,
        _t: StreamOrDevice,
    ) -> Result<Option<Array>> {
        Ok(None)
    }

    /// Whether short synthetic requests should run before serving starts:
    /// a model whose decode kernels are specialized on the verification
    /// width compiles them there instead of inside its first requests.
    fn mtp_startup_warmup(&self) -> bool {
        false
    }

    /// Optional model-specific proposal head for unconstrained greedy MTP.
    /// The caller verifies each proposal against the full target distribution.
    #[allow(clippy::too_many_arguments)]
    fn mtp_greedy_proposal_on(
        &self,
        _mtp: &Self::MtpHead,
        _hidden: &Array,
        _token: &Array,
        _positions: &Array,
        _cache: &mut MtpCache,
        _target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        Ok(None)
    }

    /// Optional proposal for one draft step of a sampling row, sampled on
    /// the device as `sampling` describes with `uniforms[uniform]`, the
    /// uniform the row's verification draws for the same position (the
    /// uniforms may not be evaluated yet): the next hidden state and the
    /// token. The caller verifies it against the full target distribution.
    /// A model that returns `None` must leave `cache` untouched.
    #[allow(clippy::too_many_arguments)]
    fn mtp_sampled_proposal_on(
        &self,
        _mtp: &Self::MtpHead,
        _hidden: &Array,
        _token: &Array,
        _positions: &Array,
        _cache: &mut MtpCache,
        _sampling: DraftSampling,
        _uniforms: &Array,
        _uniform: usize,
        _target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        Ok(None)
    }

    /// Optional candidate scores for one draft step of a sampling row. The
    /// caller samples the draft from them and verifies it against the full
    /// target distribution.
    #[allow(clippy::too_many_arguments)]
    fn mtp_candidate_scores_on(
        &self,
        _mtp: &Self::MtpHead,
        _hidden: &Array,
        _token: &Array,
        _positions: &Array,
        _cache: &mut MtpCache,
        _target: StreamOrDevice,
    ) -> Result<Option<MtpCandidateScores>> {
        Ok(None)
    }

    /// Restore a prefix already retained by a single-row verification forward.
    /// Models that need a separate capture pass use the normal replay path.
    fn try_restore_mtp_single_prefix_on(
        &self,
        _cache: &mut [LayerCache],
        _base: &[LayerCacheSnapshot],
        _accepted_len: usize,
        _target: StreamOrDevice,
    ) -> Result<bool> {
        Ok(false)
    }

    fn supports_mtp_accepted_prefix_restore(&self) -> bool {
        false
    }

    /// Whether several rows' MTP windows should open together. A model whose
    /// one-pass verification of several rows needs windows of equal width
    /// returns true; the scheduler then lets rows that finish their verified
    /// tokens first wait for the others instead of verifying alone, and
    /// narrows every row's drafts to the widest window
    /// [`Self::supports_exact_batched_speculative_verify`] accepts for the
    /// batch, where otherwise only the configured width is tried.
    fn mtp_windows_in_lockstep(&self) -> bool {
        false
    }

    /// The format of the prefix state this head's `cache` keeps when it is
    /// not dense K/V layers, which a saved prefix names in its key. `None`:
    /// the cache's dense layers are the whole state.
    fn mtp_prefix_state_format(&self, _mtp: &Self::MtpHead, _cache: &MtpCache) -> Option<String> {
        None
    }

    /// One row's state in the format [`Self::mtp_prefix_state_format`]
    /// names, as it stands after `main_len` prompt positions.
    fn mtp_prefix_state_for_row(
        &self,
        _mtp: &Self::MtpHead,
        _cache: &MtpCache,
        _row: usize,
        _main_len: i32,
    ) -> Result<Vec<Array>> {
        Err(anyhow!("this MTP head keeps no prefix state of its own"))
    }

    /// Replace one row with state [`Self::mtp_prefix_state_for_row`] wrote
    /// for `main_len` prompt positions. Validates everything first: on
    /// error the row is unchanged.
    fn restore_mtp_prefix_state_for_row(
        &self,
        _mtp: &Self::MtpHead,
        _cache: &mut MtpCache,
        _row: usize,
        _state: &[Array],
        _main_len: i32,
    ) -> Result<()> {
        Err(anyhow!("this MTP head keeps no prefix state of its own"))
    }

    fn supports_affine8_b4_mtp_exact_hot_path(
        &self,
        _batch_width: usize,
        _verify_width: usize,
    ) -> bool {
        false
    }

    fn begin_mtp_accepted_prefix_capture(&self, _cache: &mut [LayerCache]) -> Result<()> {
        Err(anyhow!(
            "{} does not support MTP accepted-prefix capture",
            std::any::type_name::<Self>()
        ))
    }

    fn restore_mtp_accepted_prefix_rows_on(
        &self,
        _cache: &mut [LayerCache],
        _snapshots: &[LayerCacheSnapshot],
        _accepted_lens: &[usize],
        _target: StreamOrDevice,
    ) -> Result<()> {
        Err(anyhow!(
            "{} does not support MTP accepted-prefix restore",
            std::any::type_name::<Self>()
        ))
    }

    fn discard_mtp_accepted_prefix_capture(&self, cache: &mut [LayerCache]) {
        for layer in cache {
            layer.discard_speculative_prefix_capture();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_forward_hidden_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array>;

    #[allow(clippy::too_many_arguments)]
    fn mtp_forward_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput>;
}

impl MtpSpeculativeModel for Qwen35Model {
    type MtpHead = Mtp;

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead> {
        Qwen35Model::load_mtp_head(self, loader)
    }

    fn make_mtp_cache(
        &self,
        mtp: &Self::MtpHead,
        batch: i32,
        cap: i32,
        dtype: Dtype,
    ) -> Result<MtpCache> {
        let layer_cfg = mtp.config().layer;
        MtpCache::new_with_cap(
            mtp.num_layers(),
            batch,
            layer_cfg.num_kv_heads,
            layer_cfg.head_dim,
            layer_cfg.head_dim,
            dtype,
            cap,
        )
    }

    fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen35Model::project_mtp_verify_hidden_on(self, hidden, target)
    }

    fn supports_mtp_accepted_prefix_restore(&self) -> bool {
        true
    }

    fn supports_affine8_b4_mtp_exact_hot_path(
        &self,
        batch_width: usize,
        verify_width: usize,
    ) -> bool {
        Qwen35Model::supports_affine8_b4_mtp_exact_hot_path(self, batch_width, verify_width)
    }

    fn begin_mtp_accepted_prefix_capture(&self, cache: &mut [LayerCache]) -> Result<()> {
        for layer in cache {
            layer.begin_speculative_prefix_capture()?;
        }
        Ok(())
    }

    fn restore_mtp_accepted_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[LayerCacheSnapshot],
        accepted_lens: &[usize],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.text().restore_dflash2_speculative_prefix_rows_on(
            cache,
            snapshots,
            accepted_lens,
            target,
        )
    }

    fn mtp_hidden_size(&self, mtp: &Self::MtpHead) -> i32 {
        mtp.config().hidden_size
    }

    fn mtp_hidden_dtype(&self, _mtp: &Self::MtpHead) -> Dtype {
        self.hidden_dtype()
    }

    fn mtp_forward_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput> {
        Qwen35Model::mtp_forward_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }

    fn mtp_forward_hidden_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen35Model::mtp_forward_hidden_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }
}

impl MtpSpeculativeModel for Qwen35MoeModel {
    type MtpHead = Qwen35MoeMtp;

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead> {
        Qwen35MoeModel::load_mtp_head(self, loader)
    }

    fn make_mtp_cache(
        &self,
        mtp: &Self::MtpHead,
        batch: i32,
        cap: i32,
        dtype: Dtype,
    ) -> Result<MtpCache> {
        let layer_cfg = mtp.config().layer;
        MtpCache::new_with_cap(
            mtp.num_layers(),
            batch,
            layer_cfg.num_kv_heads,
            layer_cfg.head_dim,
            layer_cfg.head_dim,
            dtype,
            cap,
        )
    }

    fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen35MoeModel::project_mtp_verify_hidden_on(self, hidden, target)
    }

    fn mtp_hidden_size(&self, mtp: &Self::MtpHead) -> i32 {
        mtp.config().hidden_size
    }

    fn mtp_hidden_dtype(&self, _mtp: &Self::MtpHead) -> Dtype {
        self.hidden_dtype()
    }

    fn mtp_forward_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput> {
        Qwen35MoeModel::mtp_forward_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }

    fn mtp_forward_hidden_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen35MoeModel::mtp_forward_hidden_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }
}

impl MtpSpeculativeModel for Qwen36MoeModel {
    type MtpHead = Qwen35MoeMtp;

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead> {
        Qwen36MoeModel::load_mtp_head(self, loader)
    }

    fn make_mtp_cache(
        &self,
        mtp: &Self::MtpHead,
        batch: i32,
        cap: i32,
        dtype: Dtype,
    ) -> Result<MtpCache> {
        let layer_cfg = mtp.config().layer;
        MtpCache::new_with_cap(
            mtp.num_layers(),
            batch,
            layer_cfg.num_kv_heads,
            layer_cfg.head_dim,
            layer_cfg.head_dim,
            dtype,
            cap,
        )
    }

    fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen36MoeModel::project_mtp_verify_hidden_on(self, hidden, target)
    }

    fn mtp_hidden_size(&self, mtp: &Self::MtpHead) -> i32 {
        mtp.config().hidden_size
    }

    fn mtp_hidden_dtype(&self, _mtp: &Self::MtpHead) -> Dtype {
        self.hidden_dtype()
    }

    fn mtp_forward_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput> {
        Qwen36MoeModel::mtp_forward_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }

    fn mtp_forward_hidden_on(
        &self,
        mtp: &Self::MtpHead,
        hidden_states: &Array,
        next_token_ids: &Array,
        position_ids: &Array,
        mask: Option<&Array>,
        mtp_cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        Qwen36MoeModel::mtp_forward_hidden_on(
            self,
            mtp,
            hidden_states,
            next_token_ids,
            position_ids,
            mask,
            mtp_cache,
            target,
        )
    }
}
