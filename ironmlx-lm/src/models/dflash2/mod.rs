//! DFlash2 auxiliary draft model.
//!
//! This module is intentionally independent from the existing MTP and
//! scheduler execution paths. It implements only the official
//! `DFlash2DraftModel` checkpoint contract used by the standalone DFlash2 CLI
//! engine.

mod attention;
mod block_attention;
pub mod chain;
mod config;
mod conv;
mod dspark;
pub use dspark::DSparkBlock;
mod layer;
mod model;
mod selector;
mod topk;

pub use config::{DFlash2Config, DFlash2TargetSpec};
pub use model::{
    DFlash2DraftCache, DFlash2DraftLane, DFlash2DraftModel, DFlash2DraftPrecision, DFlash2TreeSpec,
};

use mlx::{Array, StreamOrDevice};

use crate::core::cache::layer::LayerCache;
use crate::core::Loader;
use crate::nn::Linear;
use crate::Result;

const DFLASH2_DRAFT_QUANT_GROUP_SIZE: i32 = 64;

/// Whether a target cache of `cap` tokens suits a model of `max_positions`.
/// A context may fill every position, and its last verify window still writes
/// a whole window past the committed tokens before the rejected rows are
/// rolled back, so the capacity may exceed the positions by one window.
pub fn cache_capacity_fits(cap: i32, max_positions: u32) -> bool {
    let window = DFlash2DraftTree::MAX_NODES as i64 + 1;
    cap > 0 && i64::from(cap) <= i64::from(max_positions) + window
}

/// tf-v1 tree proposal profile (M5 profile setting
/// `IRONMLX_EXPERIMENTAL_DFLASH2_TREE_PROFILE=tf-v1`).
pub fn experimental_tree_profile() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        ironmlx_core::m5_profile::setting(ironmlx_core::m5_profile::settings::DFLASH2_TREE_PROFILE)
            .as_deref()
            == Some("tf-v1")
    })
}

/// M5 profile setting `DFLASH2_DRAFT_M5_RESIDENT` with the shared weight
/// layout on a GPU with the tensor unit.
pub(crate) fn m5_resident_requested() -> bool {
    static REQUESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUESTED.get_or_init(|| {
        ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_DRAFT_M5_RESIDENT,
        ) && crate::nn::shared_weight_layout::requested()
            && crate::nn::m5_affine4::tensor_unit_available()
    })
}

fn load_linear(loader: &Loader, prefix: &str, draft_bits: Option<i32>) -> Result<Linear> {
    // A quantized checkpoint settles the precision of every projection,
    // including the ones it leaves in BF16.
    let Some(bits) = draft_bits.filter(|_| loader.quant_meta().is_none()) else {
        let linear = Linear::from_loader(loader, prefix)?;
        // A packed checkpoint's parameters are FP32; the draft runs in BF16.
        return Ok(
            if crate::core::fractional_q4::declared(loader.config_raw_value())? {
                linear.in_activation_dtype()
            } else {
                linear
            },
        );
    };
    if !matches!(bits, 4 | 8) {
        anyhow::bail!("DFlash2 runtime draft quantization supports only 4 or 8 bits");
    }
    let weight = loader.tensor(&format!("{prefix}.weight"))?;
    let bias = loader.tensor_opt(&format!("{prefix}.bias")).cloned();
    let quantized = mlx::quantization::quantize(
        weight,
        Some(DFLASH2_DRAFT_QUANT_GROUP_SIZE),
        Some(bits),
        "affine",
        None,
    )?;
    if quantized.len() != 3 {
        anyhow::bail!(
            "DFlash2 affine quantization for {prefix} returned {} tensors, expected 3",
            quantized.len()
        );
    }
    mlx::transforms::eval(&[&quantized[0], &quantized[1], &quantized[2]])?;
    Ok(Linear::new_quant(
        quantized[0].clone(),
        quantized[1].clone(),
        Some(quantized[2].clone()),
        bias,
        DFLASH2_DRAFT_QUANT_GROUP_SIZE,
        bits,
    ))
}

/// What [`DFlash2Target::dflash2_start_verify_on`] computed ahead: the
/// target's own arrays, in its own order.
pub struct DFlash2VerifyStart(pub Vec<Array>);

/// Target-model output required by one DFlash2 draft/verify cycle.
/// Identity of one loaded model for state that belongs to the loaded instance
/// (for example measured DFlash2 window costs): it moves with the model
/// value, is shared by its clones, and is never the identity of a later load.
/// Holders of [`Self::downgrade`] can tell when the instance is gone.
#[derive(Debug, Clone, Default)]
pub struct DFlash2Instance(std::sync::Arc<()>);

impl DFlash2Instance {
    pub fn new() -> Self {
        Self::default()
    }

    /// A handle that does not keep the instance alive.
    pub fn downgrade(&self) -> std::sync::Weak<()> {
        std::sync::Arc::downgrade(&self.0)
    }
}

pub struct DFlash2TargetOutput {
    pub hidden: Array,
    pub context_hidden: Array,
}

/// Topologically ordered DFlash2 draft tree. Parents always precede children;
/// `-1` denotes a root candidate. The P2 execution path deliberately caps the
/// tree at fifteen nodes so path batching stays within the qualified B8/Q8
/// target envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
}

impl DFlash2DraftTree {
    pub const MAX_NODES: usize = 15;

    pub fn new(tokens: Vec<u32>, parents: Vec<i32>) -> Result<Self> {
        anyhow::ensure!(
            !tokens.is_empty() && tokens.len() == parents.len(),
            "DFlash2 draft tree requires equally sized non-empty token and parent lists"
        );
        anyhow::ensure!(
            tokens.len() <= Self::MAX_NODES,
            "DFlash2 draft tree has {} nodes, maximum is {}",
            tokens.len(),
            Self::MAX_NODES
        );
        for (node, &parent) in parents.iter().enumerate() {
            anyhow::ensure!(
                parent == -1 || (parent >= 0 && (parent as usize) < node),
                "DFlash2 draft tree parent {parent} must precede node {node}"
            );
        }
        Ok(Self { tokens, parents })
    }

    pub fn depths(&self) -> Vec<usize> {
        self.parents
            .iter()
            .enumerate()
            .map(|(node, &parent)| {
                if parent < 0 {
                    1
                } else {
                    let mut depth = 1;
                    let mut cursor = node;
                    while self.parents[cursor] >= 0 {
                        depth += 1;
                        cursor = self.parents[cursor] as usize;
                    }
                    depth
                }
            })
            .collect()
    }

    pub fn leaf_paths(&self) -> Vec<Vec<usize>> {
        let mut is_parent = vec![false; self.tokens.len()];
        for &parent in &self.parents {
            if parent >= 0 {
                is_parent[parent as usize] = true;
            }
        }
        let mut paths = Vec::new();
        for leaf in (0..self.tokens.len()).filter(|&node| !is_parent[node]) {
            let mut path = Vec::new();
            let mut cursor = leaf as i32;
            while cursor >= 0 {
                path.push(cursor as usize);
                cursor = self.parents[cursor as usize];
            }
            path.reverse();
            paths.push(path);
        }
        paths
    }
}

/// Resident target-cache cost charged for one request-local DFlash2 stream.
/// Hybrid targets must count only token-growing cache layers and report
/// recurrent/convolution state separately as fixed per-sequence storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2TargetCacheCost {
    pub bytes_per_token: usize,
    pub fixed_bytes_per_sequence: usize,
}

impl From<DFlash2TargetCacheCost> for crate::core::model::CacheCost {
    fn from(cost: DFlash2TargetCacheCost) -> Self {
        Self {
            bytes_per_token: cost.bytes_per_token,
            fixed_bytes_per_sequence: cost.fixed_bytes_per_sequence,
        }
    }
}

/// One target verification shape whose row-wise logits and state transitions
/// are certified against ordinary Q=1 decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DFlash2VerifyShape {
    pub batch_width: usize,
    pub verify_width: usize,
}

/// A model-family-specific execution pack for wide DFlash2 verification.
///
/// The pack is deliberately descriptive rather than a global feature flag:
/// callers can only select it through a target's certified capability
/// matrix.  This keeps the ordinary Q=1 path independent while making the
/// prepared quantized layout, attention route, transactional cache contract,
/// and graph-submission cadence part of the execution fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2LaneKernelPack {
    pub family: String,
    pub revision: u32,
    pub quant_bits: i32,
    pub quant_group_size: i32,
    pub max_lanes: usize,
    pub prepared_layout: String,
    pub attention_layout: String,
    pub state_layout: String,
    pub layer_submit_interval: usize,
}

impl DFlash2LaneKernelPack {
    pub fn supports(&self, batch_width: usize, verify_width: usize) -> bool {
        batch_width > 0
            && verify_width > 1
            && batch_width
                .checked_mul(verify_width)
                .is_some_and(|lanes| lanes <= self.max_lanes)
    }

    pub fn stable_fingerprint(&self) -> String {
        format!(
            "family={};revision={};quant=affine{}g{};max-lanes={};weights={};attention={};state={};submit={}",
            self.family,
            self.revision,
            self.quant_bits,
            self.quant_group_size,
            self.max_lanes,
            self.prepared_layout,
            self.attention_layout,
            self.state_layout,
            self.layer_submit_interval,
        )
    }
}

/// Target-side contract consumed by the DFlash2 scheduler. Keeping the
/// qualification matrix next to the target implementation prevents the actor
/// from inferring numerical safety from a configured block size alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2VerifyCapabilities {
    pub profile: String,
    pub row_bit_exact_qmm: bool,
    pub row_bit_exact_attention: bool,
    pub transactional_state_restore: bool,
    pub supported_shapes: Vec<DFlash2VerifyShape>,
    pub lane_kernel_pack: Option<DFlash2LaneKernelPack>,
    /// Largest flat draft tree (nodes, excluding the root) whose single B1
    /// tree verification and accepted-path commit the target certifies on
    /// its own, independent of a lane kernel pack. Zero disables it.
    pub flat_tree_max_nodes: usize,
    /// B>1 shapes are certified only for ragged rows (each request at its
    /// own cache offset, run through `ragged_rows_scope`); equal-length
    /// batched prefill and persistent equal-position tensor groups are not.
    pub ragged_rows_only: bool,
}

impl DFlash2VerifyCapabilities {
    pub fn supports(&self, batch_width: usize, verify_width: usize) -> bool {
        verify_width == 1
            || self.supported_shapes.contains(&DFlash2VerifyShape {
                batch_width,
                verify_width,
            })
    }

    pub fn stable_fingerprint(&self) -> String {
        let mut supported_shapes = self.supported_shapes.clone();
        supported_shapes.sort_by_key(|shape| (shape.batch_width, shape.verify_width));
        let shapes = supported_shapes
            .iter()
            .map(|shape| format!("b{}q{}", shape.batch_width, shape.verify_width))
            .collect::<Vec<_>>()
            .join(",");
        let lane_pack = self
            .lane_kernel_pack
            .as_ref()
            .map(DFlash2LaneKernelPack::stable_fingerprint)
            .unwrap_or_else(|| "none".to_owned());
        let flat_tree = if self.flat_tree_max_nodes > 0 {
            format!(";flat-tree={}", self.flat_tree_max_nodes)
        } else {
            String::new()
        };
        let ragged = if self.ragged_rows_only {
            ";batched=ragged-rows-only"
        } else {
            ""
        };
        format!(
            "profile={};qmm={};attention={};state={};shapes={shapes};lane-pack={lane_pack}{flat_tree}{ragged}",
            self.profile,
            self.row_bit_exact_qmm,
            self.row_bit_exact_attention,
            self.transactional_state_restore
        )
    }

    /// Whether any multi-row (B>1) verify shape is certified. Targets that
    /// certify only B1 must also keep prefill and proposal batching at B1.
    pub fn certifies_batched_execution(&self) -> bool {
        self.supported_shapes
            .iter()
            .any(|shape| shape.batch_width > 1)
    }

    /// Whether equal-length batched prefill and equal-position tensor groups
    /// may run (B>1 certified beyond ragged rows).
    pub fn certifies_tensor_batching(&self) -> bool {
        self.certifies_batched_execution() && !self.ragged_rows_only
    }

    pub fn max_draft_tokens(&self, batch_width: usize) -> Option<usize> {
        self.supported_shapes
            .iter()
            .filter(|shape| shape.batch_width == batch_width)
            .map(|shape| shape.verify_width.saturating_sub(1))
            .max()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2VerifyExecution {
    OrdinaryDecode,
    Speculative,
}

/// Explicit execution plan for one DFlash2 target window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2VerifyPlan {
    pub execution: DFlash2VerifyExecution,
    pub batch_width: usize,
    pub draft_tokens: usize,
    pub verify_width: usize,
}

impl DFlash2VerifyPlan {
    pub fn build(
        capabilities: &DFlash2VerifyCapabilities,
        batch_width: usize,
        draft_tokens: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            batch_width > 0,
            "DFlash2 verify batch width must be positive"
        );
        let verify_width = draft_tokens.saturating_add(1);
        if draft_tokens > 0 {
            anyhow::ensure!(
                capabilities.row_bit_exact_qmm
                    && capabilities.row_bit_exact_attention
                    && capabilities.transactional_state_restore,
                "DFlash2 verify profile {} does not provide the full row-exact execution contract",
                capabilities.profile
            );
            if let Some(pack) = capabilities.lane_kernel_pack.as_ref() {
                anyhow::ensure!(
                    pack.supports(batch_width, verify_width),
                    "DFlash2 lane pack {} revision {} cannot execute B{batch_width}/Q{verify_width}",
                    pack.family,
                    pack.revision,
                );
            }
        }
        anyhow::ensure!(
            capabilities.supports(batch_width, verify_width),
            "DFlash2 verify profile {} does not certify B{batch_width}/Q{verify_width}",
            capabilities.profile
        );
        Ok(Self {
            execution: if draft_tokens == 0 {
                DFlash2VerifyExecution::OrdinaryDecode
            } else {
                DFlash2VerifyExecution::Speculative
            },
            batch_width,
            draft_tokens,
            verify_width,
        })
    }
}

/// Cache geometry of a hybrid full-attention / GatedDeltaNet target. Dense
/// and MoE Qwen3.5-family targets share this cache layout; only their FFNs
/// differ, and FFNs hold no per-request cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DFlash2HybridCacheGeometry {
    pub layers: usize,
    pub full_attention_interval: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub linear_value_heads: usize,
    pub linear_key_heads: usize,
    pub linear_key_dim: usize,
    pub linear_value_dim: usize,
    pub linear_conv_kernel: usize,
}

impl DFlash2HybridCacheGeometry {
    /// BF16 K/V growth per token on full-attention layers, plus fixed BF16
    /// convolution and F32 recurrent state on linear-attention layers.
    pub(crate) fn cache_cost(self) -> DFlash2TargetCacheCost {
        let full_attention_layers = (1..=self.layers)
            .filter(|layer| layer % self.full_attention_interval == 0)
            .count();
        let linear_attention_layers = self.layers.saturating_sub(full_attention_layers);
        let bytes_per_token = full_attention_layers
            .saturating_mul(self.kv_heads)
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
            .saturating_mul(2);
        let conv_dim = self
            .linear_key_dim
            .saturating_mul(self.linear_key_heads)
            .saturating_mul(2)
            .saturating_add(
                self.linear_value_dim
                    .saturating_mul(self.linear_value_heads),
            );
        let conv_state_bytes = self
            .linear_conv_kernel
            .saturating_sub(1)
            .saturating_mul(conv_dim)
            .saturating_mul(2);
        let recurrent_state_bytes = self
            .linear_value_heads
            .saturating_mul(self.linear_value_dim)
            .saturating_mul(self.linear_key_dim)
            .saturating_mul(4);
        DFlash2TargetCacheCost {
            bytes_per_token,
            fixed_bytes_per_sequence: linear_attention_layers
                .saturating_mul(conv_state_bytes.saturating_add(recurrent_state_bytes)),
        }
    }
}

impl DFlash2TargetCacheCost {
    pub fn request_bytes(self, token_cap: usize) -> usize {
        token_cap
            .saturating_mul(self.bytes_per_token)
            .saturating_add(self.fixed_bytes_per_sequence)
    }
}

thread_local! {
    static CHUNK_WAIT_LEFT_TO_CALLER: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// While this lives, a prefill chunk's forward on this thread may return with
/// its last work submitted and not yet finished. Whoever holds it evaluates
/// what it keeps of the chunk before reading it, takes no boundary of the
/// chunk meanwhile, and has nothing else waiting for the GPU's time. A target
/// that waits all the same is correct.
pub struct ChunkWaitLeftToCaller(bool, std::marker::PhantomData<std::rc::Rc<()>>);

impl ChunkWaitLeftToCaller {
    pub fn enter() -> Self {
        Self(
            CHUNK_WAIT_LEFT_TO_CALLER.with(|flag| flag.replace(true)),
            std::marker::PhantomData,
        )
    }

    /// Whether the forward under way may leave its wait to its caller.
    pub fn held() -> bool {
        CHUNK_WAIT_LEFT_TO_CALLER.with(std::cell::Cell::get)
    }
}

impl Drop for ChunkWaitLeftToCaller {
    fn drop(&mut self) {
        CHUNK_WAIT_LEFT_TO_CALLER.with(|flag| flag.set(self.0));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2TargetForwardMode {
    /// Prompt ingestion; no speculative verify routing is active. Nothing
    /// reads a chunk's `hidden` but its last row, which may be all it holds.
    Prefill,
    /// One-token target-only decode used as the measured control path when
    /// speculative drafting is not currently profitable.
    OrdinaryDecode,
    /// Qualified batched greedy verify used by the P3 execution path.
    GreedyVerify,
    /// Position-stable target logits required by exact speculative sampling.
    SampledVerify,
}

impl DFlash2TargetForwardMode {
    pub(crate) fn is_verify(self) -> bool {
        matches!(self, Self::GreedyVerify | Self::SampledVerify)
    }

    pub(crate) fn requires_position_stability(self) -> bool {
        self.is_verify()
    }
}

/// One request's tree in a window that several share; the fields are the
/// arguments of [`DFlash2Target::dflash2_forward_window_on`].
pub struct DFlash2WindowLane<'a> {
    pub started: Option<DFlash2VerifyStart>,
    pub ids: Array,
    pub parents: &'a [i32],
    pub start: i32,
    pub cache: &'a mut [LayerCache],
}

/// Optional B1 verifier. Binding happens after both loaders have validated the pair.
/// The runtime passes only eligible linear greedy windows to this interface.
pub trait M1PagedVerify {
    fn bind(
        &self,
        target: &std::path::Path,
        draft_dir: &std::path::Path,
        draft: &DFlash2DraftModel,
    ) -> Result<()>;
    fn bound_to(&self, draft: &DFlash2DraftModel) -> bool;
    fn forward_m1(
        &self,
        mode: DFlash2TargetForwardMode,
        ids: &Array,
        positions: &Array,
        cache: &mut [LayerCache],
        captures: &[usize],
    ) -> Result<DFlash2TargetOutput>;
}

/// Narrow target capability required by DFlash2.
///
/// The trait is deliberately separate from `MtpSpeculativeModel`: DFlash2
/// captures several target layers and owns a different draft cache and
/// proposal distribution.
pub trait DFlash2Target: crate::core::Model {
    fn dflash2_m1_paged(&self) -> Option<&dyn M1PagedVerify> {
        None
    }

    /// Target fields the draft checkpoint must match.
    fn dflash2_target_spec(&self) -> DFlash2TargetSpec;
    /// Target-owned pair contract. The default preserves legacy shared RoPE;
    /// an architecture may override it only for a separately qualified pair.
    fn dflash2_validate_draft_config(&self, draft: &DFlash2Config) -> Result<()> {
        draft.validate()?;
        draft.ensure_target_compatible(&self.dflash2_target_spec())
    }

    fn dflash2_target_cache_cost(&self) -> DFlash2TargetCacheCost;

    fn dflash2_verify_capabilities(&self) -> DFlash2VerifyCapabilities;

    fn dflash2_execution_fingerprint(&self) -> String;

    /// Complete target state and drafter context have a qualified durable
    /// representation. Memory-only artifacts do not imply SSD qualification.
    fn dflash2_supports_durable_prefix(&self) -> bool {
        false
    }

    /// Before serving, run one target forward of every reachable verify
    /// width so kernel libraries are compiled outside scored requests.
    fn dflash2_prewarm(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Whether drafting runs its target logit projections on the row-stable
    /// affine4 arithmetic (`nn::rs4_qmm`) and greedy selection as one native
    /// dispatch. Both only change draft proposals; verification decides every
    /// committed token.
    fn dflash2_draft_fast_paths(&self) -> bool {
        false
    }

    /// Whether the drafter's affine4 projections run on the target's one-pass
    /// window kernels (`nn::m5_window`).
    fn dflash2_draft_window_kernels(&self) -> bool {
        false
    }

    /// Whether each single-request window picks its verify width from the
    /// drafter's path probabilities: for verifiers that take every width in
    /// one pass at a small cost per row.
    fn dflash2_path_width_policy(&self) -> bool {
        false
    }

    /// Tokens per prefill chunk of a prompt of `prompt_len` tokens, given the
    /// configured size. A target may take larger chunks where their working
    /// memory stays within what its load planned.
    fn dflash2_prefill_chunk_tokens(&self, configured: usize, _prompt_len: usize) -> usize {
        configured
    }

    /// Text positions `[3, 1, len]` of a prefill chunk.
    fn dflash2_prefill_positions(&self, start: i32, len: i32) -> Result<Array> {
        crate::core::model_input::build_position_ids(start, len)
    }

    /// Run the part of a verify that does not depend on its width over every
    /// proposal in `ids` (`[1, W]`), so the device works while the host picks
    /// the width; `parents` (`[W]` i32) names the row each row follows. Reads
    /// `cache` only. `None` where the verifier has no such part; a later
    /// verify of the same tokens may pass the result to
    /// [`Self::dflash2_forward_started_on`] or
    /// [`Self::dflash2_forward_window_on`].
    fn dflash2_start_verify_on(
        &self,
        _ids: &Array,
        _parents: &Array,
        _cache: &[LayerCache],
        _target: StreamOrDevice,
    ) -> Result<Option<DFlash2VerifyStart>> {
        Ok(None)
    }

    /// [`Self::dflash2_start_verify_on`] for the windows (`ids`, `parents`
    /// and `cache`) of requests whose verify may share a pass.
    fn dflash2_start_shared_verify_on(
        &self,
        windows: &[(&Array, &Array, &[LayerCache])],
        target: StreamOrDevice,
    ) -> Result<Vec<Option<DFlash2VerifyStart>>> {
        windows
            .iter()
            .map(|(ids, parents, cache)| self.dflash2_start_verify_on(ids, parents, cache, target))
            .collect()
    }

    /// [`Self::dflash2_forward_target_on`] for the first tokens of a started
    /// chain, with the same result.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_forward_started_on(
        &self,
        _start: DFlash2VerifyStart,
        ids: &Array,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        self.dflash2_forward_target_on(ids, positions, cache, captures, mode, target)
    }

    /// A request's stream has ended, however it ended: the target may drop
    /// what it kept between that request's windows.
    fn dflash2_request_ended(&self) {}

    /// Whether [`Self::dflash2_forward_window_on`] verifies proposal trees:
    /// the most rows of one, or 0.
    fn dflash2_window_tree_rows(&self) -> usize {
        0
    }

    /// Verify one request's proposals as a tree. Row 0 of `ids` is the last
    /// committed token, at position `start`; row `i` follows row
    /// `parents[i]`, whose arithmetic it continues as if their path had been
    /// decoded token by token. `cache` keeps its position until
    /// [`Self::dflash2_commit_tree_on`] picks a path. `started` may hold the
    /// first tokens' [`Self::dflash2_start_verify_on`].
    #[allow(clippy::too_many_arguments)]
    fn dflash2_forward_window_on(
        &self,
        _started: Option<DFlash2VerifyStart>,
        _ids: &Array,
        _parents: &[i32],
        _start: i32,
        _cache: &mut [LayerCache],
        _captures: &[usize],
        _target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        anyhow::bail!("target does not verify proposal trees in one window")
    }

    /// Most rows of a window whose rows each follow the one before, as a
    /// lookup chain's do with no tree beside them.
    fn dflash2_chain_window_rows(&self) -> usize {
        self.dflash2_window_tree_rows()
    }

    /// Whether a request's proposal tree may take, behind the drafter's rows,
    /// a chain of tokens that followed an earlier occurrence of its latest
    /// ones: a target whose windows cost about the same at any width.
    fn dflash2_lookup_rows(&self) -> bool {
        false
    }

    /// Most rows of a window that several requests' trees share, or 0 where
    /// each request takes its own [`Self::dflash2_forward_window_on`].
    fn dflash2_shared_window_rows(&self) -> usize {
        0
    }

    /// [`Self::dflash2_forward_window_on`] for several requests in one pass.
    /// The output holds the rows of every lane in turn, each with the bits of
    /// its own window.
    fn dflash2_forward_shared_window_on(
        &self,
        _lanes: &mut [DFlash2WindowLane<'_>],
        _captures: &[usize],
        _target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        anyhow::bail!("target does not share verification windows")
    }

    /// Draft-only projection onto a fixed subset of the target vocabulary:
    /// `(logits [.., N], token ids [N])`. `None` projects drafts onto the full
    /// vocabulary with [`Self::dflash2_project_draft_on`]. Verification is
    /// unaffected; a token outside the subset is only never proposed.
    /// `extra`: request tokens outside the subset (from
    /// [`Self::dflash2_draft_vocab_lacks`]) projected alongside it.
    fn dflash2_draft_vocab_project_on(
        &self,
        _hidden: &Array,
        _extra: &[u32],
        _target: StreamOrDevice,
    ) -> anyhow::Result<Option<(Array, Array)>> {
        Ok(None)
    }

    /// How this target's draft overstates its proposals, for the order a
    /// proposal tree grows in: `[A1, B1, A2, B2]` in thousandths, with
    /// logit(chance the target takes a proposal) = A + B logit(its
    /// probability), the first pair for proposals after the anchor and the
    /// second for the ones after those. `None` grows by the probabilities.
    fn dflash2_tree_chances(&self) -> Option<[i32; 4]> {
        None
    }

    /// Whether the tokens of an image take multi-axis positions, after which
    /// the text continues at a position of its own; otherwise every token's
    /// position is its index in the prompt.
    fn dflash2_multi_axis_images(&self) -> bool {
        true
    }

    /// Whether a prompt with nothing restored from a prefix cache prefills
    /// its last token with the chunk before it, as a prompt of several chunks
    /// and the rest of a restored one already do, rather than as one more
    /// step of its own. The first token then comes from that chunk's last
    /// row.
    fn dflash2_unsplit_cold_prefill(&self) -> bool {
        false
    }

    /// Whether a sampled request that asks for no seed draws its proposal
    /// trees from the draft's distribution and verifies them by recursive
    /// rejection sampling ([`chain::reject_window_on`]): more proposals are
    /// kept and every token is still a draw from the target's distribution,
    /// but the text then follows the windows, so a seeded request keeps the
    /// sampling that does not.
    fn dflash2_rejection_sampling(&self) -> bool {
        false
    }

    /// The widest top-k of a sampled request whose windows are picked on the
    /// device, and so verified as trees and together with other requests'.
    fn dflash2_window_top_k(&self) -> i32 {
        chain::WINDOW_TOP_K
    }

    /// `(first, specials)` where drafts of ordinary text can do with the
    /// first token ids: proposals take only ids below `first` when the recent
    /// text holds none from there up to `specials`. Verification is
    /// unaffected.
    fn dflash2_common_vocab(&self) -> Option<(u32, u32)> {
        None
    }

    /// [`Self::dflash2_project_draft_on`] for proposals from the ids below
    /// [`Self::dflash2_common_vocab`]'s first bound.
    fn dflash2_project_common_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        self.dflash2_project_draft_on(hidden, target)
    }

    /// Logits of a drafter's hidden states through this target's LM head.
    /// Targets that transform their head's output before sampling override it
    /// where drafters are trained on the head alone.
    fn dflash2_project_draft_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        self.dflash2_project_hidden_on(hidden, target)
    }

    /// Whether drafts use a draft vocabulary that lacks `token`.
    fn dflash2_draft_vocab_lacks(&self, _token: u32) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Whether the runtime may choose this target's linear draft budget with
    /// the DFlash2 window-cost policy instead of the shared Qwen MTP policy.
    /// Q1-chain verifiers calibrate the ordinary baseline and a narrow
    /// window before paying for a wide speculative probe.
    fn dflash2_sequential_verify_cost(&self) -> bool {
        false
    }

    /// Width including the anchor before a B1 verify needs a second pass.
    /// Most verifiers have no such discontinuity in their supported range.
    fn dflash2_verify_tile_width(&self) -> Option<usize> {
        None
    }

    fn dflash2_window_cost_budget_policy(&self) -> bool {
        false
    }

    /// Whether grouped paged execution can compare ordinary and draft costs.
    fn dflash2_group_cost_policy(&self) -> bool {
        false
    }

    /// Identity of this loaded target, when it keeps state across requests
    /// keyed by the loaded instance.
    fn dflash2_instance(&self) -> Option<&DFlash2Instance> {
        None
    }

    /// Whether greedy drafts use [`Self::dflash2_draft_vocab_project_on`], so
    /// the drafter records the request tokens that vocabulary lacks.
    fn dflash2_draft_vocab_enabled(&self) -> anyhow::Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash2_forward_tree_on(
        &self,
        _input_ids: &Array,
        _parents: &[i32],
        _start: i32,
        _cache: &mut [LayerCache],
        _target_layer_ids: &[usize],
        _target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        anyhow::bail!("target does not support experimental flat trees")
    }
    fn dflash2_commit_tree_on(
        &self,
        _cache: &mut [LayerCache],
        _snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        _rows: &[i32],
        _target: StreamOrDevice,
    ) -> Result<()> {
        anyhow::bail!("target does not support experimental flat tree commits")
    }

    fn dflash2_embed_on(&self, input_ids: &Array, target: StreamOrDevice) -> Result<Array>;

    /// Whether requests may carry images: the checkpoint has a vision
    /// encoder, resident or loaded on first use ([`Self::dflash2_load_vision`]).
    fn dflash2_supports_images(&self) -> bool {
        false
    }

    /// Makes the vision encoder resident if it is not yet, on the calling
    /// thread; `true` when this call loaded it, after `on_loaded` saw the
    /// loader whose tensors it holds. It stays resident.
    fn dflash2_load_vision(&self, _on_loaded: &dyn Fn(&crate::core::Loader)) -> Result<bool> {
        anyhow::bail!("target does not support image inputs")
    }

    /// Vision encoder rows `[N, hidden]` of a request's images, in order.
    fn dflash2_vision_embeds_on(
        &self,
        _pixel_values: &[Array],
        _grid_thw: &[(i32, i32, i32)],
        _target: StreamOrDevice,
    ) -> Result<Array> {
        anyhow::bail!("target does not support image inputs")
    }

    /// A [`DFlash2TargetForwardMode::Prefill`] forward whose image-pad tokens
    /// (`image_token_id`) take the rows of `image_embeds` in order; every
    /// other token is embedded as in [`Self::dflash2_forward_target_on`].
    #[allow(clippy::too_many_arguments)]
    fn dflash2_forward_target_vl_on(
        &self,
        _input_ids: &Array,
        _image_embeds: &Array,
        _image_token_id: i32,
        _position_ids: &Array,
        _cache: Option<&mut [LayerCache]>,
        _target_layer_ids: &[usize],
        _target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        anyhow::bail!("target does not support image inputs")
    }

    /// Position IDs for a single linear verification window. The caller
    /// includes the multimodal RoPE delta in the starting position.
    fn dflash2_verify_positions(&self, start: i32, len: i32) -> anyhow::Result<Array> {
        crate::core::model_input::build_position_ids(start, len)
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash2_forward_target_on(
        &self,
        input_ids: &Array,
        position_ids: &Array,
        cache: Option<&mut [LayerCache]>,
        target_layer_ids: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput>;

    /// Device half of a per-row commit from GPU accepted counts (`[B]`
    /// int32); `None` when unsupported. One flag per layer for
    /// [`Self::dflash2_finish_target_rows_on`].
    fn dflash2_commit_target_rows_device_on(
        &self,
        _cache: &mut [LayerCache],
        _counts: &Array,
        _target: StreamOrDevice,
    ) -> Result<Option<Vec<bool>>> {
        Ok(None)
    }

    /// Host half of a per-row commit started on the device.
    fn dflash2_finish_target_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        _device_done: &[bool],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.dflash2_restore_target_prefix_rows_on(cache, snapshots, accepted_lens, target)
    }

    fn dflash2_restore_target_prefix_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_len: usize,
        target: StreamOrDevice,
    ) -> Result<()>;

    fn dflash2_restore_target_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        target: StreamOrDevice,
    ) -> Result<()>;

    fn dflash2_project_hidden_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array>;
}

pub use config::{DFlash2Parameters, DFlash2RopeParameters};

#[cfg(test)]
mod tests {
    use super::{
        DFlash2DraftTree, DFlash2TargetForwardMode, DFlash2VerifyCapabilities,
        DFlash2VerifyExecution, DFlash2VerifyPlan, DFlash2VerifyShape,
    };

    #[test]
    fn draft_tree_validates_topology_and_materializes_leaf_paths() {
        let tree = DFlash2DraftTree::new(vec![10, 20, 30, 40, 50], vec![-1, -1, 0, 0, 2])
            .expect("valid tree");
        assert_eq!(tree.depths(), vec![1, 1, 2, 2, 3]);
        assert_eq!(tree.leaf_paths(), vec![vec![1], vec![0, 3], vec![0, 2, 4]]);

        assert!(DFlash2DraftTree::new(vec![], vec![]).is_err());
        assert!(DFlash2DraftTree::new(vec![1], vec![0]).is_err());
        assert!(DFlash2DraftTree::new(vec![1, 2], vec![-1, 2]).is_err());
        assert!(DFlash2DraftTree::new(
            (0..=DFlash2DraftTree::MAX_NODES as u32).collect(),
            std::iter::once(-1)
                .chain(0..DFlash2DraftTree::MAX_NODES as i32)
                .collect(),
        )
        .is_err());
    }

    #[test]
    fn every_verify_mode_requires_position_stability() {
        assert!(!DFlash2TargetForwardMode::Prefill.is_verify());
        assert!(!DFlash2TargetForwardMode::Prefill.requires_position_stability());
        assert!(!DFlash2TargetForwardMode::OrdinaryDecode.is_verify());
        assert!(!DFlash2TargetForwardMode::OrdinaryDecode.requires_position_stability());

        for mode in [
            DFlash2TargetForwardMode::GreedyVerify,
            DFlash2TargetForwardMode::SampledVerify,
        ] {
            assert!(mode.is_verify());
            assert!(mode.requires_position_stability());
        }
    }

    #[test]
    fn verify_plan_requires_a_certified_shape_but_always_allows_q1() {
        let capabilities = DFlash2VerifyCapabilities {
            profile: "test".into(),
            row_bit_exact_qmm: true,
            row_bit_exact_attention: true,
            transactional_state_restore: true,
            supported_shapes: vec![DFlash2VerifyShape {
                batch_width: 2,
                verify_width: 4,
            }],
            lane_kernel_pack: None,
            flat_tree_max_nodes: 0,
            ragged_rows_only: false,
        };
        let ordinary = DFlash2VerifyPlan::build(&capabilities, 7, 0).unwrap();
        assert_eq!(ordinary.execution, DFlash2VerifyExecution::OrdinaryDecode);
        assert_eq!(ordinary.verify_width, 1);
        assert!(DFlash2VerifyPlan::build(&capabilities, 2, 3).is_ok());
        assert!(DFlash2VerifyPlan::build(&capabilities, 2, 4).is_err());
        assert_eq!(
            capabilities.stable_fingerprint(),
            "profile=test;qmm=true;attention=true;state=true;shapes=b2q4;lane-pack=none"
        );

        let mut incomplete = capabilities;
        incomplete.transactional_state_restore = false;
        assert!(DFlash2VerifyPlan::build(&incomplete, 2, 3).is_err());
        assert!(DFlash2VerifyPlan::build(&incomplete, 7, 0).is_ok());
        assert_eq!(incomplete.max_draft_tokens(2), Some(3));
        assert_eq!(incomplete.max_draft_tokens(1), None);
    }
}
