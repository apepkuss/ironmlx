//! `ironmlx serve` — boot HTTP server with OpenAI + Anthropic compatibility.

use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context};
use clap::Args;

use super::dflash2_target::DFlash2TargetFamily;
use super::KvQuantArg;
use crate::Result;
use ironmlx_lm::core::speculative_model::MtpSpeculativeModel;
use ironmlx_lm::core::vision::DenseVlMethods;
use ironmlx_lm::models::dflash2::DFlash2Target;
use ironmlx_runtime::core::cache::prefix_store::DEFAULT_PAGED_PREFIX_CACHE_BLOCK_SIZE;
use ironmlx_runtime::core::engine_pool::LoadStageTimer;
use ironmlx_runtime::core::engine_state::{
    build_mtp_app_state, build_plain_app_state, build_prompt_lookup_app_state,
};
use ironmlx_runtime::core::load_registry::{
    LoadBegin, LoadHandle, LoadKind, LoadObserver, LoadRegistry, LoadStage, LoadTracker,
    LoadTriggerKind, LoadVariant, WeightComponent,
};
use ironmlx_runtime::core::process_memory::StaticMemoryEstimate;
use ironmlx_runtime::core::runtime_metrics::{MemorySampling, ModelMode, RuntimeMetricsHub};
use {
    crate::server, ironmlx_lm::core::loader::Loader, ironmlx_lm::core::model::Model,
    ironmlx_lm::core::tokenizer::Tokenizer,
};
use {
    ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeContext,
    ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeProfile,
};
use {
    ironmlx_runtime::core::scheduler_profile_store::detect_scheduler_profile_hardware_label,
    ironmlx_runtime::core::scheduler_profile_store::SchedulerProfileStore,
};

const DEFAULT_DFLASH2_TENSOR_BATCH_MAX_WIDTH: usize = 4;
const DEFAULT_PAGED_PREFIX_CACHE_DIR: &str = "~/.ironmlx/cache/paged_prefix_cache";

#[derive(Args, Clone, Debug)]
pub struct ServeArgs {
    /// Local directory containing config.json + model.safetensors + tokenizer.json.
    /// HF repo-id resolution is deferred to a future phase; pass a local path for now.
    #[arg(long, conflicts_with = "model_manifest")]
    pub model: Option<String>,

    /// Stable public identifier for single-model serving. When omitted, the
    /// value passed to --model remains the public identifier.
    #[arg(
        long = "model-id",
        requires = "model",
        conflicts_with = "model_manifest"
    )]
    pub model_id: Option<String>,

    /// JSON manifest describing one or more model engines for runtime routing.
    #[arg(long = "model-manifest", conflicts_with = "model")]
    pub model_manifest: Option<PathBuf>,

    /// Directory containing persistent voice profiles and managed reference audio.
    /// Defaults to <data-root>/audio/voices (~/.ironmlx/audio/voices).
    #[arg(long = "voice-profile-dir")]
    pub voice_profile_dir: Option<PathBuf>,

    /// Maximum number of models that may stay loaded in App / dynamic EnginePool mode.
    #[arg(
        long = "max-loaded-models",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub max_loaded_models: Option<usize>,

    /// Automatically unload loaded lazy models after this many idle minutes.
    /// Pass `0` to disable automatic unloading.
    #[arg(long = "model-ttl-minutes")]
    pub model_ttl_minutes: Option<u64>,

    /// Total MLX active memory guardrail in GiB. A Flash-graph model plans its
    /// load under it, alone (with or without DFlash2) or beside the models
    /// already loaded. Any other model is refused when its weights, with those
    /// of its draft model and of the models already loaded, pass it. If
    /// omitted, no explicit total memory limit is applied.
    #[arg(
        long = "memory-limit-total-gb",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub memory_limit_total_gb: Option<usize>,

    /// Loaded model weight guardrail in GiB: the weights of all loaded models
    /// together, without KV cache or runtime overhead, which
    /// --memory-limit-total-gb includes. A Flash-graph model plans its weights
    /// under it as well. If omitted, no explicit model-only memory limit is
    /// applied.
    #[arg(
        long = "memory-limit-model-gb",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub memory_limit_model_gb: Option<usize>,

    /// Bind port.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Bind host.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Network exposure mode. Local mode only accepts a loopback --host.
    #[arg(long, value_enum, default_value = "local")]
    pub network_mode: server::security::NetworkMode,

    /// Concrete LAN interface address used by LAN mode. Wildcard addresses are rejected.
    #[arg(long, requires = "security_bootstrap_stdin")]
    pub lan_host: Option<IpAddr>,

    /// Read the API-key digest and TLS material as one JSON object from stdin.
    #[arg(long, default_value_t = false)]
    pub security_bootstrap_stdin: bool,

    #[arg(skip)]
    pub(crate) network_config: Option<server::security::ServerNetworkConfig>,

    /// Prefill chunk size — max tokens per prefill forward call. `0`
    /// disables chunking (single-shot forward over the whole prompt).
    /// Intermediate chunks update the cache only; the last chunk runs
    /// the full forward + lm_head. Defaults to `2048` unless supplied by
    /// `--scheduler-profile`. Qwen4 MoE may take a smaller chunk to
    /// keep its experts in memory.
    #[arg(long)]
    pub prefill_chunk_size: Option<usize>,

    /// Maximum concurrent in-flight requests (Scheduler slot count).
    /// Requests beyond this limit go to the admission queue. Default `1`
    /// optimizes single-request prefill / decode by avoiding [B,T_max]-padded
    /// MoE compute when only one slot is occupied; pass `--max-sequences N > 1` to
    /// enable concurrent multi-request batching. `0` rejected at startup
    /// because Scheduler with zero slots cannot admit any request.
    #[arg(
        long = "max-sequences",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub b_max: Option<usize>,

    /// Admission-window deadline in milliseconds. After the first
    /// admit in a batch arrives, additional admits are absorbed until
    /// this deadline expires or the batch saturates at b_max.
    /// Defaults to `5` unless supplied by `--scheduler-profile`.
    #[arg(long)]
    pub admission_deadline_ms: Option<u64>,

    /// Capacity of the FIFO admission queue. Requests received while
    /// the scheduler is saturated are parked here. `0` disables queueing
    /// (immediate Err on saturation — mirrors pre-3d behavior).
    /// Defaults to `32` unless supplied by `--scheduler-profile`.
    #[arg(long)]
    pub admission_queue_max: Option<usize>,

    /// Maximum allowed `prompt_len + max_new_tokens` per request. Capped
    /// further at the model's `max_position_embeddings` (Qwen3.5-4B: 262144).
    /// Requests beyond this return HTTP 413 Payload Too Large. B1-p2.3f.
    /// Defaults to `32768` unless supplied by `--scheduler-profile`.
    #[arg(long)]
    pub max_cache_cap: Option<usize>,

    /// Most pixels an input image is resized to, within the model's own
    /// processor limit (Qwen3.x: 16,777,216). Each 32x32 pixels becomes one
    /// image token. Defaults to 4,194,304 (4096 image tokens); Qwen4 MoE
    /// defaults to 8,388,608.
    #[arg(long = "max-image-pixels", value_parser = clap::value_parser!(i32).range(1..))]
    pub max_image_pixels: Option<i32>,

    /// Maximum chunk size used by rolling mid-admit while decode rows are active.
    /// Smaller values protect decode cadence under concurrent long-prompt admission;
    /// larger values can reduce queued-request TTFT at the cost of longer decode gaps.
    /// Defaults to `256` unless supplied by `--scheduler-profile`.
    #[arg(long, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub decode_cadence_mid_chunk_cap: Option<usize>,

    /// Runtime scheduler profile exported by `scheduler-autotune select --write-profile`.
    #[arg(long)]
    pub scheduler_profile: Option<PathBuf>,

    /// Print scheduler/autotune diagnostics and recommendations at startup.
    /// Diagnose-only: this does not change any runtime parameter.
    #[arg(long, default_value_t = false)]
    pub scheduler_autotune_report: bool,

    /// Optional local MTP/drafter model directory. When set, greedy or exact
    /// sampled speculative decoding is enabled for supported Qwen, Gemma4 and Inkling models.
    #[arg(long = "mtp-model-dir")]
    pub mtp_model_dir: Option<PathBuf>,

    /// Maximum MTP draft tokens per speculative window. If omitted, ironmlx
    /// picks a model-aware default from local benchmark policy.
    #[arg(long = "mtp-draft-tokens")]
    pub mtp_draft_tokens: Option<usize>,

    /// Official DFlash2 draft checkpoint directory. Selects the isolated
    /// DFlash2 actor for text and qualified image requests.
    #[arg(long = "dflash2-model-dir")]
    pub dflash2_model_dir: Option<PathBuf>,

    /// DFlash2 proposal block width. When omitted, use the checkpoint width up
    /// to the qualified Q8 default. Widths above 8 explicitly opt into the Q16
    /// B1 lane and require a compatible draft checkpoint.
    #[arg(long = "dflash2-block-size")]
    pub dflash2_block_size: Option<usize>,

    /// Runtime affine quantization for the official BF16 DFlash2 draft.
    /// Pass 0 to keep the draft in BF16. Default: 4; Flash-Next defaults to BF16 (0) and requires it. Qwen3.6 MoE
    /// targets support 4 and 0 (BF16) only.
    #[arg(long = "dflash2-draft-bits")]
    pub dflash2_draft_bits: Option<i32>,

    /// Maximum nodes in the B1 best-first DFlash2 draft tree. Zero keeps the
    /// stable linear path; values up to 15 reserve target lanes for tree paths.
    /// Default: 15 with an active M5 DFlash2 profile on a Qwen3.8 dense
    /// target, otherwise 0 (including Qwen3.6 MoE targets).
    #[arg(long = "dflash2-tree-max-nodes")]
    pub dflash2_tree_max_nodes: Option<usize>,

    /// DFlash2 serving profile for Apple GPU generation 17+ (M5). `auto`
    /// enables the qualified M5 settings (tensor-unit affine4 kernels, flat
    /// tree, fixed draft budget, linear batching under load, prefill
    /// kernels) when the GPU supports them; each feature still falls back
    /// when its quantization, shape or request checks do not hold. Those
    /// settings belong to Qwen3.8 dense targets; Qwen3.6 MoE targets use
    /// their own table (tensor-unit affine4 expert and projection kernels,
    /// batched drafting and verify, NAX attention and split-K verify for
    /// long prompts; the startup log's `effective_settings` shows what is
    /// on). Flash-Next uses its own group-32 profile with batched drafting and request-private verification; it does not inherit the Dense/MoE weight layouts. `off` keeps the generic defaults.
    #[arg(
        long = "m5-dflash2-profile",
        default_value = "auto",
        value_parser = parse_m5_profile_mode
    )]
    pub m5_dflash2_profile: ironmlx_core::m5_profile::M5ProfileMode,

    /// Opt-in M1 Pro/Max Qwen3.8 affine4 GPU plan. ANE is not used.
    #[arg(long = "m1-profile", default_value = "off", value_parser = parse_m1_profile_mode)]
    pub m1_profile: ironmlx_core::m1_profile::M1ProfileMode,

    /// Opt in to B1 paged verification on qualified M1 Pro Qwen4 + DFlash2 pairs.
    #[arg(long = "qwen4-m1-dflash2", default_value = "off", value_parser = parse_m1_profile_mode)]
    pub qwen4_m1_dflash2: ironmlx_core::m1_profile::M1ProfileMode,

    /// Neural Engine use, independent of the M5 DFlash2 profile. On qualified
    /// Apple M5 Max machines, `auto` accelerates eligible full 2048-token
    /// prefill chunks of Qwen3.8-27B affine4/group64 models in ordinary and
    /// DFlash2 inference. `off` keeps all computation on the GPU.
    #[arg(long = "ane", default_value = "auto", value_parser = parse_ane_mode)]
    pub ane: ironmlx_core::m5_profile::AneMode,

    /// Use versioned position-keyed sampling for DFlash2 requests. This changes
    /// same-seed output and is never enabled by default.
    #[arg(long = "dflash2-position-keyed-sampling", default_value_t = false)]
    pub dflash2_position_keyed_sampling: bool,

    /// Maximum number of compatible DFlash2 requests combined into one tensor
    /// verification group. The effective width is also capped by
    /// --max-sequences. If omitted, the certified default is 4; pass 1 to
    /// disable cross-request tensor batching while retaining actor concurrency.
    #[arg(
        long = "dflash2-tensor-batch-max-width",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub dflash2_tensor_batch_max_width: Option<usize>,

    /// Enable request-local greedy or exact sampled prompt lookup speculative decoding.
    #[arg(long = "prompt-lookup", default_value_t = false)]
    pub prompt_lookup: bool,

    /// Reuse immutable histories from normally completed requests in this
    /// model-engine trust domain. The server must not mix untrusted tenants.
    #[arg(long = "prompt-lookup-cross-request", default_value_t = false)]
    pub prompt_lookup_cross_request: bool,

    /// Minimum n-gram length considered by --prompt-lookup.
    #[arg(long = "prompt-lookup-min-ngram")]
    pub prompt_lookup_min_ngram: Option<usize>,

    /// Maximum n-gram length considered by --prompt-lookup.
    #[arg(long = "prompt-lookup-max-ngram")]
    pub prompt_lookup_max_ngram: Option<usize>,

    /// Maximum copied draft tokens per PromptLookup verification window.
    #[arg(long = "prompt-lookup-max-draft-tokens")]
    pub prompt_lookup_max_draft_tokens: Option<usize>,

    /// Per-request committed-token history retained by PromptLookup.
    #[arg(long = "prompt-lookup-history-window-tokens")]
    pub prompt_lookup_history_window_tokens: Option<usize>,

    /// Maximum distinct n-gram keys retained per request.
    #[arg(long = "prompt-lookup-max-index-entries")]
    pub prompt_lookup_max_index_entries: Option<usize>,

    /// KV cache quantization used by attention reads: none, turbo3, turbo4, or k3v4.
    #[arg(long = "kv-quant", value_enum, default_value = "none")]
    pub(crate) kv_quant: KvQuantArg,

    /// Enable paged SSD prefix cache under this directory. Without --kv-quant,
    /// this also switches full-attention KV caches to paged storage and decode
    /// to the paged attention kernel when supported. Flash persists its complete
    /// prefix state in ordinary and DFlash2 inference. With --active-kv-offload,
    /// Flash reads selected historical KV blocks from bounded SSD storage.
    /// With TurboQuant, runtime
    /// K/V stays quantized while prefix cache entries are persisted as packed
    /// TurboQuant tensors. When passed without a value, defaults to
    /// <data-root>/cache/paged_prefix_cache (~/.ironmlx/cache/paged_prefix_cache).
    /// Without this option, --prefix-lru-cache-max-bytes alone keeps prefixes
    /// in memory only and nothing is written to disk.
    /// With --dflash2-model-dir the directory only adds a disk store behind
    /// the in-memory prefix cache (--prefix-lru-cache-max-bytes, required):
    /// K/V stays dense and the decode kernels are unchanged.
    #[arg(
        long = "paged-prefix-cache-dir",
        num_args = 0..=1,
        default_missing_value = DEFAULT_PAGED_PREFIX_CACHE_DIR
    )]
    pub paged_prefix_cache_dir: Option<PathBuf>,

    /// Tokens per physical K/V page for --paged-prefix-cache-dir.
    #[arg(long = "paged-prefix-cache-block-size", default_value_t = DEFAULT_PAGED_PREFIX_CACHE_BLOCK_SIZE)]
    pub paged_prefix_cache_block_size: i32,

    /// Maximum physical pages per full-attention layer cache. If omitted,
    /// defaults to ceil(b_max * max_cache_cap / block_size).
    #[arg(long = "paged-prefix-cache-max-pages")]
    pub paged_prefix_cache_max_pages: Option<i32>,

    /// Maximum SSD prefix cache directory size in GiB. If omitted, the SSD
    /// directory is not pruned by size. With --dflash2-model-dir the limit
    /// applies to the DFlash2 store inside the directory.
    #[arg(long = "ssd-prefix-cache-max-gb")]
    pub ssd_prefix_cache_max_gb: Option<usize>,

    /// Treat --ssd-prefix-cache-max-gb as an automatic starting size.
    /// Adapt to the active models and available space on the cache volume.
    #[arg(long, requires_all = ["ssd_prefix_cache_max_gb", "paged_prefix_cache_dir"])]
    pub ssd_prefix_cache_auto: bool,

    /// Flash prefix persistence: auto (default) writes in the background with a
    /// hardware-adaptive memory budget, so replies do not wait for the disk;
    /// sync waits for the durable commit. Cache enable settings still apply.
    #[arg(long = "prefix-save-mode", default_value = "auto")]
    pub prefix_save_mode: ironmlx_runtime::core::cache::prefix_save::PrefixSaveMode,

    /// Maximum bytes for the in-process cross-request prefix LRU cache. Disabled
    /// by default. Alone it is a memory-only prefix cache; add
    /// --paged-prefix-cache-dir to also keep prefixes on SSD. Ordinary/MTP
    /// serving stores K/V in pages either way; DFlash2 keeps K/V dense.
    #[arg(long = "prefix-lru-cache-max-bytes")]
    pub prefix_lru_cache_max_bytes: Option<usize>,

    /// Enable experimental Active KV Cache offload. Eligible decode requests may
    /// still be parked to SSD when the scheduler is full; paged full-attention
    /// KV caches also use transparent hot/cold page residency so older decode
    /// pages can be offloaded and streamed back in chunks during attention.
    /// Flash-Next and Qwen4 MoE page selected sparse KV history only when
    /// holding it in memory would move experts to SSD, leave the M5 path or
    /// lower concurrency; indexer and recurrent state remain in RAM. Disposable
    /// active pages do not resume a request after a process crash.
    #[arg(long = "active-kv-offload", default_value_t = false)]
    pub active_kv_offload: bool,

    /// Directory used by --active-kv-offload for temporary request KV payloads.
    /// Defaults to <data-root>/cache/active_kv_offload (~/.ironmlx/cache/active_kv_offload)
    /// when offload is enabled.
    #[arg(long = "active-kv-offload-dir")]
    pub active_kv_offload_dir: Option<PathBuf>,

    /// Keep the loaded weights GPU-resident, so that macOS cannot compress
    /// them between requests when memory is tight (generation would slow
    /// several times over while they are decompressed again). `auto`: when
    /// the weights are at most two thirds of the device's recommended working
    /// set. `on`: whatever their size. `off`: never. Resident memory cannot
    /// be compressed or swapped, so it is taken from the rest of the machine.
    /// Qwen4 MoE and Flash-Next hold their text weights with a lease that is
    /// withdrawn under memory pressure instead: `auto` keeps it while every
    /// expert is in memory and everything resident fits the working set.
    #[arg(long = "resident-weights", default_value = "auto")]
    pub resident_weights: ironmlx_runtime::core::resident_weights::ResidentWeightsMode,

    /// How a model with an n-gram embedding table holds it: `resident` keeps
    /// it in memory, `stream` reads its rows from the checkpoint on demand.
    /// Defaults to stream where the model runs on its M5 path, which reads
    /// the rows without slowing a request, and otherwise to resident when
    /// the table is at most a fifth of the machine's memory. A resident table that does not fit beside the rest
    /// of the model is streamed for that load, with a warning.
    #[arg(long = "ngram-table")]
    pub ngram_table: Option<ironmlx_lm::core::residency::NgramTableMode>,

    #[command(flatten)]
    pub request_defaults: RequestDefaultArgs,
}

/// What a request to the `--model` server gets for the fields it leaves out.
#[derive(Debug, Clone, Default, PartialEq, clap::Args)]
pub struct RequestDefaultArgs {
    /// Temperature of requests that set none; 0 is greedy. Qwen4 otherwise
    /// takes the sampling defaults of its generation_config.json.
    #[arg(long = "default-temperature")]
    pub temperature: Option<f32>,
    /// Top-p of requests that set none.
    #[arg(long = "default-top-p")]
    pub top_p: Option<f32>,
    /// Top-k of requests that set none.
    #[arg(long = "default-top-k")]
    pub top_k: Option<i32>,
    /// Repetition penalty of requests that set none.
    #[arg(long = "default-repetition-penalty")]
    pub repetition_penalty: Option<f32>,
    /// Output tokens of requests that set no limit.
    #[arg(long = "default-max-output-tokens")]
    pub max_output_tokens: Option<usize>,
}

impl RequestDefaultArgs {
    fn sampling(&self) -> ironmlx_runtime::core::runtime_config::SamplingDefaults {
        ironmlx_runtime::core::runtime_config::SamplingDefaults {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            repetition_penalty: self.repetition_penalty,
        }
    }

    /// The ranges the App saves these in.
    fn validate(&self) -> Result<()> {
        let ok = |value: Option<f32>, valid: fn(f32) -> bool| value.is_none_or(valid);
        anyhow::ensure!(
            ok(self.temperature, |t| t.is_finite() && t >= 0.0),
            "--default-temperature must be finite and at least 0"
        );
        anyhow::ensure!(
            ok(self.top_p, |p| p > 0.0 && p <= 1.0),
            "--default-top-p must be in (0, 1]"
        );
        anyhow::ensure!(
            self.top_k.is_none_or(|k| k > 0),
            "--default-top-k must be greater than zero"
        );
        anyhow::ensure!(
            ok(self.repetition_penalty, |p| p.is_finite() && p > 0.0),
            "--default-repetition-penalty must be finite and greater than zero"
        );
        anyhow::ensure!(
            self.max_output_tokens.is_none_or(|tokens| tokens > 0),
            "--default-max-output-tokens must be greater than zero"
        );
        Ok(())
    }
}

impl ServeArgs {
    pub(crate) fn resolved_network_config(&self) -> Result<server::security::ServerNetworkConfig> {
        self.network_config
            .clone()
            .context("server network configuration was not initialized")
    }
}

pub(crate) fn resolve_paged_prefix_cache_config(
    args: &ServeArgs,
    scheduler_config: SchedulerServeConfig,
    model_id: &str,
) -> Result<Option<ironmlx_runtime::core::cache::prefix_store::PagedPrefixCacheConfig>> {
    // The directory adds the SSD store; the in-memory prefix cache alone
    // still needs paged K/V.
    if args.paged_prefix_cache_dir.is_none() && args.prefix_lru_cache_max_bytes.is_none() {
        return Ok(None);
    }
    let root = args
        .paged_prefix_cache_dir
        .as_ref()
        .map(|root| paged_prefix_cache_root(root, ironmlx_runtime::core::data_root::data_root))
        .transpose()?;
    let block_size = args.paged_prefix_cache_block_size;
    if block_size <= 0 {
        bail!("--paged-prefix-cache-block-size must be > 0");
    }
    let max_pages = match args.paged_prefix_cache_max_pages {
        Some(max_pages) => {
            if max_pages <= 0 {
                bail!("--paged-prefix-cache-max-pages must be > 0");
            }
            max_pages
        }
        None => {
            let tokens = scheduler_config
                .max_cache_cap
                .saturating_mul(scheduler_config.b_max);
            let pages = tokens.div_ceil(block_size as usize).max(1);
            i32::try_from(pages).context("derived paged prefix cache max_pages exceeds i32")?
        }
    };
    use ironmlx_runtime::core::cache::prefix_store::PagedPrefixCacheConfig;
    match root {
        Some(root) => PagedPrefixCacheConfig::new_with_max_disk_bytes(
            root,
            model_id.to_string(),
            block_size,
            max_pages,
            resolve_ssd_prefix_cache_max_bytes(args)?,
        ),
        None => PagedPrefixCacheConfig::memory_only(model_id.to_string(), block_size, max_pages),
    }
    .map(|mut config| {
        config.disk_quota = prefix_disk_quota(args, config.max_disk_bytes);
        Some(config.with_save_mode(args.prefix_save_mode))
    })
}

fn prefix_disk_quota(
    args: &ServeArgs,
    limit: Option<usize>,
) -> Option<ironmlx_runtime::core::cache::disk_quota::DiskQuota> {
    limit.map(|base| {
        ironmlx_runtime::core::cache::disk_quota::DiskQuota::new(base, args.ssd_prefix_cache_auto)
    })
}

fn resolve_ssd_prefix_cache_max_bytes(args: &ServeArgs) -> Result<Option<usize>> {
    ironmlx_runtime::core::scheduler_resolution::resolve_ssd_prefix_cache_max_bytes(
        &SchedulerResolutionOptions::from(args),
    )
}

pub(crate) fn resolve_engine_paged_prefix_cache_settings(
    args: &ServeArgs,
) -> Result<Option<ironmlx_runtime::core::engine_pool::EnginePagedPrefixCacheSettings>> {
    if args.paged_prefix_cache_dir.is_none() && args.prefix_lru_cache_max_bytes.is_none() {
        return Ok(None);
    }
    let root = args
        .paged_prefix_cache_dir
        .as_ref()
        .map(|root| paged_prefix_cache_root(root, ironmlx_runtime::core::data_root::data_root))
        .transpose()?;
    let block_size = args.paged_prefix_cache_block_size;
    if block_size <= 0 {
        bail!("--paged-prefix-cache-block-size must be > 0");
    }
    if let Some(max_pages) = args.paged_prefix_cache_max_pages {
        if max_pages <= 0 {
            bail!("--paged-prefix-cache-max-pages must be > 0");
        }
    }
    let max_disk_bytes = resolve_ssd_prefix_cache_max_bytes(args)?;
    Ok(Some(
        ironmlx_runtime::core::engine_pool::EnginePagedPrefixCacheSettings {
            save_mode: args.prefix_save_mode,
            root,
            block_size,
            max_pages: args.paged_prefix_cache_max_pages,
            disk_quota: prefix_disk_quota(args, max_disk_bytes),
            max_disk_bytes,
        },
    ))
}

pub(crate) fn resolve_prefix_lru_cache_config(
    args: &ServeArgs,
    paged_prefix_cache: Option<&ironmlx_runtime::core::cache::prefix_store::PagedPrefixCacheConfig>,
) -> Result<Option<ironmlx_runtime::core::cache::prefix_store::PrefixLruCacheConfig>> {
    let Some(max_bytes) = args.prefix_lru_cache_max_bytes else {
        return Ok(None);
    };
    if paged_prefix_cache.is_none() {
        bail!("--prefix-lru-cache-max-bytes needs paged K/V, which this engine did not enable");
    }
    ironmlx_runtime::core::cache::prefix_store::PrefixLruCacheConfig::new(max_bytes).map(Some)
}

fn resolve_dflash2_prefix_lru_cache_config(
    args: &ServeArgs,
) -> Result<Option<ironmlx_runtime::core::cache::prefix_store::PrefixLruCacheConfig>> {
    args.prefix_lru_cache_max_bytes
        .map(ironmlx_runtime::core::cache::prefix_store::PrefixLruCacheConfig::new)
        .transpose()
}

/// With DFlash2, `--paged-prefix-cache-dir` only adds a disk store behind the
/// in-memory prefix cache; K/V stays dense and the decode kernels are
/// unchanged.
fn resolve_dflash2_prefix_disk_config(
    args: &ServeArgs,
) -> Result<Option<ironmlx_runtime::core::cache::DFlash2PrefixDiskConfig>> {
    let Some(dir) = args.paged_prefix_cache_dir.as_ref() else {
        return Ok(None);
    };
    if args.prefix_lru_cache_max_bytes.is_none() {
        bail!("--paged-prefix-cache-dir with DFlash2 requires --prefix-lru-cache-max-bytes");
    }
    let model_dir = args
        .model
        .as_ref()
        .context("DFlash2 prefix disk cache requires --model")?;
    let limit = resolve_ssd_prefix_cache_max_bytes(args)?;
    Ok(Some(
        ironmlx_runtime::core::cache::DFlash2PrefixDiskConfig {
            disk_quota: prefix_disk_quota(args, limit),
            dir: paged_prefix_cache_root(dir, ironmlx_runtime::core::data_root::data_root)?,
            max_bytes: limit.map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
            model_dir: expand_home_path(Path::new(model_dir))?,
        },
    ))
}

pub(crate) fn resolve_model_ttl(args: &ServeArgs) -> Result<Option<Duration>> {
    let Some(minutes) = args.model_ttl_minutes else {
        return Ok(None);
    };
    if minutes == 0 {
        return Ok(None);
    }
    minutes
        .checked_mul(60)
        .map(Duration::from_secs)
        .context("--model-ttl-minutes exceeds supported duration")
        .map(Some)
}

pub(crate) fn resolve_active_kv_offload_config(
    args: &ServeArgs,
) -> Result<ironmlx_runtime::core::cache::active_kv::ActiveKvOffloadConfig> {
    if !args.active_kv_offload {
        return Ok(ironmlx_runtime::core::cache::active_kv::ActiveKvOffloadConfig::disabled());
    }
    let root = match args.active_kv_offload_dir.as_ref() {
        Some(root) => expand_home_path(root)?,
        None => ironmlx_runtime::core::cache::active_kv::default_active_kv_offload_dir(),
    };
    Ok(ironmlx_runtime::core::cache::active_kv::ActiveKvOffloadConfig::enabled(root))
}

/// `--paged-prefix-cache-dir` without a value means the cache directory under
/// the data root; any other value is used as given (with `~` expanded).
/// The data root is resolved only for that default, so an explicit path still
/// works when the home directory is unavailable.
fn paged_prefix_cache_root(
    path: &Path,
    data_root: impl FnOnce() -> Result<PathBuf>,
) -> Result<PathBuf> {
    if path == Path::new(DEFAULT_PAGED_PREFIX_CACHE_DIR) {
        return Ok(data_root()?.join("cache").join("paged_prefix_cache"));
    }
    expand_home_path(path)
}

fn expand_home_path(path: &Path) -> Result<PathBuf> {
    let Some(raw) = path.to_str() else {
        return Ok(path.to_path_buf());
    };
    let Some(rest) = raw.strip_prefix('~') else {
        return Ok(path.to_path_buf());
    };
    if !rest.is_empty() && !rest.starts_with('/') {
        return Ok(path.to_path_buf());
    }
    let home = dirs::home_dir().context("locating home directory for ~")?;
    Ok(home.join(rest.strip_prefix('/').unwrap_or(rest)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ServeMtpConfig {
    model_dir: PathBuf,
    draft_tokens: usize,
}

fn resolve_prompt_lookup_config(
    args: &ServeArgs,
) -> Result<Option<ironmlx_runtime::core::prompt_lookup::PromptLookupConfig>> {
    let has_source_params = args.prompt_lookup_min_ngram.is_some()
        || args.prompt_lookup_max_ngram.is_some()
        || args.prompt_lookup_max_draft_tokens.is_some()
        || args.prompt_lookup_history_window_tokens.is_some()
        || args.prompt_lookup_max_index_entries.is_some()
        || args.prompt_lookup_cross_request;
    if !args.prompt_lookup {
        if has_source_params {
            bail!("prompt lookup source parameters require --prompt-lookup");
        }
        return Ok(None);
    }
    let defaults = ironmlx_runtime::core::prompt_lookup::PromptLookupConfig::default();
    Ok(Some(
        ironmlx_runtime::core::prompt_lookup::PromptLookupConfig {
            min_ngram: args.prompt_lookup_min_ngram.unwrap_or(defaults.min_ngram),
            max_ngram: args.prompt_lookup_max_ngram.unwrap_or(defaults.max_ngram),
            max_draft_tokens: args
                .prompt_lookup_max_draft_tokens
                .unwrap_or(defaults.max_draft_tokens),
            history_window_tokens: args
                .prompt_lookup_history_window_tokens
                .unwrap_or(defaults.history_window_tokens),
            max_index_entries: args
                .prompt_lookup_max_index_entries
                .unwrap_or(defaults.max_index_entries),
            cross_request: args.prompt_lookup_cross_request,
        }
        .validate()?,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwenMoeServeModel {
    Qwen35,
    Qwen36,
}

fn qwen_moe_serve_model(raw_config: &serde_json::Value) -> QwenMoeServeModel {
    if ironmlx_lm::models::is_qwen36_moe_config(raw_config) {
        QwenMoeServeModel::Qwen36
    } else {
        QwenMoeServeModel::Qwen35
    }
}

pub(crate) fn apply_adaptive_mtp_scheduler_defaults(
    args: &ServeArgs,
    architecture: ironmlx_lm::models::ModelArchitecture,
    mtp_enabled: bool,
    resolved: &mut ResolvedSchedulerRuntime,
) -> bool {
    ironmlx_runtime::core::scheduler_resolution::apply_adaptive_mtp_scheduler_defaults(
        &SchedulerResolutionOptions::from(args),
        architecture,
        mtp_enabled,
        resolved,
    )
}

#[cfg(test)]
fn load_scheduler_profile_for_model(
    args: &ServeArgs,
    model_dir: &Path,
    store: Option<&SchedulerProfileStore>,
    hardware_label: &str,
    runtime_context_fingerprint: &str,
) -> Result<Option<SchedulerProfileLoad>> {
    ironmlx_runtime::core::scheduler_resolution::load_scheduler_profile_for_model(
        &SchedulerResolutionOptions::from(args),
        model_dir,
        store,
        hardware_label,
        runtime_context_fingerprint,
    )
}

fn resolve_serve_mtp_config(
    args: &ServeArgs,
    architecture: ironmlx_lm::models::ModelArchitecture,
    raw_config: &serde_json::Value,
    _scheduler_config: SchedulerServeConfig,
) -> Result<Option<ServeMtpConfig>> {
    let Some(model_dir) = args.mtp_model_dir.as_ref() else {
        return Ok(None);
    };
    if matches!(
        architecture,
        ironmlx_lm::models::ModelArchitecture::Inkling2
            | ironmlx_lm::models::ModelArchitecture::Qwen4Moe
    ) {
        let target = Path::new(
            args.model
                .as_deref()
                .context("embedded MTP needs --model")?,
        );
        let validation = ironmlx_runtime::core::model_validation::validate_mtp_pair(
            target,
            model_dir,
            args.mtp_draft_tokens,
        )?;
        if !validation.compatible {
            bail!("{}", validation.message);
        }
        return Ok(Some(ServeMtpConfig {
            model_dir: model_dir.clone(),
            draft_tokens: validation
                .draft_tokens
                .context("missing embedded MTP draft width")?,
        }));
    }
    match architecture {
        ironmlx_lm::models::ModelArchitecture::Qwen35Dense
        | ironmlx_lm::models::ModelArchitecture::Qwen35Moe
        | ironmlx_lm::models::ModelArchitecture::Gemma4 => {}
        _ => bail!(
            "ironmlx serve --mtp-model-dir currently supports Qwen/Gemma4/Inkling models only"
        ),
    }
    if !model_dir.exists() {
        bail!(
            "--mtp-model-dir must point to a local directory (got '{}')",
            model_dir.display()
        );
    }
    let draft_tokens = ironmlx_runtime::core::speculative::resolve_mtp_draft_tokens(
        raw_config,
        args.mtp_draft_tokens
            .map(ironmlx_runtime::core::speculative::MtpDraftTokensArg::Explicit)
            .unwrap_or(ironmlx_runtime::core::speculative::MtpDraftTokensArg::Omitted),
    );
    ironmlx_runtime::core::speculative::MtpSpeculativeConfig::new(
        draft_tokens,
        ironmlx_core::sampler::Sampler::greedy(),
    )?;
    Ok(Some(ServeMtpConfig {
        model_dir: model_dir.clone(),
        draft_tokens,
    }))
}

fn ensure_dflash2_serve_supported(
    args: &ServeArgs,
    architecture: ironmlx_lm::models::ModelArchitecture,
    config_raw: &serde_json::Value,
    scheduler_config: SchedulerServeConfig,
) -> Result<Option<DFlash2TargetFamily>> {
    let Some(draft_dir) = args.dflash2_model_dir.as_ref() else {
        return Ok(None);
    };
    let family = DFlash2TargetFamily::detect(architecture, config_raw)?;
    if !draft_dir.is_dir() {
        bail!(
            "--dflash2-model-dir must point to a local directory (got '{}')",
            draft_dir.display()
        );
    }
    if args.mtp_model_dir.is_some() || args.mtp_draft_tokens.is_some() {
        bail!("--dflash2-model-dir cannot be combined with MTP arguments");
    }
    if resolve_prompt_lookup_config(args)?.is_some() {
        bail!("--dflash2-model-dir cannot be combined with PromptLookup");
    }
    // Flash-Next pages its sparse KV history to SSD; other targets do not.
    if args.kv_quant.turboquant_bits().is_some()
        || (args.active_kv_offload && family != DFlash2TargetFamily::Qwen38FlashNext)
    {
        bail!("--dflash2-model-dir has not qualified KV quantization or active KV offload");
    }
    if args.paged_prefix_cache_dir.is_some() && args.prefix_lru_cache_max_bytes.is_none() {
        bail!("--paged-prefix-cache-dir with DFlash2 requires --prefix-lru-cache-max-bytes");
    }
    if scheduler_config.b_max == 0 {
        bail!("--dflash2-model-dir requires --max-sequences greater than zero");
    }
    if args.scheduler_profile.is_some() || args.scheduler_autotune_report {
        bail!("--dflash2-model-dir does not use scheduler profiles or scheduler autotune reports");
    }
    if args
        .dflash2_block_size
        .is_some_and(|block_size| !(2..=16).contains(&block_size))
    {
        bail!("--dflash2-block-size must be in [2, 16]");
    }
    family.resolve_draft_bits(args.dflash2_draft_bits)?;
    family.ensure_execution_scope(
        args.dflash2_tree_max_nodes,
        args.dflash2_position_keyed_sampling,
    )?;
    Ok(Some(family))
}

fn parse_m1_profile_mode(value: &str) -> Result<ironmlx_core::m1_profile::M1ProfileMode, String> {
    value.parse()
}

fn parse_m5_profile_mode(value: &str) -> Result<ironmlx_core::m5_profile::M5ProfileMode, String> {
    value.parse()
}

fn parse_ane_mode(value: &str) -> Result<ironmlx_core::m5_profile::AneMode, String> {
    value.parse()
}

/// Install the process M5 DFlash2 profile and apply its serve defaults to
/// options that were not given explicitly.
fn install_m5_profile(args: &mut ServeArgs, dflash2: bool, family: Option<DFlash2TargetFamily>) {
    use ironmlx_core::m5_profile;
    let profile = m5_profile::install_for_target_with_ane(
        args.m5_dflash2_profile,
        args.ane,
        dflash2,
        family
            .map(DFlash2TargetFamily::m5_profile_target)
            .unwrap_or(m5_profile::M5ProfileTarget::Unqualified),
    );
    if let Some(path) = args.model.as_deref() {
        ironmlx_core::ane::set_fixed_model(
            ironmlx_runtime::core::runtime_health::ane_model_from_snapshot(std::path::Path::new(
                path,
            )),
        );
    }
    let ane_hw = ironmlx_core::ane::hardware();
    tracing::info!(mode = args.ane.as_str(), chip = ?ane_hw.chip,
        qualified = ane_hw.qualified, available = ane_hw.available, reason = ane_hw.reason, runtime_error = ?ane_hw.runtime_error,
        model_family = ?ironmlx_core::ane::fixed_model().map(|m|m.as_str()),
        model_reason = ?ironmlx_core::ane::fixed_model().map(ironmlx_core::ane::reason),
        "Independent ANE hardware policy");
    apply_m5_profile_defaults(
        args,
        dflash2,
        profile.is_active(),
        family.unwrap_or(DFlash2TargetFamily::Qwen35Dense),
    );
    for library in &profile.prefill_libraries {
        if let Some(error) = &library.error {
            tracing::warn!(
                library = library.name,
                error,
                "M5 prefill kernel unavailable; using the native path"
            );
        }
    }
    for setting in profile.hardware_ignored_settings() {
        tracing::warn!(
            setting,
            hardware_architecture = ironmlx_core::m5_profile::hardware_architecture()
                .as_deref()
                .unwrap_or("unknown"),
            "M5 tensor-unit setting ignored: the GPU is older than Apple GPU generation 17"
        );
    }
    tracing::info!(
        mode = profile.mode.as_str(),
        status = profile.status.as_str(),
        target = profile.target.as_str(),
        architecture = profile.architecture.as_deref().unwrap_or("unknown"),
        effective_settings = profile.effective_settings_summary(),
        ane = profile.ane.as_str(),
        ane_status = profile.ane_status().as_str(),
        "M5 DFlash2 profile"
    );
}

/// DFlash2 serve defaults of the target family, with or without the M5
/// profile, for options not given explicitly: tree max nodes and admission
/// deadline.
fn apply_m5_profile_defaults(
    args: &mut ServeArgs,
    dflash2: bool,
    active: bool,
    family: DFlash2TargetFamily,
) {
    if !dflash2 {
        return;
    }
    args.dflash2_tree_max_nodes
        .get_or_insert(family.default_tree_max_nodes(active));
    if let Some(deadline) = family.default_admission_deadline_ms(active) {
        args.admission_deadline_ms.get_or_insert(deadline);
    }
}

fn dflash2_tree_max_nodes(args: &ServeArgs) -> usize {
    args.dflash2_tree_max_nodes.unwrap_or(0)
}

/// Requested and effective cross-request tensor-group width. A target whose
/// verify capabilities do not certify tensor batching (the Qwen3.6 MoE target
/// batches ragged rows only) runs width 1, as the engine enforces.
fn resolve_dflash2_tensor_batch_width(
    args: &ServeArgs,
    b_max: usize,
    tensor_batching: bool,
) -> (usize, usize) {
    let requested = args
        .dflash2_tensor_batch_max_width
        .unwrap_or(DEFAULT_DFLASH2_TENSOR_BATCH_MAX_WIDTH);
    let effective = if dflash2_tree_max_nodes(args) > 0 || !tensor_batching {
        1
    } else {
        requested.min(b_max)
    };
    (requested, effective)
}

fn resolve_scheduler_runtime_profile(
    args: &ServeArgs,
    profile: Option<&SchedulerAutotuneRuntimeProfile>,
    runtime_context: &SchedulerAutotuneRuntimeContext,
) -> Result<SchedulerAutotuneRuntimeProfile> {
    ironmlx_runtime::core::scheduler_resolution::resolve_scheduler_runtime_profile(
        &SchedulerResolutionOptions::from(args),
        profile,
        runtime_context,
    )
}
#[cfg(test)]
fn resolve_scheduler_serve_config(
    args: &ServeArgs,
    profile: Option<&SchedulerAutotuneRuntimeProfile>,
) -> Result<SchedulerServeConfig> {
    let profile = resolve_scheduler_runtime_profile(
        args,
        profile,
        &SchedulerAutotuneRuntimeContext::local_default(DEFAULT_MAX_CACHE_CAP),
    )?;
    Ok(SchedulerServeConfig {
        prefill_chunk_size: profile.config.prefill_chunk_size,
        b_max: profile.config.b_max,
        admission_deadline_ms: profile.config.admission_deadline_ms,
        admission_queue_max: profile.config.admission_queue_max,
        max_cache_cap: profile.config.max_cache_cap,
        decode_cadence_mid_chunk_cap: profile.config.decode_cadence_mid_chunk_cap,
    })
}

pub(crate) fn resolve_scheduler_for_model(
    args: &ServeArgs,
    model_dir: &Path,
) -> Result<ResolvedSchedulerRuntime> {
    resolve_scheduler_for_model_with_speculative(
        args,
        model_dir,
        args.mtp_model_dir.as_deref(),
        args.mtp_draft_tokens,
        resolve_prompt_lookup_config(args)?,
        None,
    )
}

/// The storage choices of a start that serves one model.
fn storage_choices(args: &ServeArgs) -> ironmlx_runtime::core::flash_load::StorageChoices {
    ironmlx_runtime::core::flash_load::StorageChoices {
        ngram_table: args.ngram_table,
        kv_precision: args.kv_quant.kv_precision(),
    }
}

pub(crate) fn resolve_scheduler_for_model_with_speculative(
    args: &ServeArgs,
    model_dir: &Path,
    mtp_model_dir: Option<&Path>,
    mtp_draft_tokens: Option<usize>,
    prompt_lookup: Option<ironmlx_runtime::core::prompt_lookup::PromptLookupConfig>,
    max_cache_cap_override: Option<usize>,
) -> Result<ResolvedSchedulerRuntime> {
    ironmlx_runtime::core::scheduler_resolution::resolve_scheduler_for_model_with_speculative(
        &SchedulerResolutionOptions::from(args),
        model_dir,
        mtp_model_dir,
        mtp_draft_tokens,
        prompt_lookup,
        storage_choices(args),
        max_cache_cap_override,
    )
}

/// Generic serve helper — shared by all model types that satisfy the
/// `SchedulerActor<M>` / `AppState<M>` bounds.
///
/// The `DenseVlMethods` bound is required by `server::serve<M>` /
/// `SchedulerActor<M>`. The trait name is historical; both dense and MoE
/// Qwen3.5 variants implement it so the same OpenAI VL route can serve either
/// checkpoint family.
fn log_scheduler_mode(scheduler_config: SchedulerServeConfig) {
    // Surface b_max at boot so operators can confirm whether single-request
    // optimized mode (default) or multi-request batching is active without
    // having to inspect process args.
    if scheduler_config.b_max == 1 {
        tracing::info!(
            "ironmlx serve: b_max=1 (single-request optimized mode; \
             pass --max-sequences N > 1 to enable concurrent multi-request batching)"
        );
    } else {
        tracing::info!(
            "ironmlx serve: b_max={} (multi-request batching enabled; \
             pass --max-sequences 1 to switch to single-request optimized mode)",
            scheduler_config.b_max,
        );
    }
}

fn serve_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("tokio::Runtime::new")
}

/// Flash models keep their text weights resident with a lease of their own
/// instead of the generic pins: record what was decided beside the pins, so
/// it shows in health and later decisions count it.
fn record_flash_residency(
    args: &ServeArgs,
    report: Option<ironmlx_runtime::core::resident_weights::ResidentModel>,
) -> Result<()> {
    if let Some(report) = report {
        ironmlx_runtime::core::resident_weights::record_model_residency(
            &format!("{} (text weights)", single_model_id(args)?),
            args.resident_weights,
            report,
        );
    }
    Ok(())
}

fn single_model_id(args: &ServeArgs) -> Result<String> {
    if let Some(model_id) = args.model_id.as_deref() {
        let model_id = model_id.trim();
        if model_id.is_empty() {
            bail!("--model-id cannot be empty");
        }
        return Ok(model_id.to_owned());
    }
    args.model
        .clone()
        .context("--model is required when --model-manifest is not set")
}

// Direct `serve --model` bypasses the engine pool. Use the same Qwen4
// generation defaults here, independently of whether the draft is loaded;
// the `--default-*` options go before them.
fn single_model_sampling_defaults(
    args: &ServeArgs,
    tokenizer: &Tokenizer,
) -> Result<ironmlx_runtime::core::runtime_config::SamplingDefaults> {
    let defaults = if tokenizer.uses_qwen4_chat() {
        let dir = args
            .model
            .as_deref()
            .context("missing Qwen4 model directory")?;
        ironmlx_runtime::core::model_management::read_generation_sampling_defaults(Path::new(dir))?
    } else {
        Default::default()
    };
    Ok(defaults.merge_with_override(args.request_defaults.sampling()))
}

#[allow(clippy::too_many_arguments)]
fn serve_with_model<M>(
    model: M,
    tokenizer: Tokenizer,
    args: &ServeArgs,
    scheduler_config: SchedulerServeConfig,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    vision_input: Option<ironmlx_lm::core::vision_input::VisionInputConfig>,
    static_memory_estimate: StaticMemoryEstimate,
    mut load_timer: LoadStageTimer,
) -> Result<()>
where
    M: Model + DenseVlMethods + Send + 'static,
{
    load_timer.finish("model_build");
    log_scheduler_mode(scheduler_config);

    let model_id = single_model_id(args)?;
    let paged_prefix_cache = resolve_paged_prefix_cache_config(args, scheduler_config, &model_id)?;
    let prefix_lru_cache = resolve_prefix_lru_cache_config(args, paged_prefix_cache.as_ref())?;
    let active_kv_offload = resolve_active_kv_offload_config(args)?;
    let prompt_lookup = resolve_prompt_lookup_config(args)?;
    if let Some(config) = &paged_prefix_cache {
        match config.root.as_ref() {
            Some(root) => tracing::info!(
                "ironmlx serve: paged SSD prefix cache enabled dir={} block_size={} max_pages={}",
                root.display(),
                config.block_size,
                config.max_pages
            ),
            None => tracing::info!(
                "ironmlx serve: memory-only prefix cache enabled (no SSD store) block_size={} max_pages={}",
                config.block_size,
                config.max_pages
            ),
        }
    }
    if let Some(config) = &prefix_lru_cache {
        tracing::info!(
            "ironmlx serve: prefix LRU cache enabled max_bytes={}",
            config.max_bytes
        );
    }
    let network = args.resolved_network_config()?;
    let defaults = single_model_sampling_defaults(args, &tokenizer)?;
    let runtime = serve_runtime()?;
    let mut state = if let Some(cfg) = prompt_lookup {
        tracing::info!(
            min_ngram = cfg.min_ngram,
            max_ngram = cfg.max_ngram,
            max_draft_tokens = cfg.max_draft_tokens,
            history_window_tokens = cfg.history_window_tokens,
            max_index_entries = cfg.max_index_entries,
            cross_request = cfg.cross_request,
            "ironmlx serve: PromptLookup enabled"
        );
        runtime.block_on(build_prompt_lookup_app_state(
            model,
            cfg,
            tokenizer,
            model_id,
            scheduler_config.prefill_chunk_size,
            scheduler_config.b_max,
            scheduler_config.admission_deadline_ms,
            scheduler_config.admission_queue_max,
            scheduler_config.max_cache_cap,
            scheduler_config.decode_cadence_mid_chunk_cap,
            args.kv_quant.turboquant_bits(),
            scheduler_runtime_profile,
            args.scheduler_autotune_report,
            vision_input,
            paged_prefix_cache,
            prefix_lru_cache,
            static_memory_estimate,
            active_kv_offload,
        ))
    } else {
        runtime.block_on(build_plain_app_state(
            model,
            tokenizer,
            model_id,
            scheduler_config.prefill_chunk_size,
            scheduler_config.b_max,
            scheduler_config.admission_deadline_ms,
            scheduler_config.admission_queue_max,
            scheduler_config.max_cache_cap,
            scheduler_config.decode_cadence_mid_chunk_cap,
            args.kv_quant.turboquant_bits(),
            scheduler_runtime_profile,
            args.scheduler_autotune_report,
            vision_input,
            paged_prefix_cache,
            prefix_lru_cache,
            static_memory_estimate,
            active_kv_offload,
        ))
    }?;
    state.sampling_defaults = defaults;
    state.default_max_output_tokens = args.request_defaults.max_output_tokens;
    runtime.block_on(server::serve_inner(state, network))
}

#[allow(clippy::too_many_arguments)]
fn serve_with_mtp_model<M>(
    model: M,
    tokenizer: Tokenizer,
    mtp_config: ServeMtpConfig,
    args: &ServeArgs,
    scheduler_config: SchedulerServeConfig,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    vision_input: Option<ironmlx_lm::core::vision_input::VisionInputConfig>,
    mut static_memory_estimate: StaticMemoryEstimate,
    mut load_timer: LoadStageTimer,
) -> Result<()>
where
    M: Model + DenseVlMethods + MtpSpeculativeModel + Send + 'static,
    M::MtpHead: Send + 'static,
{
    load_timer.finish("model_build");
    log_scheduler_mode(scheduler_config);

    let mtp_loader = Loader::open_mtp(&mtp_config.model_dir)
        .with_context(|| format!("Loader::open_mtp {}", mtp_config.model_dir.display()))?;
    let mtp = model
        .load_mtp_head(&mtp_loader)
        .with_context(|| format!("loading MTP head from {}", mtp_config.model_dir.display()))?;
    static_memory_estimate.set_allocated_speculative_weights(mtp_loader.loaded_tensor_bytes());
    ironmlx_runtime::core::resident_weights::pin_loaded_weights(
        args.resident_weights,
        &format!("{} (MTP head)", single_model_id(args)?),
        mtp_loader.loaded_tensors(),
        mtp_loader.loaded_tensor_bytes(),
    );
    load_timer.finish("draft_weights");
    if model.mtp_startup_warmup() {
        ironmlx_runtime::core::single_request::run_mtp_startup_warmup(
            &model,
            &mtp,
            &tokenizer,
            mtp_config.draft_tokens,
            scheduler_config.prefill_chunk_size,
            scheduler_config.b_max,
        )?;
        load_timer.finish("warmup");
    }

    let model_id = single_model_id(args)?;
    let paged_prefix_cache = resolve_paged_prefix_cache_config(args, scheduler_config, &model_id)?;
    tracing::info!(
        "ironmlx serve: MTP enabled model_dir={} draft_tokens={}",
        mtp_config.model_dir.display(),
        mtp_config.draft_tokens
    );
    let prefix_lru_cache = resolve_prefix_lru_cache_config(args, paged_prefix_cache.as_ref())?;
    let active_kv_offload = resolve_active_kv_offload_config(args)?;
    let prompt_lookup = resolve_prompt_lookup_config(args)?;
    if let Some(config) = &prefix_lru_cache {
        tracing::info!(
            "ironmlx serve: prefix LRU cache enabled max_bytes={}",
            config.max_bytes
        );
    }
    let network = args.resolved_network_config()?;
    let defaults = single_model_sampling_defaults(args, &tokenizer)?;
    let runtime = serve_runtime()?;
    let mut state = runtime.block_on(build_mtp_app_state(
        model,
        mtp,
        mtp_config.draft_tokens,
        prompt_lookup,
        tokenizer,
        model_id,
        scheduler_config.prefill_chunk_size,
        scheduler_config.b_max,
        scheduler_config.admission_deadline_ms,
        scheduler_config.admission_queue_max,
        scheduler_config.max_cache_cap,
        scheduler_config.decode_cadence_mid_chunk_cap,
        args.kv_quant.turboquant_bits(),
        scheduler_runtime_profile,
        args.scheduler_autotune_report,
        vision_input,
        paged_prefix_cache,
        prefix_lru_cache,
        static_memory_estimate,
        active_kv_offload,
    ))?;
    state.sampling_defaults = defaults;
    state.default_max_output_tokens = args.request_defaults.max_output_tokens;
    runtime.block_on(server::serve_inner(state, network))
}

/// The DFlash2 server during its startup load. Its listeners are bound and
/// serve the startup status routes (`/healthz` 503, `/admin/api/models/loads`,
/// `/admin/api/metrics`) while the main thread reads the weights and warms
/// up; the full router is installed on the same listeners once the load
/// finishes.
struct DFlash2Startup {
    runtime: tokio::runtime::Runtime,
    router: server::startup_status::SwitchableRouter,
    registry: Arc<LoadRegistry>,
    metrics: Arc<RuntimeMetricsHub>,
    model_id: String,
    load: LoadTracker,
    serve_task: tokio::task::JoinHandle<Result<()>>,
}

impl DFlash2Startup {
    fn start(args: &ServeArgs, model_dir: &Path) -> Result<(Self, LoadHandle)> {
        let draft_dir = args
            .dflash2_model_dir
            .as_ref()
            .or(args.mtp_model_dir.as_ref())
            .context("block-draft server needs a draft model directory")?;
        let listeners = server::security::BoundListeners::bind(&args.resolved_network_config()?)?;
        let runtime = serve_runtime()?;
        let registry = LoadRegistry::new();
        let model_id = single_model_id(args)?;
        // No engine pool here samples the process footprint, so the hub
        // samples it on every computation.
        let metrics = RuntimeMetricsHub::new(MemorySampling::SampleOnTick);
        metrics.set_loading(&model_id, "causal", Some(ModelMode::Dflash2));
        metrics.set_default_model(Some(&model_id));
        {
            // The clock task runs on the server runtime for the whole process.
            let _runtime = runtime.enter();
            metrics.start_activity_clock();
        }
        let router = server::startup_status::SwitchableRouter::starting_with_metrics(
            registry.clone(),
            Arc::clone(&metrics),
        );
        let serve_task = runtime.spawn(server::security::serve_bound(
            listeners,
            router.clone(),
            "ironmlx DFlash2 server",
        ));
        let handle = registry.begin(LoadBegin {
            load_id: None,
            model: model_id.clone(),
            variant: LoadVariant::Dflash2,
            kind: LoadKind::Load,
            trigger: LoadTriggerKind::Startup,
            config_fingerprint: format!("{}\n{}", model_dir.display(), draft_dir.display()),
            warning: None,
        });
        let load = handle.tracker();
        // Directory estimates until each loader reports its exact size.
        for (component, dir) in [
            (WeightComponent::Main, model_dir),
            (WeightComponent::Draft, draft_dir.as_path()),
        ] {
            if let Ok(bytes) =
                ironmlx_runtime::core::engine_pool::estimated_weight_bytes_for_roots([dir])
            {
                load.set_component_estimate(component, bytes as u64);
            }
        }
        Ok((
            Self {
                runtime,
                router,
                registry,
                metrics,
                model_id,
                load,
                serve_task,
            },
            handle,
        ))
    }

    fn observer(&self) -> Arc<LoadObserver> {
        self.load.observer()
    }

    /// Report `stage`, after checking the server is still up: it only stops
    /// before activation when serving failed (for example invalid LAN TLS
    /// material), and then the load is pointless.
    fn enter_stage(&mut self, stage: LoadStage) -> Result<()> {
        if self.serve_task.is_finished() {
            let error = match self.runtime.block_on(&mut self.serve_task) {
                Ok(Ok(())) => anyhow::anyhow!("DFlash2 server stopped during startup"),
                Ok(Err(error)) => error,
                Err(error) => anyhow::Error::new(error).context("DFlash2 server task"),
            };
            return Err(error);
        }
        self.load.enter_stage(stage);
        Ok(())
    }

    /// Report the failed load to the metrics hub.
    fn fail(&self, error: &anyhow::Error) {
        self.metrics.set_failed(
            &self.model_id,
            "causal",
            Some(ModelMode::Dflash2),
            format!("{error:#}"),
        );
    }

    /// Record the load as finished, switch the listeners to `router` and
    /// serve until the server stops.
    fn serve(self, load: LoadHandle, router: axum::Router) -> Result<()> {
        load.finish_loaded();
        self.router.activate(router);
        tracing::info!("ironmlx DFlash2 server ready");
        self.runtime
            .block_on(self.serve_task)
            .context("DFlash2 server task")?
    }
}

/// Serve `--model` with `--dflash2-model-dir`: bind and report progress
/// first, then load the target and draft on this thread.
/// Flash-Next load plan for `model_dir`, or `None` for other architectures.
/// `extra_bytes` reserves room for a DFlash2 drafter beside the target.
fn flash_load_plan(
    args: &ServeArgs,
    model_dir: &Path,
    architecture: ironmlx_lm::models::ModelArchitecture,
    scheduler_config: SchedulerServeConfig,
    extra_bytes: u64,
) -> Result<Option<ironmlx_runtime::core::flash_load::FlashPlan>> {
    anyhow::ensure!(
        !args.kv_quant.packed_int8()
            || architecture == ironmlx_lm::models::ModelArchitecture::Qwen4Moe,
        "--kv-quant int8 stores Qwen4 MoE's attention keys and values; this model does not take it"
    );
    if !architecture.uses_flash_graph() {
        return Ok(None);
    }
    anyhow::ensure!(
        args.kv_quant.turboquant_bits().is_none(),
        "Flash currently requires BF16 KV caches"
    );
    // A just-stopped Flash process may still be releasing memory.
    Ok(Some(
        ironmlx_runtime::core::flash_load::plan_waiting_for_host_recovery(
            model_dir,
            scheduler_config.b_max,
            scheduler_config.max_cache_cap,
            scheduler_config.prefill_chunk_size,
            extra_bytes,
            resolve_memory_limit_bytes(args.memory_limit_model_gb, "--memory-limit-model-gb")?,
            resolve_memory_limit_bytes(args.memory_limit_total_gb, "--memory-limit-total-gb")?,
            &resolve_active_kv_offload_config(args)?,
            storage_choices(args),
        )?,
    ))
}

/// The launch's memory limits for a model that `serve` loads outside the
/// engine pool, which checks them itself.
fn check_startup_memory_limits(
    args: &ServeArgs,
    model_dir: &Path,
    draft_dir: Option<&Path>,
) -> Result<()> {
    ironmlx_runtime::core::engine_pool::check_startup_memory_limits(
        &startup_memory_limits(args)?,
        &single_model_id(args)?,
        model_dir,
        draft_dir,
    )
}

fn run_dflash2(
    args: &ServeArgs,
    model_dir: &Path,
    architecture: ironmlx_lm::models::ModelArchitecture,
    family: DFlash2TargetFamily,
    resolved_scheduler: ResolvedSchedulerRuntime,
    load_timer: LoadStageTimer,
) -> Result<()> {
    let (mut startup, load) = DFlash2Startup::start(args, model_dir)?;
    match load_dflash2_router(
        args,
        model_dir,
        architecture,
        family,
        resolved_scheduler,
        load_timer,
        &mut startup,
    ) {
        Ok(router) => startup.serve(load, router),
        Err(error) => {
            startup.fail(&error);
            load.finish_failed(&error);
            report_startup_load_failure(&error);
            Err(error)
        }
    }
}

/// Tag of the stderr line naming why the startup load failed, when the reason
/// has a code. The process ends right after, so an App polling
/// `/admin/api/models/loads` rarely sees the failed load; it reads this line.
const STARTUP_LOAD_FAILED_TAG: &str = "ironmlx_startup_load_failed";

fn startup_load_failure_line(error: &anyhow::Error) -> Option<String> {
    let failure = ironmlx_runtime::core::load_error::classify_load_error(error);
    let code = failure.code?;
    Some(format!(
        "{STARTUP_LOAD_FAILED_TAG} {}",
        serde_json::json!({ "code": code, "message": failure.message })
    ))
}

fn report_startup_load_failure(error: &anyhow::Error) {
    if let Some(line) = startup_load_failure_line(error) {
        eprintln!("{line}");
    }
}

fn load_dflash2_router(
    args: &ServeArgs,
    model_dir: &Path,
    architecture: ironmlx_lm::models::ModelArchitecture,
    family: DFlash2TargetFamily,
    mut resolved_scheduler: ResolvedSchedulerRuntime,
    mut load_timer: LoadStageTimer,
    startup: &mut DFlash2Startup,
) -> Result<axum::Router> {
    startup.enter_stage(LoadStage::ReadingWeights)?;
    let observer = startup.observer();
    let flash_plan = flash_load_plan(
        args,
        model_dir,
        architecture,
        resolved_scheduler.scheduler_config,
        ironmlx_runtime::core::flash_load::DFLASH2_DRAFT_RESERVE_BYTES,
    )?;
    if let Some(plan) = &flash_plan {
        ironmlx_runtime::core::scheduler_resolution::limit_scheduler_b_max(
            &mut resolved_scheduler,
            plan.max_sequences(),
        );
    }
    if flash_plan.is_none() {
        // The draft may take less than its files: it is counted once loaded.
        check_startup_memory_limits(args, model_dir, None)?;
    }
    let ngram_table = flash_plan
        .as_ref()
        .and_then(ironmlx_runtime::core::flash_load::FlashPlan::ngram_table);
    let kv_precision = flash_plan
        .as_ref()
        .and_then(ironmlx_runtime::core::flash_load::FlashPlan::kv_precision);
    let ResolvedSchedulerRuntime {
        scheduler_runtime_profile,
        scheduler_config,
        ..
    } = resolved_scheduler;
    // open_multimodal so Qwen VL checkpoints retain vision_tower.* keys.
    let mut loader = if let Some(plan) = &flash_plan {
        plan.open_loader(model_dir)?
    } else {
        Loader::open_multimodal_with(model_dir, &observer).context("Loader::open_multimodal")?
    };
    load_timer.finish("main_weights");
    startup.enter_stage(LoadStage::BuildingModel)?;
    let component_bytes = loader.loaded_tensor_component_bytes();
    // DFlash2 serving loads the vision encoder on its first image request
    // (text-only serving never holds it); its bytes stay in the estimate as a
    // cold component materialized by that request.
    loader.drop_vision_tower();
    let mut static_memory_estimate =
        StaticMemoryEstimate::from_allocated_weights(component_bytes.text, component_bytes.vision);
    static_memory_estimate.allocated.vision = false;
    let tokenizer = Tokenizer::from_loader(&loader).context("Tokenizer::from_loader")?;
    let vision_input = ironmlx_lm::core::vision_input::VisionInputConfig::from_causal_loader(
        architecture,
        &loader,
        args.max_image_pixels,
    )?;
    match architecture {
        ironmlx_lm::models::ModelArchitecture::Qwen35Dense => {
            let mut model = ironmlx_lm::models::Qwen35Model::from_loader_dflash2(&mut loader)
                .context("Qwen35Model::from_loader_dflash2")?;
            model.configure_m1_profile(args.m1_profile);
            load_dflash2_model_router(
                model,
                family,
                tokenizer,
                args,
                scheduler_config,
                scheduler_runtime_profile,
                static_memory_estimate,
                vision_input,
                load_timer,
                startup,
                ngram_table,
                kv_precision,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Qwen35Moe => {
            // MoE models hold their own Array refs. Dropping the loader before
            // serving lets the first-forward gate/up fusion free the split
            // expert weights instead of keeping a second resident copy.
            let model = ironmlx_lm::models::Qwen35MoeModel::from_loader(&loader)
                .context("Qwen35MoeModel::from_loader")?;
            drop(loader);
            load_dflash2_model_router(
                model,
                family,
                tokenizer,
                args,
                scheduler_config,
                scheduler_runtime_profile,
                static_memory_estimate,
                vision_input,
                load_timer,
                startup,
                ngram_table,
                kv_precision,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Qwen38FlashNext => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::FlashNext(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Flash-Next load plan missing");
            };
            let model = plan.build_model(&loader, args.resident_weights)?;
            record_flash_residency(args, model.weight_residency_report())?;
            // Flash's retained weights were read and evaluated on the load
            // thread; only the deferred vision tower remains cold.
            let mut static_memory_estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            static_memory_estimate.allocated.vision = false;
            drop(loader);
            load_dflash2_model_router(
                model,
                family,
                tokenizer,
                args,
                scheduler_config,
                scheduler_runtime_profile,
                static_memory_estimate,
                vision_input,
                load_timer,
                startup,
                ngram_table,
                kv_precision,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Qwen4Moe => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::Qwen4(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Qwen4 load plan missing");
            };
            let model = plan.build_model(&loader, args.resident_weights)?;
            record_flash_residency(args, model.weight_residency_report())?;
            // Flash's retained weights were read and evaluated on the load
            // thread; only the deferred vision tower remains cold.
            let mut static_memory_estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            static_memory_estimate.allocated.vision = false;
            drop(loader);
            load_dflash2_model_router(
                model,
                family,
                tokenizer,
                args,
                scheduler_config,
                scheduler_runtime_profile,
                static_memory_estimate,
                vision_input,
                load_timer,
                startup,
                ngram_table,
                kv_precision,
            )
        }
        ironmlx_lm::models::ModelArchitecture::MuseGlimmer => {
            let model = ironmlx_lm::models::MuseGlimmerModel::from_loader_dflash2(&mut loader)
                .context("MuseGlimmerModel::from_loader_dflash2")?;
            drop(loader);
            load_dflash2_model_router(
                model,
                family,
                tokenizer,
                args,
                scheduler_config,
                scheduler_runtime_profile,
                static_memory_estimate,
                vision_input,
                load_timer,
                startup,
                ngram_table,
                kv_precision,
            )
        }
        other => bail!("DFlash2 does not support the {other:?} target architecture"),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_model_router<M>(
    model: M,
    family: DFlash2TargetFamily,
    tokenizer: Tokenizer,
    args: &ServeArgs,
    scheduler_config: SchedulerServeConfig,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    mut static_memory_estimate: StaticMemoryEstimate,
    vision_input: ironmlx_lm::core::vision_input::VisionInputConfig,
    mut load_timer: LoadStageTimer,
    startup: &mut DFlash2Startup,
    ngram_table: Option<ironmlx_lm::core::residency::NgramTableReport>,
    kv_precision: Option<ironmlx_lm::core::residency::KvPrecisionReport>,
) -> Result<axum::Router>
where
    M: ironmlx_lm::core::model::Model
        + ironmlx_lm::core::vision::DenseVlMethods
        + DFlash2Target
        + Send
        + 'static,
{
    load_timer.finish("model_build");
    let draft_dir = args
        .dflash2_model_dir
        .as_ref()
        .context("DFlash2 server started without --dflash2-model-dir")?;
    startup.enter_stage(LoadStage::ReadingDraftWeights)?;
    let draft_loader = Loader::open_dflash2_with(draft_dir, &startup.observer())
        .with_context(|| format!("Loader::open_dflash2 {}", draft_dir.display()))?;
    let draft_bits_value = family.resolve_draft_bits(args.dflash2_draft_bits)?;
    let draft_bits = (draft_bits_value != 0).then_some(draft_bits_value);
    let mut draft = ironmlx_lm::models::DFlash2DraftModel::from_loader_for_target(
        &draft_loader,
        &model,
        draft_bits,
    )
    .context("DFlash2DraftModel::from_loader")?;
    let draft_precision =
        super::dflash2_target::ensure_loaded_draft_precision(&draft, draft_bits_value)?;
    draft
        .share_weight_layout_if_requested()
        .context("DFlash2 drafter resident M5 layout")?;
    let checkpoint_block_size = usize::try_from(draft.config().dflash_config.block_size)
        .context("DFlash2 checkpoint block_size")?;
    family.ensure_tree_supported(&model, dflash2_tree_max_nodes(args))?;
    let block_size_resolution =
        family.resolve_block_size(&model, args.dflash2_block_size, checkpoint_block_size)?;
    if args.qwen4_m1_dflash2 == ironmlx_core::m1_profile::M1ProfileMode::Auto
        && family == DFlash2TargetFamily::Qwen4Affine4
        && scheduler_config.b_max == 1
        && block_size_resolution.block_size == 8
    {
        if let (Some(verifier), Some(root)) = (model.dflash2_m1_paged(), args.model.as_deref()) {
            verifier.bind(std::path::Path::new(root), draft_dir, &draft)?;
        }
    }
    static_memory_estimate.set_allocated_speculative_weights(draft_loader.loaded_tensor_bytes());
    drop(draft_loader);
    load_timer.finish("draft_weights");
    // Covers this prewarm and the engine's startup warmup below.
    startup.enter_stage(LoadStage::WarmingUp)?;
    model.dflash2_prewarm().context("DFlash2 kernel prewarm")?;
    if model.dflash2_window_cost_budget_policy() {
        draft
            .prewarm_on(&model)
            .context("DFlash2 drafter prewarm")?;
    }
    if model.dflash2_window_tree_rows() > 0 {
        ironmlx_runtime::core::dflash2::prewarm_first_sample(
            model.dflash2_target_spec().vocab_size,
        )
        .context("DFlash2 sampling prewarm")?;
    }
    mlx::clear_cache();
    load_timer.finish("prewarm");
    if !matches!(
        family,
        DFlash2TargetFamily::Qwen4Affine4 | DFlash2TargetFamily::Qwen38FlashNext
    ) {
        // Only the weights are allocated here, see below. Flash-graph targets
        // planned their load, draft included, under the limits.
        ironmlx_runtime::core::engine_pool::check_startup_weight_bytes(
            &startup_memory_limits(args)?,
            &single_model_id(args)?,
            mlx::memory::snapshot().active_bytes,
        )?;
    }
    {
        // Keep the loaded target and draft weights GPU-resident: macOS cannot
        // then compress them between requests, and an idle gap does not make
        // the next prefill re-establish residency for everything it touches.
        // Only the weights are allocated at this point, including the copies
        // the models derived from them at prewarm, so pinning everything
        // allocated pins exactly the weights.
        use ironmlx_runtime::core::resident_weights::ResidentWeightsMode;
        // The M5 profile's setting (or its environment override) asks for
        // resident weights whatever their size, as `on` does.
        let mode = if args.resident_weights == ResidentWeightsMode::Auto
            && ironmlx_core::m5_profile::flag(ironmlx_core::m5_profile::settings::WIRED_WEIGHTS)
        {
            ResidentWeightsMode::On
        } else {
            args.resident_weights
        };
        ironmlx_runtime::core::resident_weights::pin_all_allocated(mode, &single_model_id(args)?);
    }

    let model_id = single_model_id(args)?;
    let sampling_defaults = single_model_sampling_defaults(args, &tokenizer)?;
    let prefix_cache = resolve_dflash2_prefix_lru_cache_config(args)?;
    let prefix_cache_disk = resolve_dflash2_prefix_disk_config(args)?;
    let (tensor_batch_requested_max_width, tensor_batch_max_width) =
        resolve_dflash2_tensor_batch_width(
            args,
            scheduler_config.b_max,
            model
                .dflash2_verify_capabilities()
                .certifies_tensor_batching(),
        );
    tracing::info!(
        "ironmlx serve: DFlash2 enabled model_dir={} target_profile={} checkpoint_block_size={} resolved_block_size={} block_size_source={} draft_bits={} draft_loaded_precision={} draft_projections={} tree_max_nodes={} position_keyed_sampling={} max_sequences={} tensor_batch_requested_max_width={} tensor_batch_effective_max_width={} prefix_cache_max_bytes={:?}",
        draft_dir.display(),
        model.dflash2_verify_capabilities().profile,
        block_size_resolution.checkpoint_block_size,
        block_size_resolution.block_size,
        if block_size_resolution.explicit { "explicit" } else { "auto" },
        draft_bits_value,
        super::dflash2_target::draft_precision_label(draft_precision),
        draft_precision.projections,
        dflash2_tree_max_nodes(args),
        args.dflash2_position_keyed_sampling,
        scheduler_config.b_max,
        tensor_batch_requested_max_width,
        tensor_batch_max_width,
        prefix_cache.map(|config| config.max_bytes),
    );
    if let Some(disk) = &prefix_cache_disk {
        tracing::info!(
            dir = %disk.dir.display(),
            max_bytes = ?disk.max_bytes,
            "ironmlx serve: DFlash2 prefix cache disk store enabled"
        );
    }
    startup.runtime.block_on(server::build_dflash2_router(
        startup.registry.clone(),
        model,
        draft,
        tokenizer,
        model_id,
        scheduler_config.prefill_chunk_size,
        scheduler_config.b_max,
        scheduler_config.admission_deadline_ms,
        tensor_batch_max_width,
        scheduler_config.admission_queue_max,
        scheduler_config.max_cache_cap,
        block_size_resolution.block_size,
        ironmlx_runtime::core::dflash2::DFlash2P2Options {
            tree_max_nodes: dflash2_tree_max_nodes(args),
            position_keyed_sampling: args.dflash2_position_keyed_sampling,
        },
        draft_bits,
        prefix_cache,
        prefix_cache_disk,
        scheduler_runtime_profile,
        static_memory_estimate,
        vision_input,
        Arc::clone(&startup.metrics),
        sampling_defaults,
        args.request_defaults.max_output_tokens,
        ngram_table,
        kv_precision,
        companion_options(args)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn serve_with_gemma4_drafter_model(
    model: ironmlx_lm::models::Gemma4Model,
    tokenizer: Tokenizer,
    model_dir: &Path,
    mut static_memory_estimate: StaticMemoryEstimate,
    mtp_config: ServeMtpConfig,
    args: &ServeArgs,
    scheduler_config: SchedulerServeConfig,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    vision_input: Option<ironmlx_lm::core::vision_input::VisionInputConfig>,
    mut load_timer: LoadStageTimer,
) -> Result<()> {
    load_timer.finish("model_build");
    log_scheduler_mode(scheduler_config);
    tracing::info!(
        "ironmlx serve: Gemma4 drafter enabled model_dir={} requested_draft_tokens={}",
        mtp_config.model_dir.display(),
        mtp_config.draft_tokens
    );

    let validation = server::model_manager::validate_mtp_pair(
        model_dir,
        &mtp_config.model_dir,
        Some(mtp_config.draft_tokens),
    )?;
    if !validation.compatible {
        bail!(
            "Gemma4 drafter validation failed: {}: {}",
            validation.reason_code,
            validation.message
        );
    }

    let drafter_loader = Loader::open_gemma4_drafter(&mtp_config.model_dir).with_context(|| {
        format!(
            "Loader::open_gemma4_drafter {}",
            mtp_config.model_dir.display()
        )
    })?;
    static_memory_estimate.set_allocated_speculative_weights(drafter_loader.loaded_tensor_bytes());
    ironmlx_runtime::core::resident_weights::pin_loaded_weights(
        args.resident_weights,
        &format!("{} (drafter)", single_model_id(args)?),
        drafter_loader.loaded_tensors(),
        drafter_loader.loaded_tensor_bytes(),
    );
    let drafter = ironmlx_lm::models::gemma4::Gemma4AssistantModel::from_loader(&drafter_loader)
        .with_context(|| {
            format!(
                "loading Gemma4 assistant drafter from {}",
                mtp_config.model_dir.display()
            )
        })?;
    load_timer.finish("draft_weights");

    let model_id = single_model_id(args)?;
    let paged_prefix_cache = resolve_paged_prefix_cache_config(args, scheduler_config, &model_id)?;
    let prefix_lru_cache = resolve_prefix_lru_cache_config(args, paged_prefix_cache.as_ref())?;
    let active_kv_offload = resolve_active_kv_offload_config(args)?;
    let prompt_lookup = resolve_prompt_lookup_config(args)?;
    if let Some(config) = &prefix_lru_cache {
        tracing::info!(
            "ironmlx serve: prefix LRU cache enabled max_bytes={}",
            config.max_bytes
        );
    }
    let runtime = serve_runtime()?;
    runtime.block_on(server::serve_with_gemma4_drafter(
        model,
        drafter,
        mtp_config.draft_tokens,
        prompt_lookup,
        tokenizer,
        model_id,
        args.resolved_network_config()?,
        scheduler_config.prefill_chunk_size,
        scheduler_config.b_max,
        scheduler_config.admission_deadline_ms,
        scheduler_config.admission_queue_max,
        scheduler_config.max_cache_cap,
        scheduler_config.decode_cadence_mid_chunk_cap,
        args.kv_quant.turboquant_bits(),
        paged_prefix_cache,
        prefix_lru_cache,
        active_kv_offload,
        scheduler_runtime_profile,
        args.scheduler_autotune_report,
        vision_input,
        static_memory_estimate,
    ))
}

fn serve_with_diffusion_gemma_model(
    model: ironmlx_lm::models::DiffusionGemmaModel,
    tokenizer: Tokenizer,
    generation_config: ironmlx_lm::models::DiffusionGemmaGenerationConfig,
    model_weight_bytes: usize,
    args: &ServeArgs,
    vision_input: ironmlx_lm::core::vision_input::VisionInputConfig,
) -> Result<()> {
    let model_id = single_model_id(args)?;
    let runtime = serve_runtime()?;
    runtime.block_on(server::diffusion_gemma::serve_diffusion_gemma(
        model,
        tokenizer,
        generation_config,
        model_id,
        model_weight_bytes,
        args.resolved_network_config()?,
        vision_input,
    ))
}

fn read_engine_pool_manifest(
    path: &Path,
) -> Result<ironmlx_runtime::core::engine_pool::EnginePoolManifest> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
}

fn build_engine_model_config_for_pool(
    args: &ServeArgs,
    model: ironmlx_runtime::core::engine_pool::EngineModelManifest,
    scheduler_profile_store: Option<&SchedulerProfileStore>,
    hardware_label: &str,
) -> Result<ironmlx_runtime::core::engine_pool::EngineModelConfig> {
    ironmlx_runtime::core::model_management::build_engine_model_config_for_pool(
        &SchedulerResolutionOptions::from(args),
        model,
        scheduler_profile_store,
        hardware_label,
    )
}

fn run_engine_pool(args: ServeArgs, manifest_path: &Path) -> Result<()> {
    if args.dflash2_model_dir.is_some() {
        bail!("--model-manifest does not accept the single-model --dflash2-model-dir flag");
    }
    if args.mtp_model_dir.is_some() || args.mtp_draft_tokens.is_some() {
        bail!("--model-manifest uses per-model mtp_model_dir / mtp_draft_tokens entries; do not pass global MTP flags");
    }
    if resolve_prompt_lookup_config(&args)?.is_some() {
        bail!("--model-manifest uses per-model prompt_lookup entries; do not pass global PromptLookup flags");
    }
    let manifest = read_engine_pool_manifest(manifest_path)?;
    let _registry = ironmlx_runtime::core::engine_pool::EngineRegistry::new(manifest.clone())?;
    let scheduler_profile_store = if args.scheduler_profile.is_none() {
        match SchedulerProfileStore::open_default() {
            Ok(store) => Some(store),
            Err(error) => {
                tracing::warn!(
                    "ironmlx serve: scheduler profile store disabled error={:#}; using CLI/default scheduler config",
                    error
                );
                None
            }
        }
    } else {
        None
    };
    let hardware_label = detect_scheduler_profile_hardware_label();
    let mut models = Vec::with_capacity(manifest.models.len());
    for model in manifest.models {
        models.push(build_engine_model_config_for_pool(
            &args,
            model,
            scheduler_profile_store.as_ref(),
            &hardware_label,
        )?);
    }
    let paged_prefix_cache = resolve_engine_paged_prefix_cache_settings(&args)?;
    let active_kv_offload = resolve_active_kv_offload_config(&args)?;
    let model_ttl = resolve_model_ttl(&args)?;
    let runtime_config = server::engine::EnginePoolRuntimeConfig {
        network: args.resolved_network_config()?,
        voice_profile_dir: resolve_voice_profile_dir(&args)?,
        options: ironmlx_runtime::core::runtime_config::EngineRuntimeOptions {
            m1_profile: args.m1_profile,
            kv_cache_turboquant_bits: args.kv_quant.turboquant_bits(),
            scheduler_autotune_report: args.scheduler_autotune_report,
            paged_prefix_cache,
            prefix_lru_cache_max_bytes: args.prefix_lru_cache_max_bytes,
            max_image_pixels: args.max_image_pixels,
            model_ttl,
            memory_limits: startup_memory_limits(&args)?,
            active_kv_offload,
            resident_weights: args.resident_weights,
        },
    };
    let config = ironmlx_runtime::core::engine_pool::EnginePoolConfig {
        default_model: manifest.default_model,
        max_loaded_models: manifest.max_loaded_models,
        models,
    };
    let runtime = serve_runtime()?;
    runtime.block_on(server::engine::serve_engine_pool(config, runtime_config))
}

fn run_app_daemon(args: ServeArgs) -> Result<()> {
    tracing::info!(
        "ironmlx serve: starting app daemon mode on {}:{}",
        args.host,
        args.port
    );
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("tokio::Runtime::new")?;
    let network = args.resolved_network_config()?;
    runtime.block_on(async move {
        let runtime_config = engine_runtime_config(&args)?;
        let voice_profile_dir = runtime_config.voice_profile_dir.clone();
        let manager = server::model_manager::ModelManager::new(
            runtime_config,
            args.max_loaded_models,
            SchedulerResolutionOptions::from(&args),
        )?;
        server::model_manager::serve_app_daemon(manager, network, voice_profile_dir).await
    })
}

/// Serve one ASR, separation, diarization, Breeze TTS or IndexTTS checkpoint through the
/// engine pool, which owns their non-causal runtimes. IndexTTS uses the
/// resources the App prepared under the data root.
fn run_audio_server(args: ServeArgs, model_dir: PathBuf, indextts: bool) -> Result<()> {
    use ironmlx_runtime::core::engine_pool::{
        EngineLoadPolicy, EngineModelManifest, EnginePoolConfig,
    };
    if args.dflash2_model_dir.is_some()
        || args.mtp_model_dir.is_some()
        || args.mtp_draft_tokens.is_some()
        || resolve_prompt_lookup_config(&args)?.is_some()
        || args.scheduler_profile.is_some()
    {
        bail!("audio model serving does not accept generation scheduler or speculative decoding settings");
    }
    let audio = indextts
        .then(|| {
            ironmlx_runtime::core::audio_execution::AudioModelResources::prepared_indextts25(
                &ironmlx_runtime::core::data_root::data_root()?,
            )
        })
        .transpose()?;
    let manifest = EngineModelManifest {
        id: single_model_id(&args)?,
        path: model_dir,
        load_policy: EngineLoadPolicy::Preload,
        default: false,
        audio,
        decision: None,
        scheduler_profile: None,
        mtp_model_dir: None,
        mtp_draft_tokens: None,
        prompt_lookup: None,
        ngram_table: None,
        kv_precision: None,
    };
    let model = build_engine_model_config_for_pool(&args, manifest, None, "")?;
    let config = EnginePoolConfig {
        default_model: None,
        max_loaded_models: Some(1),
        models: vec![model],
    };
    let runtime_config = engine_runtime_config(&args)?;
    serve_runtime()?.block_on(server::engine::serve_engine_pool(config, runtime_config))
}

/// The context a DFlash2 launch serves when `--max-cache-cap` is not given:
/// the model's own choice for this machine, as in the engine pool.
fn dflash2_default_max_cache_cap(
    args: &ServeArgs,
    model_dir: &Path,
    family: Option<DFlash2TargetFamily>,
) -> usize {
    let mut options = SchedulerResolutionOptions::from(args);
    if family == Some(DFlash2TargetFamily::Qwen4Affine4) {
        // Concurrency only takes room that one request's context leaves.
        options.b_max = Some(1);
    }
    let cap = ironmlx_runtime::core::scheduler_resolution::model_default_max_cache_cap(
        &options,
        model_dir,
        ironmlx_runtime::core::flash_load::DraftWeights::DFlash2,
        storage_choices(args),
    );
    tracing::info!(
        max_cache_cap = cap,
        "DFlash2 default context for this machine"
    );
    cap
}

pub fn run(mut args: ServeArgs) -> Result<()> {
    if let Some(kv) = args.kv_quant.kv_precision() {
        ironmlx_lm::models::qwen4_moe::set_default_kv_precision(kv);
    }
    args.network_config = Some(server::security::ServerNetworkConfig::resolve(
        args.network_mode,
        &args.host,
        args.port,
        args.lan_host,
        args.security_bootstrap_stdin,
    )?);
    let dflash2 =
        args.model.is_some() && args.model_manifest.is_none() && args.dflash2_model_dir.is_some();
    let dflash2_family = dflash2
        .then(|| {
            args.model
                .as_deref()
                .and_then(|model| super::dflash2_target::model_dir_dflash2_family(Path::new(model)))
        })
        .flatten();
    install_m5_profile(&mut args, dflash2, dflash2_family);
    args.request_defaults.validate()?;
    if args.model.is_none() && args.request_defaults != RequestDefaultArgs::default() {
        bail!("the --default-* request options require --model");
    }
    if let Some(manifest_path) = args.model_manifest.clone() {
        return run_engine_pool(args, &manifest_path);
    }

    let Some(model_arg) = args.model.as_deref() else {
        return run_app_daemon(args);
    };

    let model_dir = PathBuf::from(model_arg);
    if !model_dir.exists() {
        return Err(anyhow::anyhow!(
            "--model must point to a local directory (got '{}'); HF hub auto-download is deferred",
            model_arg
        ));
    }

    if ironmlx_audio::indextts25::is_source_snapshot(&model_dir) {
        return run_audio_server(args, model_dir, true);
    }
    if matches!(
        read_model_type(&model_dir)?.as_str(),
        "qwen3_asr" | "nemotron_diarization" | "bandit_v2" | "breeze_tts"
    ) {
        return run_audio_server(args, model_dir, false);
    }

    let mut resolved_scheduler = if args.dflash2_model_dir.is_some() {
        let runtime_context = SchedulerAutotuneRuntimeContext::local_default(DEFAULT_MAX_CACHE_CAP);
        let mut scheduler_runtime_profile =
            resolve_scheduler_runtime_profile(&args, None, &runtime_context)?;
        if args.max_cache_cap.is_none() {
            scheduler_runtime_profile.config.max_cache_cap =
                dflash2_default_max_cache_cap(&args, &model_dir, dflash2_family);
        }
        ResolvedSchedulerRuntime {
            scheduler_config: SchedulerServeConfig {
                prefill_chunk_size: scheduler_runtime_profile.config.prefill_chunk_size,
                b_max: scheduler_runtime_profile.config.b_max,
                admission_deadline_ms: scheduler_runtime_profile.config.admission_deadline_ms,
                admission_queue_max: scheduler_runtime_profile.config.admission_queue_max,
                max_cache_cap: scheduler_runtime_profile.config.max_cache_cap,
                decode_cadence_mid_chunk_cap: scheduler_runtime_profile
                    .config
                    .decode_cadence_mid_chunk_cap,
            },
            scheduler_runtime_profile,
            profile_outcome: SchedulerProfileOutcome::DefaultWithoutProfile,
        }
    } else {
        resolve_scheduler_for_model(&args, &model_dir)?
    };

    let model_type = read_model_type(&model_dir)?;
    let architecture = ironmlx_lm::models::ModelArchitecture::from_model_type(&model_type)?;
    let dflash2_family = if args.dflash2_model_dir.is_some() {
        let config_path = model_dir.join("config.json");
        let config_raw: serde_json::Value = serde_json::from_reader(
            std::fs::File::open(&config_path)
                .with_context(|| format!("opening {}", config_path.display()))?,
        )
        .with_context(|| format!("parsing {}", config_path.display()))?;
        ensure_dflash2_serve_supported(
            &args,
            architecture,
            &config_raw,
            resolved_scheduler.scheduler_config,
        )?
    } else {
        None
    };
    if resolve_prompt_lookup_config(&args)?.is_some() && !architecture.supports_prompt_lookup() {
        bail!(
            "ironmlx serve --prompt-lookup requires a causal scheduler model; `{model_type}` is not supported"
        );
    }
    let mut load_timer = LoadStageTimer::start(single_model_id(&args)?);
    if let Some(family) = dflash2_family {
        return run_dflash2(
            &args,
            &model_dir,
            architecture,
            family,
            resolved_scheduler,
            load_timer,
        );
    }
    let qwen4_mtp = architecture == ironmlx_lm::models::ModelArchitecture::Qwen4Moe
        && args.mtp_model_dir.is_some();
    let draft_bytes = if qwen4_mtp {
        ironmlx_lm::models::qwen4_moe::mtp::embedded_weight_bytes(&model_dir)?
    } else {
        0
    };
    let plan = |bytes| {
        flash_load_plan(
            &args,
            &model_dir,
            architecture,
            resolved_scheduler.scheduler_config,
            bytes,
        )
    };
    let (flash_plan, mtp_disabled_for_memory) = match plan(draft_bytes) {
        Err(error)
            if qwen4_mtp && ironmlx_runtime::core::load_error::is_load_memory_shortfall(&error) =>
        {
            // Still validate the requested pair below before serving anything.
            tracing::warn!(%error, "Qwen4 MTP does not fit; retrying this load without MTP");
            (plan(0)?, true)
        }
        result => (result?, false),
    };
    if let Some(plan) = &flash_plan {
        ironmlx_runtime::core::scheduler_resolution::limit_scheduler_b_max(
            &mut resolved_scheduler,
            plan.max_sequences(),
        );
    }
    if flash_plan.is_none() {
        check_startup_memory_limits(&args, &model_dir, args.mtp_model_dir.as_deref())?;
    }
    // open_multimodal so Qwen VL checkpoints retain vision_tower.* keys.
    let loader = if let Some(plan) = &flash_plan {
        plan.open_loader(&model_dir)?
    } else {
        Loader::open_multimodal(&model_dir).context("Loader::open_multimodal")?
    };
    load_timer.finish("main_weights");
    if flash_plan.is_none() {
        // Flash keeps its own bounded residency for the weights it retains.
        ironmlx_runtime::core::resident_weights::pin_loaded_weights(
            args.resident_weights,
            &single_model_id(&args)?,
            loader.loaded_tensors(),
            loader.loaded_tensor_bytes(),
        );
    }
    let component_bytes = loader.loaded_tensor_component_bytes();
    let static_memory_estimate =
        StaticMemoryEstimate::from_allocated_weights(component_bytes.text, component_bytes.vision);
    let mtp_config = resolve_serve_mtp_config(
        &args,
        architecture,
        loader.config_raw_value(),
        resolved_scheduler.scheduler_config,
    )?;
    let mtp_config = mtp_config.filter(|_| !mtp_disabled_for_memory);
    if apply_adaptive_mtp_scheduler_defaults(
        &args,
        architecture,
        mtp_config.is_some(),
        &mut resolved_scheduler,
    ) {
        tracing::info!(
            "ironmlx serve: adaptive MTP scheduler default applied b_max={}",
            resolved_scheduler.scheduler_config.b_max
        );
    }
    let ResolvedSchedulerRuntime {
        scheduler_runtime_profile,
        scheduler_config,
        ..
    } = resolved_scheduler;
    let tokenizer = Tokenizer::from_loader(&loader).context("Tokenizer::from_loader")?;
    let vision_input = if architecture == ironmlx_lm::models::ModelArchitecture::DiffusionGemma {
        None
    } else {
        Some(
            ironmlx_lm::core::vision_input::VisionInputConfig::from_causal_loader(
                architecture,
                &loader,
                args.max_image_pixels,
            )?,
        )
    };

    match architecture {
        ironmlx_lm::models::ModelArchitecture::Qwen35Dense => {
            let mut model = ironmlx_lm::models::Qwen35Model::from_loader(&loader)
                .context("Qwen35Model::from_loader")?;
            model.configure_m1_profile(args.m1_profile);
            drop(loader);
            if let Some(mtp_config) = mtp_config.clone() {
                serve_with_mtp_model(
                    model,
                    tokenizer,
                    mtp_config,
                    &args,
                    scheduler_config,
                    scheduler_runtime_profile,
                    vision_input,
                    static_memory_estimate,
                    load_timer,
                )
            } else {
                serve_with_model(
                    model,
                    tokenizer,
                    &args,
                    scheduler_config,
                    scheduler_runtime_profile,
                    vision_input,
                    static_memory_estimate,
                    load_timer,
                )
            }
        }
        ironmlx_lm::models::ModelArchitecture::Qwen35Moe => {
            // MoE models hold their own Array refs. Dropping the loader before
            // serving lets the first-forward gate/up fusion free the split
            // expert weights instead of keeping a second resident copy.
            match qwen_moe_serve_model(loader.config_raw_value()) {
                QwenMoeServeModel::Qwen35 => {
                    let model = ironmlx_lm::models::Qwen35MoeModel::from_loader(&loader)
                        .context("Qwen35MoeModel::from_loader")?;
                    drop(loader);
                    if let Some(mtp_config) = mtp_config.clone() {
                        serve_with_mtp_model(
                            model,
                            tokenizer,
                            mtp_config,
                            &args,
                            scheduler_config,
                            scheduler_runtime_profile,
                            vision_input,
                            static_memory_estimate,
                            load_timer,
                        )
                    } else {
                        serve_with_model(
                            model,
                            tokenizer,
                            &args,
                            scheduler_config,
                            scheduler_runtime_profile,
                            vision_input,
                            static_memory_estimate,
                            load_timer,
                        )
                    }
                }
                QwenMoeServeModel::Qwen36 => {
                    let model = ironmlx_lm::models::Qwen36MoeModel::from_loader(&loader)
                        .context("Qwen36MoeModel::from_loader")?;
                    drop(loader);
                    if let Some(mtp_config) = mtp_config.clone() {
                        serve_with_mtp_model(
                            model,
                            tokenizer,
                            mtp_config,
                            &args,
                            scheduler_config,
                            scheduler_runtime_profile,
                            vision_input,
                            static_memory_estimate,
                            load_timer,
                        )
                    } else {
                        serve_with_model(
                            model,
                            tokenizer,
                            &args,
                            scheduler_config,
                            scheduler_runtime_profile,
                            vision_input,
                            static_memory_estimate,
                            load_timer,
                        )
                    }
                }
            }
        }
        ironmlx_lm::models::ModelArchitecture::Gemma4 => {
            let model = ironmlx_lm::models::Gemma4Model::from_loader(&loader)
                .context("Gemma4Model::from_loader")?;
            ironmlx_runtime::core::resident_weights::pin_derived_weights(
                &single_model_id(&args)?,
                ironmlx_lm::core::Model::derived_weight_arrays(&model),
            );
            // The model holds its own Array refs; dropping the loader before
            // serving frees the checkpoint tensors it replaced with derived
            // copies (fused q/k/v and gate/up) instead of keeping both.
            drop(loader);
            if let Some(mtp_config) = mtp_config.clone() {
                serve_with_gemma4_drafter_model(
                    model,
                    tokenizer,
                    &model_dir,
                    static_memory_estimate,
                    mtp_config,
                    &args,
                    scheduler_config,
                    scheduler_runtime_profile,
                    vision_input,
                    load_timer,
                )
            } else {
                serve_with_model(
                    model,
                    tokenizer,
                    &args,
                    scheduler_config,
                    scheduler_runtime_profile,
                    vision_input,
                    static_memory_estimate,
                    load_timer,
                )
            }
        }
        ironmlx_lm::models::ModelArchitecture::Qwen38FlashNext => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::FlashNext(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Flash-Next load plan missing");
            };
            anyhow::ensure!(mtp_config.is_none(), "Flash-Next has no MTP head");
            let model = plan.build_model(&loader, args.resident_weights)?;
            record_flash_residency(&args, model.weight_residency_report())?;
            // Flash's retained weights were read and evaluated on the load
            // thread; only the deferred vision tower remains cold.
            let mut static_memory_estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            static_memory_estimate.allocated.vision = false;
            drop(loader);
            // Flash pages its own history; the generic active-KV offload does not apply.
            let mut flash_args = args.clone();
            flash_args.active_kv_offload = false;
            serve_with_model(
                model,
                tokenizer,
                &flash_args,
                scheduler_config,
                scheduler_runtime_profile,
                vision_input,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Qwen4Moe => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::Qwen4(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Qwen4 MoE load plan missing");
            };
            let mut model = plan.build_model(&loader, args.resident_weights)?;
            // Qwen4's retained weights were read and evaluated on the load
            // thread; only the deferred vision tower remains cold.
            let mut static_memory_estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            static_memory_estimate.allocated.vision = false;
            drop(loader);
            model.finish_load()?;
            record_flash_residency(&args, model.weight_residency_report())?;
            // Qwen4 pages its own history; the generic active-KV offload does not apply.
            let mut qwen4_args = args.clone();
            qwen4_args.active_kv_offload = false;
            if let Some(mtp) = mtp_config {
                return serve_with_mtp_model(
                    model,
                    tokenizer,
                    mtp,
                    &qwen4_args,
                    scheduler_config,
                    scheduler_runtime_profile,
                    vision_input,
                    static_memory_estimate,
                    load_timer,
                );
            }
            serve_with_model(
                model,
                tokenizer,
                &qwen4_args,
                scheduler_config,
                scheduler_runtime_profile,
                vision_input,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Glm4MoeLite => {
            let model = ironmlx_lm::models::Glm4MoeLiteModel::from_loader(&loader)
                .context("Glm4MoeLiteModel::from_loader")?;
            drop(loader);
            serve_with_model(
                model,
                tokenizer,
                &args,
                scheduler_config,
                scheduler_runtime_profile,
                None,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Llama => {
            let model = ironmlx_lm::models::LlamaModel::from_loader(&loader)
                .context("LlamaModel::from_loader")?;
            drop(loader);
            serve_with_model(
                model,
                tokenizer,
                &args,
                scheduler_config,
                scheduler_runtime_profile,
                None,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::Inkling2 => {
            let model = ironmlx_lm::models::Inkling2Model::from_loader(&loader)
                .context("Inkling2Model::from_loader")?;
            if let Some(mtp) = mtp_config {
                if args.kv_quant.turboquant_bits().is_some() || args.active_kv_offload {
                    bail!("Inkling DSpark requires native KV cache without active KV offload");
                }
                let path = mtp.model_dir.join("mtp.safetensors");
                let draft =
                    ironmlx_lm::models::DFlash2DraftModel::from_inkling_sidecar(&loader, &path)?;
                drop(loader);
                draft
                    .prewarm_on(&model)
                    .context("Inkling DSpark drafter prewarm")?;
                let estimate = StaticMemoryEstimate::from_allocated_weights(
                    component_bytes
                        .text
                        .saturating_add(std::fs::metadata(path)?.len() as usize),
                    component_bytes.vision,
                );
                let sampling_defaults = single_model_sampling_defaults(&args, &tokenizer)?;
                let (startup, load) = DFlash2Startup::start(&args, &model_dir)?;
                let router = startup.runtime.block_on(server::build_dflash2_router(
                    Arc::clone(&startup.registry),
                    model,
                    draft,
                    tokenizer,
                    single_model_id(&args)?,
                    scheduler_config.prefill_chunk_size,
                    1,
                    scheduler_config.admission_deadline_ms,
                    1,
                    scheduler_config.admission_queue_max,
                    scheduler_config.max_cache_cap,
                    mtp.draft_tokens + 1,
                    Default::default(),
                    None,
                    resolve_dflash2_prefix_lru_cache_config(&args)?,
                    resolve_dflash2_prefix_disk_config(&args)?,
                    scheduler_runtime_profile,
                    estimate,
                    vision_input.context("missing Inkling vision input")?,
                    Arc::clone(&startup.metrics),
                    sampling_defaults,
                    args.request_defaults.max_output_tokens,
                    None,
                    None,
                    companion_options(&args)?,
                ))?;
                return startup.serve(load, router);
            }
            drop(loader);
            serve_with_model(
                model,
                tokenizer,
                &args,
                scheduler_config,
                scheduler_runtime_profile,
                vision_input,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::MuseGlimmer => {
            let model = ironmlx_lm::models::MuseGlimmerModel::from_loader(&loader)
                .context("MuseGlimmerModel::from_loader")?;
            drop(loader);
            serve_with_model(
                model,
                tokenizer,
                &args,
                scheduler_config,
                scheduler_runtime_profile,
                vision_input,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::MiniCpmV46 => {
            // MiniCpmV46Model serves text + single-image VL (vision_input set above).
            let model = ironmlx_lm::models::minicpmv4_6::model_from_loader(&loader)
                .context("minicpmv4_6::model_from_loader")?;
            drop(loader);
            serve_with_model(
                model,
                tokenizer,
                &args,
                scheduler_config,
                scheduler_runtime_profile,
                vision_input,
                static_memory_estimate,
                load_timer,
            )
        }
        ironmlx_lm::models::ModelArchitecture::DiffusionGemma => {
            let cfg = ironmlx_lm::models::DiffusionGemmaConfig::from_loader(&loader)
                .context("DiffusionGemmaConfig::from_loader")?;
            let vision_input = ironmlx_lm::models::diffusion_gemma::vision_input_config(&cfg)?;
            let generation_config =
                ironmlx_lm::models::DiffusionGemmaGenerationConfig::from_loader(&loader)
                    .context("DiffusionGemmaGenerationConfig::from_loader")?;
            let model = ironmlx_lm::models::DiffusionGemmaModel::from_loader(&loader)
                .context("DiffusionGemmaModel::from_loader")?;
            load_timer.finish("model_build");
            let model_weight_bytes = loader.loaded_tensor_bytes();
            drop(loader);
            serve_with_diffusion_gemma_model(
                model,
                tokenizer,
                generation_config,
                model_weight_bytes,
                &args,
                vision_input,
            )
        }
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod scheduler_profile_tests {
    use ironmlx_runtime::core::scheduler_resolution::{
        check_loaded_scheduler_profile_health, default_scheduler_runtime_profile,
        SchedulerProfileOutcome, SchedulerProfileSource,
    };
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use clap::Parser;

    use super::{apply_m5_profile_defaults, DFlash2TargetFamily};
    use crate::cli::Command;
    use ironmlx_runtime::core::scheduler_profile_store::SchedulerProfileStore;
    use {
        ironmlx_runtime::core::engine_pool::EngineLoadPolicy,
        ironmlx_runtime::core::engine_pool::EngineModelManifest,
    };
    use {
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneCacheState,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneProfileConfig,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneProfileHealthStatus,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeContext,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeProfile,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeRule,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeRuleCondition,
        ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneScenario,
        ironmlx_runtime::core::scheduler_autotune::SCHEDULER_AUTOTUNE_SCHEMA_VERSION,
    };

    use super::{
        apply_adaptive_mtp_scheduler_defaults, build_engine_model_config_for_pool,
        ensure_dflash2_serve_supported, load_scheduler_profile_for_model, qwen_moe_serve_model,
        read_engine_pool_manifest, resolve_active_kv_offload_config,
        resolve_dflash2_prefix_disk_config, resolve_dflash2_prefix_lru_cache_config,
        resolve_dflash2_tensor_batch_width, resolve_engine_paged_prefix_cache_settings,
        resolve_memory_limit_bytes, resolve_model_ttl, resolve_paged_prefix_cache_config,
        resolve_prefix_lru_cache_config, resolve_prompt_lookup_config,
        resolve_scheduler_runtime_profile, resolve_scheduler_serve_config,
        resolve_serve_mtp_config, single_model_id, KvQuantArg, QwenMoeServeModel,
        ResolvedSchedulerRuntime, SchedulerServeConfig, ServeArgs,
    };
    use super::{paged_prefix_cache_root, DEFAULT_PAGED_PREFIX_CACHE_DIR};
    use std::path::Path;

    fn profile_config() -> SchedulerAutotuneProfileConfig {
        SchedulerAutotuneProfileConfig {
            b_max: 2,
            prefill_chunk_size: 1024,
            admission_deadline_ms: 7,
            admission_queue_max: 16,
            max_cache_cap: 8192,
            decode_cadence_mid_chunk_cap: 384,
        }
    }

    fn runtime_profile() -> SchedulerAutotuneRuntimeProfile {
        SchedulerAutotuneRuntimeProfile {
            schema_version: SCHEDULER_AUTOTUNE_SCHEMA_VERSION,
            model_name: "test-model".to_string(),
            hardware_label: "test-host".to_string(),
            runtime_context: runtime_context(),
            config: profile_config(),
            rules: vec![SchedulerAutotuneRuntimeRule {
                when: SchedulerAutotuneRuntimeRuleCondition {
                    prompt_len_gte: 8192,
                    max_new_tokens_gte: 512,
                    effective_concurrency_gte: 2,
                },
                config: SchedulerAutotuneProfileConfig {
                    prefill_chunk_size: 2048,
                    decode_cadence_mid_chunk_cap: 512,
                    ..profile_config()
                },
            }],
            metadata:
                ironmlx_runtime::core::scheduler_autotune::SchedulerAutotuneRuntimeProfileMetadata::synthetic(
                    1811606400000,
                ),
        }
    }

    fn runtime_context() -> SchedulerAutotuneRuntimeContext {
        SchedulerAutotuneRuntimeContext::local_default(8192)
    }

    fn base_args() -> ServeArgs {
        ServeArgs {
            model: Some("/tmp/model".to_string()),
            model_id: None,
            model_manifest: None,
            voice_profile_dir: None,
            max_loaded_models: None,
            memory_limit_total_gb: None,
            memory_limit_model_gb: None,
            port: 8080,
            host: "127.0.0.1".to_string(),
            network_mode: crate::server::security::NetworkMode::Local,
            lan_host: None,
            security_bootstrap_stdin: false,
            network_config: Some(
                crate::server::security::ServerNetworkConfig::local("127.0.0.1", 8080).unwrap(),
            ),
            prefill_chunk_size: None,
            b_max: None,
            admission_deadline_ms: None,
            admission_queue_max: None,
            max_cache_cap: None,
            max_image_pixels: None,
            decode_cadence_mid_chunk_cap: None,
            scheduler_profile: None,
            scheduler_autotune_report: false,
            mtp_model_dir: None,
            mtp_draft_tokens: None,
            dflash2_model_dir: None,
            dflash2_block_size: None,
            dflash2_draft_bits: None,
            dflash2_tree_max_nodes: None,
            m5_dflash2_profile: ironmlx_core::m5_profile::M5ProfileMode::Auto,
            m1_profile: ironmlx_core::m1_profile::M1ProfileMode::Off,
            qwen4_m1_dflash2: ironmlx_core::m1_profile::M1ProfileMode::Off,
            ane: ironmlx_core::m5_profile::AneMode::Auto,
            dflash2_position_keyed_sampling: false,
            dflash2_tensor_batch_max_width: None,
            prompt_lookup: false,
            prompt_lookup_min_ngram: None,
            prompt_lookup_max_ngram: None,
            prompt_lookup_max_draft_tokens: None,
            prompt_lookup_history_window_tokens: None,
            prompt_lookup_max_index_entries: None,
            prompt_lookup_cross_request: false,
            kv_quant: KvQuantArg::None,
            paged_prefix_cache_dir: None,
            paged_prefix_cache_block_size:
                ironmlx_runtime::core::cache::prefix_store::DEFAULT_PAGED_PREFIX_CACHE_BLOCK_SIZE,
            paged_prefix_cache_max_pages: None,
            prefix_save_mode: Default::default(),
            ssd_prefix_cache_max_gb: None,
            ssd_prefix_cache_auto: false,
            prefix_lru_cache_max_bytes: None,
            model_ttl_minutes: None,
            active_kv_offload: false,
            active_kv_offload_dir: None,
            resident_weights: Default::default(),
            ngram_table: None,
            request_defaults: Default::default(),
        }
    }

    #[test]
    fn single_model_id_prefers_explicit_public_identifier() {
        let mut args = base_args();
        args.model_id = Some("mlx-community/Qwen3.8-27B-4bit".to_string());

        assert_eq!(
            single_model_id(&args).expect("model id"),
            "mlx-community/Qwen3.8-27B-4bit"
        );
    }

    #[test]
    fn memory_limit_gigabytes_resolve_to_bytes() {
        assert_eq!(
            resolve_memory_limit_bytes(Some(2), "--memory-limit-total-gb").unwrap(),
            Some(2 * ironmlx_runtime::core::scheduler_resolution::BYTES_PER_GIB)
        );
        assert_eq!(
            resolve_memory_limit_bytes(None, "--memory-limit-total-gb").unwrap(),
            None
        );
    }

    #[test]
    fn request_default_options_are_held_to_their_ranges() {
        use super::RequestDefaultArgs;
        let good = RequestDefaultArgs {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(20),
            repetition_penalty: Some(1.1),
            max_output_tokens: Some(512),
        };
        good.validate().unwrap();
        assert_eq!(good.sampling().temperature, Some(0.0));
        assert_eq!(good.sampling().top_k, Some(20));
        RequestDefaultArgs::default().validate().unwrap();
        type Break = fn(&mut RequestDefaultArgs);
        let breaks: [Break; 6] = [
            |d| d.temperature = Some(f32::NAN),
            |d| d.temperature = Some(-0.5),
            |d| d.top_p = Some(0.0),
            |d| d.top_k = Some(0),
            |d| d.repetition_penalty = Some(-1.0),
            |d| d.max_output_tokens = Some(0),
        ];
        for change in breaks {
            let mut bad = good.clone();
            change(&mut bad);
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_failed_startup_load_names_its_code_for_the_app() {
        use ironmlx_runtime::core::runtime_config::{EnginePoolMemoryLimits, MemoryDemand};
        let error = EnginePoolMemoryLimits {
            total_memory_limit_bytes: Some(5 << 30),
            model_memory_limit_bytes: None,
        }
        .check_total_memory_limit(
            "m",
            MemoryDemand {
                needed_bytes: 38 << 30,
                in_use_bytes: 0,
                adaptive: true,
            },
        )
        .unwrap_err()
        .context("launch wording");
        let line = super::startup_load_failure_line(&error).unwrap();
        let json = line.strip_prefix("ironmlx_startup_load_failed ").unwrap();
        let failure: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(failure["code"], "total_memory_limit_exceeded");
        let message = failure["message"].as_str().unwrap();
        assert!(message.contains("needs up to 38.0 GB, and the limit is 5.0 GB"));
        assert!(!line.contains('\n'));
        assert!(super::startup_load_failure_line(&anyhow::anyhow!("disk on fire")).is_none());
    }

    #[test]
    fn dflash2_serve_policy_is_strictly_isolated_and_supports_multiple_sequences() {
        let draft_dir = unique_temp_dir("dflash2-serve-policy");
        std::fs::create_dir_all(&draft_dir).expect("create draft dir");
        let mut args = base_args();
        args.dflash2_model_dir = Some(draft_dir.clone());
        let config = SchedulerServeConfig {
            b_max: 1,
            ..SchedulerServeConfig::default()
        };
        ensure_dflash2_serve_supported(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            config,
        )
        .expect("valid isolated DFlash2 policy");

        let mut concurrent = config;
        concurrent.b_max = 2;
        ensure_dflash2_serve_supported(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            concurrent,
        )
        .expect("DFlash2 must accept multi-sequence mode");

        let mut empty = config;
        empty.b_max = 0;
        let error = ensure_dflash2_serve_supported(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            empty,
        )
        .expect_err("DFlash2 must reject zero max sequences");
        assert!(format!("{error:#}").contains("greater than zero"));

        args.mtp_model_dir = Some(draft_dir.clone());
        let error = ensure_dflash2_serve_supported(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            config,
        )
        .expect_err("DFlash2 must reject MTP mixing");
        assert!(format!("{error:#}").contains("cannot be combined with MTP"));
        std::fs::remove_dir_all(draft_dir).expect("remove draft dir");
    }

    #[test]
    fn dflash2_serve_accepts_a_prefix_cache_dir_but_not_kv_quant_or_offload() {
        let draft_dir = unique_temp_dir("dflash2-serve-prefix-disk");
        std::fs::create_dir_all(&draft_dir).expect("create draft dir");
        let config = SchedulerServeConfig {
            b_max: 1,
            ..SchedulerServeConfig::default()
        };
        let supported = |args: &ServeArgs| {
            ensure_dflash2_serve_supported(
                args,
                ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
                &serde_json::json!({}),
                config,
            )
        };
        let mut args = base_args();
        args.dflash2_model_dir = Some(draft_dir.clone());
        args.paged_prefix_cache_dir = Some(draft_dir.join("cache"));
        let error = supported(&args).expect_err("a directory without the memory limit");
        assert!(format!("{error:#}").contains("requires --prefix-lru-cache-max-bytes"));

        args.prefix_lru_cache_max_bytes = Some(4096);
        supported(&args).expect("DFlash2 accepts a prefix cache directory");

        args.active_kv_offload = true;
        let error = supported(&args).expect_err("DFlash2 must reject active KV offload");
        assert!(format!("{error:#}").contains("has not qualified"));
        std::fs::remove_dir_all(draft_dir).expect("remove draft dir");
    }

    #[test]
    fn m5_profile_defaults_apply_only_to_unset_dflash2_options() {
        let mut args = base_args();
        apply_m5_profile_defaults(&mut args, true, true, DFlash2TargetFamily::Qwen35Dense);
        assert_eq!(args.dflash2_tree_max_nodes, Some(15));
        assert_eq!(args.admission_deadline_ms, Some(0));

        let mut explicit = base_args();
        explicit.dflash2_tree_max_nodes = Some(0);
        explicit.admission_deadline_ms = Some(9);
        apply_m5_profile_defaults(&mut explicit, true, true, DFlash2TargetFamily::Qwen35Dense);
        assert_eq!(explicit.dflash2_tree_max_nodes, Some(0));
        assert_eq!(explicit.admission_deadline_ms, Some(9));

        let mut inactive = base_args();
        apply_m5_profile_defaults(&mut inactive, true, false, DFlash2TargetFamily::Qwen35Dense);
        assert_eq!(inactive.dflash2_tree_max_nodes, Some(0));
        assert_eq!(inactive.admission_deadline_ms, None);

        let mut not_dflash2 = base_args();
        apply_m5_profile_defaults(
            &mut not_dflash2,
            false,
            true,
            DFlash2TargetFamily::Qwen35Dense,
        );
        assert_eq!(not_dflash2.dflash2_tree_max_nodes, None);
        assert_eq!(not_dflash2.admission_deadline_ms, None);

        // Qwen4 has no admission window, whether or not the profile is active.
        for active in [false, true] {
            let mut qwen4 = base_args();
            apply_m5_profile_defaults(&mut qwen4, true, active, DFlash2TargetFamily::Qwen4Affine4);
            assert_eq!(qwen4.admission_deadline_ms, Some(0));
            let mut explicit = base_args();
            explicit.admission_deadline_ms = Some(9);
            apply_m5_profile_defaults(
                &mut explicit,
                true,
                active,
                DFlash2TargetFamily::Qwen4Affine4,
            );
            assert_eq!(explicit.admission_deadline_ms, Some(9));
        }
        let mut flash_next = base_args();
        apply_m5_profile_defaults(
            &mut flash_next,
            true,
            true,
            DFlash2TargetFamily::Qwen38FlashNext,
        );
        assert_eq!(flash_next.admission_deadline_ms, None);
    }

    #[test]
    fn m1_profile_is_explicit_and_independent_of_m5() {
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: ServeArgs,
        }
        let defaults = Wrapper::try_parse_from(["serve"]).unwrap();
        assert_eq!(
            defaults.args.m1_profile,
            ironmlx_core::m1_profile::M1ProfileMode::Off
        );
        let enabled = Wrapper::try_parse_from([
            "serve",
            "--m1-profile",
            "auto",
            "--m5-dflash2-profile",
            "off",
        ])
        .unwrap();
        assert_eq!(
            enabled.args.m1_profile,
            ironmlx_core::m1_profile::M1ProfileMode::Auto
        );
        assert_eq!(
            enabled.args.m5_dflash2_profile,
            ironmlx_core::m5_profile::M5ProfileMode::Off
        );
        assert!(Wrapper::try_parse_from(["serve", "--m1-profile", "on"]).is_err());
    }

    #[test]
    fn m5_profile_flag_parses_auto_and_off() {
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: ServeArgs,
        }
        let default = Wrapper::try_parse_from(["serve"]).expect("defaults parse");
        assert_eq!(
            default.args.m5_dflash2_profile,
            ironmlx_core::m5_profile::M5ProfileMode::Auto
        );
        assert_eq!(default.args.dflash2_tree_max_nodes, None);
        let off =
            Wrapper::try_parse_from(["serve", "--m5-dflash2-profile", "off"]).expect("off parses");
        assert_eq!(
            off.args.m5_dflash2_profile,
            ironmlx_core::m5_profile::M5ProfileMode::Off
        );
        assert!(Wrapper::try_parse_from(["serve", "--m5-dflash2-profile", "on"]).is_err());
    }

    #[test]
    fn ane_flag_defaults_to_auto_and_parses_off() {
        use ironmlx_core::m5_profile::AneMode;
        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: ServeArgs,
        }
        let default = Wrapper::try_parse_from(["serve"]).expect("defaults parse");
        assert_eq!(default.args.ane, AneMode::Auto);
        let off = Wrapper::try_parse_from(["serve", "--ane", "off"]).expect("off parses");
        assert_eq!(off.args.ane, AneMode::Off);
        let auto = Wrapper::try_parse_from(["serve", "--ane", "auto"]).expect("auto parses");
        assert_eq!(auto.args.ane, AneMode::Auto);
        assert!(Wrapper::try_parse_from(["serve", "--ane", "on"]).is_err());
    }

    #[test]
    fn dflash2_tensor_batch_width_uses_certified_default_and_max_sequence_cap() {
        let mut args = base_args();
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 8, true), (4, 4));
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 2, true), (4, 2));
        // A target without certified tensor batching (Qwen3.6 MoE) runs width 1.
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 8, false), (4, 1));

        args.dflash2_tensor_batch_max_width = Some(6);
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 3, true), (6, 3));

        args.dflash2_tensor_batch_max_width = Some(1);
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 8, true), (1, 1));

        args.dflash2_tensor_batch_max_width = Some(6);
        args.dflash2_tree_max_nodes = Some(15);
        assert_eq!(resolve_dflash2_tensor_batch_width(&args, 8, true), (6, 1));
    }

    #[test]
    fn serve_engine_pool_manifest_parses_load_policies() {
        let temp_dir = unique_temp_dir("serve-engine-pool-manifest");
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");
        let manifest_path = temp_dir.join("models.json");
        std::fs::write(
            &manifest_path,
            r#"{
                "default_model": "alpha",
                "max_loaded_models": 1,
                "models": [
                    {"id": "alpha", "path": "/models/alpha"},
                    {"id": "beta", "path": "/models/beta", "load_policy": "preload"}
                ]
            }"#,
        )
        .expect("write manifest");

        let manifest = read_engine_pool_manifest(&manifest_path).expect("manifest");

        assert_eq!(manifest.default_model.as_deref(), Some("alpha"));
        assert_eq!(manifest.max_loaded_models, Some(1));
        assert_eq!(manifest.models[0].id, "alpha");
        assert_eq!(manifest.models[0].load_policy, EngineLoadPolicy::Lazy);
        assert_eq!(manifest.models[1].load_policy, EngineLoadPolicy::Preload);
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    #[test]
    fn serve_paged_prefix_cache_uses_engine_model_id_namespace() {
        let prefix_dir = unique_temp_dir("serve-prefix-engine-id");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());

        let cfg = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "manifest-alpha",
        )
        .expect("prefix config")
        .expect("enabled");

        assert_eq!(cfg.model_id, "manifest-alpha");
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_active_kv_offload_disabled_by_default() {
        let args = base_args();

        let cfg = resolve_active_kv_offload_config(&args).expect("active kv config");

        assert!(!cfg.enabled);
        assert_eq!(
            cfg.root,
            ironmlx_runtime::core::cache::active_kv::default_active_kv_offload_dir()
        );
    }

    #[test]
    fn serve_active_kv_offload_uses_default_dir_when_enabled() {
        let mut args = base_args();
        args.active_kv_offload = true;

        let cfg = resolve_active_kv_offload_config(&args).expect("active kv config");

        assert!(cfg.enabled);
        assert_eq!(
            cfg.root,
            ironmlx_runtime::core::cache::active_kv::default_active_kv_offload_dir()
        );
    }

    #[test]
    fn serve_active_kv_offload_uses_custom_dir() {
        let root = unique_temp_dir("serve-active-kv-root");
        let mut args = base_args();
        args.active_kv_offload = true;
        args.active_kv_offload_dir = Some(root.clone());

        let cfg = resolve_active_kv_offload_config(&args).expect("active kv config");

        assert!(cfg.enabled);
        assert_eq!(cfg.root, root);
    }

    #[test]
    fn serve_model_ttl_minutes_resolves_positive_duration() {
        let mut args = base_args();
        args.model_ttl_minutes = Some(30);

        let ttl = resolve_model_ttl(&args).expect("model ttl");

        assert_eq!(ttl, Some(std::time::Duration::from_secs(30 * 60)));
    }

    #[test]
    fn serve_model_ttl_minutes_zero_disables_ttl() {
        let mut args = base_args();
        args.model_ttl_minutes = Some(0);

        let ttl = resolve_model_ttl(&args).expect("model ttl");

        assert_eq!(ttl, None);
    }

    #[test]
    fn serve_engine_pool_skips_disabled_model_scheduler_profile_resolution() {
        let args = base_args();
        let manifest_model = EngineModelManifest {
            audio: None,
            decision: None,
            id: "disabled-exp".to_string(),
            path: PathBuf::from("/tmp/ironmlx-disabled-model-does-not-exist"),
            load_policy: EngineLoadPolicy::Disabled,
            default: false,
            scheduler_profile: Some(PathBuf::from(
                "/tmp/ironmlx-disabled-profile-does-not-exist.json",
            )),
            mtp_model_dir: None,
            mtp_draft_tokens: None,
            prompt_lookup: None,
            ngram_table: None,
            kv_precision: None,
        };

        let config = build_engine_model_config_for_pool(&args, manifest_model, None, "test-host")
            .expect("disabled models must not resolve scheduler profiles");

        assert_eq!(config.id, "disabled-exp");
        assert_eq!(config.load_policy, EngineLoadPolicy::Disabled);
    }

    #[test]
    fn serve_engine_pool_gemma4_drafter_default_scheduler_uses_bmax_four() {
        let temp_dir = unique_temp_dir("serve-engine-pool-gemma4-drafter");
        let model_dir = temp_dir.join("gemma4-base");
        let mtp_dir = temp_dir.join("gemma4-assistant");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::create_dir_all(&mtp_dir).expect("create mtp dir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text"}}"#,
        )
        .expect("write config");
        std::fs::write(
            model_dir.join("generation_config.json"),
            r#"{"do_sample":true,"temperature":1.0,"top_k":64}"#,
        )
        .expect("write generation config");
        std::fs::write(
            mtp_dir.join("config.json"),
            r#"{"model_type":"gemma4_assistant"}"#,
        )
        .expect("write assistant config");
        let args = base_args();
        let manifest_model = EngineModelManifest {
            audio: None,
            decision: None,
            id: "gemma4-manifest".to_string(),
            path: model_dir,
            load_policy: EngineLoadPolicy::Lazy,
            default: true,
            scheduler_profile: None,
            mtp_model_dir: Some(mtp_dir),
            mtp_draft_tokens: Some(2),
            prompt_lookup: None,
            ngram_table: None,
            kv_precision: None,
        };

        let config = build_engine_model_config_for_pool(&args, manifest_model, None, "test-host")
            .expect("build manifest model config");

        assert_eq!(
            config
                .scheduler_runtime_profile
                .as_ref()
                .expect("causal scheduler profile")
                .config
                .b_max,
            4
        );
        assert_eq!(config.sampling_defaults.temperature, Some(1.0));
        assert_eq!(config.sampling_defaults.top_k, Some(64));
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    #[test]
    fn serve_engine_pool_preserves_prompt_lookup_source_config() {
        let temp_dir = unique_temp_dir("serve-engine-pool-prompt-lookup");
        let model_dir = temp_dir.join("qwen-base");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::write(model_dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#)
            .expect("write config");
        let args = base_args();
        let prompt_lookup = ironmlx_runtime::core::prompt_lookup::PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 5,
            max_draft_tokens: 3,
            history_window_tokens: 4096,
            max_index_entries: 8192,
            cross_request: true,
        };
        let manifest_model = EngineModelManifest {
            audio: None,
            decision: None,
            id: "qwen-prompt-lookup".to_string(),
            path: model_dir,
            load_policy: EngineLoadPolicy::Lazy,
            default: true,
            scheduler_profile: None,
            mtp_model_dir: None,
            mtp_draft_tokens: None,
            prompt_lookup: Some(prompt_lookup),
            ngram_table: None,
            kv_precision: None,
        };

        let config = build_engine_model_config_for_pool(&args, manifest_model, None, "test-host")
            .expect("build prompt lookup manifest config");

        assert_eq!(config.prompt_lookup, Some(prompt_lookup));
        assert_eq!(
            config
                .scheduler_runtime_profile
                .as_ref()
                .expect("causal scheduler profile")
                .runtime_context
                .speculative
                .mode,
            ironmlx_runtime::core::scheduler_autotune::SchedulerSpeculativeMode::PromptLookup
        );
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    #[test]
    fn serve_engine_pool_preserves_hybrid_source_config() {
        let temp_dir = unique_temp_dir("serve-engine-pool-hybrid");
        let model_dir = temp_dir.join("qwen-base");
        let mtp_dir = temp_dir.join("qwen-mtp");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::create_dir_all(&mtp_dir).expect("create MTP dir");
        std::fs::write(model_dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#)
            .expect("write model config");
        std::fs::write(
            mtp_dir.join("config.json"),
            r#"{"model_type":"qwen3_5_mtp"}"#,
        )
        .expect("write MTP config");
        let args = base_args();
        let prompt_lookup = ironmlx_runtime::core::prompt_lookup::PromptLookupConfig::default();
        let manifest_model = EngineModelManifest {
            audio: None,
            decision: None,
            id: "qwen-hybrid".to_string(),
            path: model_dir,
            load_policy: EngineLoadPolicy::Lazy,
            default: true,
            scheduler_profile: None,
            mtp_model_dir: Some(mtp_dir),
            mtp_draft_tokens: Some(2),
            prompt_lookup: Some(prompt_lookup),
            ngram_table: None,
            kv_precision: None,
        };

        let config = build_engine_model_config_for_pool(&args, manifest_model, None, "test-host")
            .expect("build hybrid manifest config");

        assert!(config.mtp.is_some());
        assert_eq!(config.prompt_lookup, Some(prompt_lookup));
        assert_eq!(
            config
                .scheduler_runtime_profile
                .as_ref()
                .expect("causal scheduler profile")
                .runtime_context
                .speculative
                .mode,
            ironmlx_runtime::core::scheduler_autotune::SchedulerSpeculativeMode::QwenMtpPromptLookup
        );
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    fn qwen36_dense_27b_raw_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "num_hidden_layers": 64
            }
        })
    }

    fn qwen36_moe_raw_config() -> serde_json::Value {
        let num_hidden_layers = 2;
        let mut quant = serde_json::Map::new();
        quant.insert("bits".to_owned(), serde_json::json!(4));
        quant.insert("group_size".to_owned(), serde_json::json!(64));
        quant.insert("mode".to_owned(), serde_json::json!("affine"));
        for layer in 0..num_hidden_layers {
            quant.insert(
                format!("language_model.model.layers.{layer}.mlp.gate"),
                serde_json::json!({"bits": 8, "group_size": 64}),
            );
            quant.insert(
                format!("language_model.model.layers.{layer}.mlp.shared_expert_gate"),
                serde_json::json!({"bits": 8, "group_size": 64}),
            );
        }
        serde_json::json!({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "image_token_id": 248056,
            "vision_config": {},
            "text_config": {
                "num_hidden_layers": num_hidden_layers,
                "num_experts": 256,
                "num_experts_per_tok": 8
            },
            "quantization": serde_json::Value::Object(quant),
        })
    }

    #[test]
    fn serve_qwen_moe_dispatch_preserves_qwen36_checkpoint_identity() {
        assert_eq!(
            qwen_moe_serve_model(&qwen36_moe_raw_config()),
            QwenMoeServeModel::Qwen36
        );
        assert_eq!(
            qwen_moe_serve_model(&serde_json::json!({
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "num_hidden_layers": 2,
                    "num_experts": 64,
                    "num_experts_per_tok": 4
                },
                "quantization": {"bits": 4, "group_size": 64}
            })),
            QwenMoeServeModel::Qwen35
        );
    }

    #[test]
    fn scheduler_profile_supplies_missing_scheduler_values() {
        let args = base_args();

        let config =
            resolve_scheduler_serve_config(&args, Some(&runtime_profile())).expect("resolved");

        assert_eq!(
            config,
            SchedulerServeConfig {
                prefill_chunk_size: 1024,
                b_max: 2,
                admission_deadline_ms: 7,
                admission_queue_max: 16,
                max_cache_cap: 8192,
                decode_cadence_mid_chunk_cap: 384,
            }
        );
    }

    #[test]
    fn scheduler_profile_cli_values_override_profile_values() {
        let args = ServeArgs {
            prefill_chunk_size: Some(256),
            b_max: Some(1),
            admission_deadline_ms: Some(9),
            admission_queue_max: Some(7),
            max_cache_cap: Some(4096),
            decode_cadence_mid_chunk_cap: Some(512),
            ..base_args()
        };

        let config =
            resolve_scheduler_serve_config(&args, Some(&runtime_profile())).expect("resolved");

        assert_eq!(
            config,
            SchedulerServeConfig {
                prefill_chunk_size: 256,
                b_max: 1,
                admission_deadline_ms: 9,
                admission_queue_max: 7,
                max_cache_cap: 4096,
                decode_cadence_mid_chunk_cap: 512,
            }
        );
    }

    #[test]
    fn scheduler_profile_cli_values_override_dynamic_rule_values() {
        let args = ServeArgs {
            prefill_chunk_size: Some(256),
            decode_cadence_mid_chunk_cap: Some(64),
            ..base_args()
        };

        let profile =
            resolve_scheduler_runtime_profile(&args, Some(&runtime_profile()), &runtime_context())
                .expect("resolved");

        assert_eq!(profile.config.prefill_chunk_size, 256);
        assert_eq!(profile.config.decode_cadence_mid_chunk_cap, 64);
        assert_eq!(profile.rules.len(), 1);
        assert_eq!(profile.rules[0].config.prefill_chunk_size, 256);
        assert_eq!(profile.rules[0].config.decode_cadence_mid_chunk_cap, 64);
    }

    #[test]
    fn gemma4_drafter_default_scheduler_uses_bmax_four_when_unconfigured() {
        let args = base_args();
        let mut resolved = ResolvedSchedulerRuntime {
            scheduler_runtime_profile: default_scheduler_runtime_profile(runtime_context()),
            scheduler_config: SchedulerServeConfig::default(),
            profile_outcome: SchedulerProfileOutcome::DefaultWithoutProfile,
        };

        let changed = apply_adaptive_mtp_scheduler_defaults(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            true,
            &mut resolved,
        );

        assert!(changed, "Gemma4 drafter defaults should enable b_max=4");
        assert_eq!(resolved.scheduler_config.b_max, 4);
        assert_eq!(resolved.scheduler_runtime_profile.config.b_max, 4);
    }

    #[test]
    fn gemma4_drafter_default_scheduler_preserves_explicit_max_sequences() {
        let args = ServeArgs {
            b_max: Some(1),
            ..base_args()
        };
        let mut resolved = ResolvedSchedulerRuntime {
            scheduler_runtime_profile: resolve_scheduler_runtime_profile(
                &args,
                None,
                &runtime_context(),
            )
            .expect("resolved profile"),
            scheduler_config: SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
            profile_outcome: SchedulerProfileOutcome::DefaultWithoutProfile,
        };

        let changed = apply_adaptive_mtp_scheduler_defaults(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            true,
            &mut resolved,
        );

        assert!(!changed, "explicit --max-sequences must be respected");
        assert_eq!(resolved.scheduler_config.b_max, 1);
        assert_eq!(resolved.scheduler_runtime_profile.config.b_max, 1);
    }

    #[test]
    fn gemma4_drafter_default_scheduler_uplifts_loaded_store_profile() {
        let args = base_args();
        let mut resolved = ResolvedSchedulerRuntime {
            scheduler_runtime_profile: runtime_profile(),
            scheduler_config: SchedulerServeConfig {
                b_max: 2,
                ..SchedulerServeConfig::default()
            },
            profile_outcome: SchedulerProfileOutcome::Profile(SchedulerProfileSource::Store),
        };

        let changed = apply_adaptive_mtp_scheduler_defaults(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            true,
            &mut resolved,
        );

        assert!(
            changed,
            "auto-loaded store profiles should use the adaptive default"
        );
        assert_eq!(resolved.scheduler_config.b_max, 4);
        assert_eq!(resolved.scheduler_runtime_profile.config.b_max, 4);
        assert_eq!(resolved.scheduler_runtime_profile.rules[0].config.b_max, 4);
    }

    #[test]
    fn gemma4_drafter_default_scheduler_preserves_explicit_profile() {
        let args = ServeArgs {
            scheduler_profile: Some(PathBuf::from("/tmp/profile.json")),
            ..base_args()
        };
        let mut resolved = ResolvedSchedulerRuntime {
            scheduler_runtime_profile: runtime_profile(),
            scheduler_config: SchedulerServeConfig {
                b_max: 2,
                ..SchedulerServeConfig::default()
            },
            profile_outcome: SchedulerProfileOutcome::Profile(SchedulerProfileSource::Explicit),
        };

        let changed = apply_adaptive_mtp_scheduler_defaults(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            true,
            &mut resolved,
        );

        assert!(!changed, "explicit scheduler profiles must be respected");
        assert_eq!(resolved.scheduler_config.b_max, 2);
        assert_eq!(resolved.scheduler_runtime_profile.config.b_max, 2);
        assert_eq!(resolved.scheduler_runtime_profile.rules[0].config.b_max, 2);
    }

    #[test]
    fn qwen_mtp_default_scheduler_uses_latency_first_bmax_two_when_unconfigured() {
        let args = base_args();
        let mut resolved = ResolvedSchedulerRuntime {
            scheduler_runtime_profile: default_scheduler_runtime_profile(runtime_context()),
            scheduler_config: SchedulerServeConfig::default(),
            profile_outcome: SchedulerProfileOutcome::DefaultWithoutProfile,
        };

        let changed = apply_adaptive_mtp_scheduler_defaults(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            true,
            &mut resolved,
        );

        assert!(changed, "Qwen MTP defaults should enable b_max=2");
        assert_eq!(resolved.scheduler_config.b_max, 2);
        assert_eq!(resolved.scheduler_runtime_profile.config.b_max, 2);
    }

    #[test]
    fn serve_mtp_args_default_off() {
        let args = base_args();

        assert!(args.mtp_model_dir.is_none());
        assert_eq!(args.mtp_draft_tokens, None);
        assert!(!args.prompt_lookup);
        assert!(resolve_prompt_lookup_config(&args)
            .expect("resolve prompt lookup")
            .is_none());
    }

    #[test]
    fn serve_prompt_lookup_requires_explicit_source_enablement() {
        let mut args = base_args();
        args.prompt_lookup_cross_request = true;

        let error = resolve_prompt_lookup_config(&args).expect_err("source must be enabled");
        assert!(error
            .to_string()
            .contains("source parameters require --prompt-lookup"));
    }

    #[test]
    fn serve_prompt_lookup_cross_request_is_explicit_opt_in() {
        let mut args = base_args();
        args.prompt_lookup = true;

        let local = resolve_prompt_lookup_config(&args)
            .expect("resolve local PromptLookup")
            .expect("PromptLookup config");
        assert!(!local.cross_request);

        args.prompt_lookup_cross_request = true;
        let shared = resolve_prompt_lookup_config(&args)
            .expect("resolve cross-request PromptLookup")
            .expect("PromptLookup config");
        assert!(shared.cross_request);
    }

    #[test]
    fn serve_prompt_lookup_accepts_neural_source_configuration() {
        let mut args = base_args();
        args.prompt_lookup = true;
        args.mtp_model_dir = Some(PathBuf::from("/tmp/mtp"));

        assert!(resolve_prompt_lookup_config(&args)
            .expect("hybrid sources are valid")
            .is_some());
    }

    #[test]
    fn serve_accepts_max_sequences_cli_arg() {
        let cli = crate::cli::Cli::parse_from([
            "ironmlx",
            "serve",
            "--model",
            "/tmp/model",
            "--max-sequences",
            "4",
        ]);
        let Command::Serve(args) = cli.command else {
            panic!("expected serve command");
        };

        assert_eq!(args.b_max, Some(4));
    }

    #[test]
    fn serve_paged_prefix_block_size_defaults_to_capacity_friendly_page_size() {
        let cli = crate::cli::Cli::parse_from(["ironmlx", "serve", "--model", "/tmp/model"]);
        let Command::Serve(args) = cli.command else {
            panic!("expected serve command");
        };

        assert_eq!(
            args.paged_prefix_cache_block_size,
            ironmlx_runtime::core::cache::prefix_store::DEFAULT_PAGED_PREFIX_CACHE_BLOCK_SIZE
        );
    }

    #[test]
    fn serve_rejects_internal_b_max_cli_arg() {
        let err = crate::cli::Cli::try_parse_from([
            "ironmlx",
            "serve",
            "--model",
            "/tmp/model",
            "--b-max",
            "4",
        ])
        .expect_err("--b-max must not be accepted as a public CLI flag");

        assert!(err.to_string().contains("unexpected argument '--b-max'"));
    }

    #[test]
    fn serve_mtp_config_accepts_qwen_single_request_window() {
        let temp_dir = unique_temp_dir("serve-mtp-ok");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());
        args.mtp_draft_tokens = Some(2);

        let cfg = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({"model_type": "qwen3_5", "text_config": {}}),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect("resolve")
        .expect("enabled");

        assert_eq!(cfg.model_dir, temp_dir);
        assert_eq!(cfg.draft_tokens, 2);
        std::fs::remove_dir_all(cfg.model_dir).expect("cleanup");
    }

    #[test]
    fn serve_mtp_config_accepts_qwen36_architecture_default_draft_tokens() {
        let temp_dir = unique_temp_dir("serve-mtp-qwen36-default");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());

        let cfg = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &qwen36_dense_27b_raw_config(),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect("resolve")
        .expect("enabled");

        assert_eq!(cfg.model_dir, temp_dir);
        assert_eq!(cfg.draft_tokens, 2);
        std::fs::remove_dir_all(cfg.model_dir).expect("cleanup");
    }

    #[test]
    fn serve_mtp_config_accepts_batched_scheduler() {
        let temp_dir = unique_temp_dir("serve-mtp-bmax");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());

        let cfg = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({"model_type": "qwen3_5", "text_config": {}}),
            SchedulerServeConfig {
                b_max: 2,
                ..SchedulerServeConfig::default()
            },
        )
        .expect("resolve")
        .expect("enabled");

        assert_eq!(cfg.model_dir, temp_dir);
        std::fs::remove_dir_all(cfg.model_dir).expect("cleanup");
    }

    #[test]
    fn serve_mtp_config_accepts_gemma4_drafter() {
        let temp_dir = unique_temp_dir("serve-mtp-gemma4");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());
        args.mtp_draft_tokens = Some(3);

        let cfg = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            &serde_json::json!({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect("resolve")
        .expect("enabled");

        assert_eq!(cfg.model_dir, temp_dir);
        assert_eq!(cfg.draft_tokens, 3);
        std::fs::remove_dir_all(cfg.model_dir).expect("cleanup");
    }

    #[test]
    fn serve_mtp_config_accepts_gemma4_batched_scheduler() {
        let temp_dir = unique_temp_dir("serve-mtp-gemma4-batched");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());

        let cfg = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            &serde_json::json!({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}),
            SchedulerServeConfig {
                b_max: 2,
                ..SchedulerServeConfig::default()
            },
        )
        .expect("resolve")
        .expect("enabled");

        assert_eq!(cfg.model_dir, temp_dir);
        std::fs::remove_dir_all(cfg.model_dir).expect("cleanup");
    }

    #[test]
    fn serve_paged_prefix_cache_accepts_mtp_config() {
        let temp_dir = unique_temp_dir("serve-mtp-prefix");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let prefix_dir = unique_temp_dir("serve-prefix-mtp");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());

        let cfg = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("prefix config")
        .expect("enabled");

        assert_eq!(cfg.root, Some(prefix_dir.clone()));
        std::fs::remove_dir_all(temp_dir).expect("cleanup mtp dir");
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_paged_prefix_cache_default_follows_the_data_root() {
        let data_root = || Ok(PathBuf::from("/tmp/ironmlx-data"));
        assert_eq!(
            paged_prefix_cache_root(Path::new(DEFAULT_PAGED_PREFIX_CACHE_DIR), data_root)
                .expect("default root"),
            PathBuf::from("/tmp/ironmlx-data/cache/paged_prefix_cache")
        );
        assert_eq!(
            paged_prefix_cache_root(Path::new("/tmp/custom-prefix"), data_root)
                .expect("custom root"),
            PathBuf::from("/tmp/custom-prefix")
        );
    }

    #[test]
    fn serve_explicit_paged_prefix_cache_dir_does_not_need_the_data_root() {
        let unavailable =
            || -> crate::Result<PathBuf> { anyhow::bail!("home directory unavailable") };
        assert_eq!(
            paged_prefix_cache_root(Path::new("/tmp/custom-prefix"), unavailable)
                .expect("explicit absolute path"),
            PathBuf::from("/tmp/custom-prefix")
        );
        assert!(
            paged_prefix_cache_root(Path::new(DEFAULT_PAGED_PREFIX_CACHE_DIR), unavailable)
                .is_err()
        );
    }

    #[test]
    fn serve_paged_prefix_cache_expands_default_home_dir() {
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(PathBuf::from("~/.ironmlx/cache/paged_prefix_cache"));

        let cfg = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("prefix config")
        .expect("enabled");

        let expected = dirs::home_dir()
            .expect("home dir")
            .join(".ironmlx")
            .join("cache")
            .join("paged_prefix_cache");
        assert_eq!(cfg.root, Some(expected));
    }

    #[test]
    fn serve_paged_prefix_cache_accepts_ssd_max_gb() {
        let prefix_dir = unique_temp_dir("serve-prefix-ssd-max-gb");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.ssd_prefix_cache_max_gb = Some(10);

        let cfg = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("prefix config")
        .expect("enabled");

        assert_eq!(cfg.max_disk_bytes, Some(10 * 1024 * 1024 * 1024));
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_paged_prefix_cache_accepts_turboquant() {
        let prefix_dir = unique_temp_dir("serve-prefix-kv-quant");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.kv_quant = KvQuantArg::K3V4;

        let cfg = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("paged prefix cache should allow TurboQuant")
        .expect("paged prefix cache enabled");

        assert_eq!(cfg.model_id, "/tmp/model");
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_paged_prefix_cache_rejects_zero_ssd_max_gb() {
        let prefix_dir = unique_temp_dir("serve-prefix-ssd-max-gb-zero");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.ssd_prefix_cache_max_gb = Some(0);

        let err = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect_err("zero SSD prefix cache limit");

        assert!(err
            .to_string()
            .contains("--ssd-prefix-cache-max-gb must be > 0"));
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_prefix_lru_cache_alone_is_a_memory_only_prefix_cache() {
        let mut args = base_args();
        args.prefix_lru_cache_max_bytes = Some(4096);
        let config = SchedulerServeConfig {
            b_max: 2,
            max_cache_cap: 128,
            ..SchedulerServeConfig::default()
        };

        let paged = resolve_paged_prefix_cache_config(&args, config, "/tmp/model")
            .expect("prefix config")
            .expect("paged K/V enabled");
        assert_eq!(paged.root, None);
        assert!(paged.store().is_none());
        let lru = resolve_prefix_lru_cache_config(&args, Some(&paged))
            .expect("L1 config")
            .expect("enabled");
        assert_eq!(lru.max_bytes, 4096);
        let pool = resolve_engine_paged_prefix_cache_settings(&args)
            .expect("engine pool settings")
            .expect("paged K/V enabled");
        assert_eq!(pool.root, None);

        // Neither option: no prefix cache and dense K/V, as before.
        args.prefix_lru_cache_max_bytes = None;
        assert!(
            resolve_paged_prefix_cache_config(&args, config, "/tmp/model")
                .expect("prefix config")
                .is_none()
        );
        assert!(resolve_engine_paged_prefix_cache_settings(&args)
            .expect("engine pool settings")
            .is_none());
    }

    #[test]
    fn serve_prefix_lru_cache_rejects_zero_capacity() {
        let prefix_dir = unique_temp_dir("serve-prefix-lru-zero");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.prefix_lru_cache_max_bytes = Some(0);
        let paged_prefix_cache = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("prefix config");

        let err = resolve_prefix_lru_cache_config(&args, paged_prefix_cache.as_ref())
            .expect_err("zero capacity");

        assert!(err.to_string().contains("max_bytes must be > 0"));
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn serve_prefix_lru_cache_accepts_paged_prefix_cache() {
        let prefix_dir = unique_temp_dir("serve-prefix-lru");
        let mut args = base_args();
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.prefix_lru_cache_max_bytes = Some(4096);
        let paged_prefix_cache = resolve_paged_prefix_cache_config(
            &args,
            SchedulerServeConfig {
                b_max: 2,
                max_cache_cap: 128,
                ..SchedulerServeConfig::default()
            },
            "/tmp/model",
        )
        .expect("prefix config");

        let cfg = resolve_prefix_lru_cache_config(&args, paged_prefix_cache.as_ref())
            .expect("L1 config")
            .expect("enabled");

        assert_eq!(cfg.max_bytes, 4096);
        std::fs::remove_dir_all(prefix_dir).ok();
    }

    #[test]
    fn dflash2_prefix_lru_cache_accepts_standalone_memory_budget() {
        let mut args = base_args();
        args.prefix_lru_cache_max_bytes = Some(4096);

        let config = resolve_dflash2_prefix_lru_cache_config(&args)
            .expect("DFlash2 prefix config")
            .expect("enabled");

        assert_eq!(config.max_bytes, 4096);
    }

    #[test]
    fn dflash2_accepts_a_prefix_cache_dir_and_disk_limit() {
        let prefix_dir = unique_temp_dir("ironmlx-dflash2-prefix-disk");
        let mut args = base_args();
        args.model = Some("/models/target".to_owned());
        args.prefix_lru_cache_max_bytes = Some(4096);
        args.paged_prefix_cache_dir = Some(prefix_dir.clone());
        args.ssd_prefix_cache_max_gb = Some(2);

        let config = resolve_dflash2_prefix_disk_config(&args)
            .expect("DFlash2 prefix disk config")
            .expect("enabled");

        assert_eq!(config.dir, prefix_dir);
        assert_eq!(config.max_bytes, Some(2 << 30));
        assert_eq!(config.model_dir, PathBuf::from("/models/target"));

        args.paged_prefix_cache_dir = None;
        assert!(resolve_dflash2_prefix_disk_config(&args)
            .expect("no directory")
            .is_none());
    }

    #[test]
    fn dflash2_prefix_cache_dir_requires_the_memory_limit() {
        let mut args = base_args();
        args.model = Some("/models/target".to_owned());
        args.paged_prefix_cache_dir = Some(unique_temp_dir("ironmlx-dflash2-prefix-disk-only"));

        let error = resolve_dflash2_prefix_disk_config(&args).expect_err("no memory limit");

        assert!(error.to_string().contains(
            "--paged-prefix-cache-dir with DFlash2 requires --prefix-lru-cache-max-bytes"
        ));
    }

    #[test]
    fn dflash2_prefix_lru_cache_rejects_zero_capacity() {
        let mut args = base_args();
        args.prefix_lru_cache_max_bytes = Some(0);

        let error = resolve_dflash2_prefix_lru_cache_config(&args)
            .expect_err("zero DFlash2 prefix capacity");

        assert!(error.to_string().contains("max_bytes must be > 0"));
    }

    #[test]
    fn serve_mtp_config_rejects_non_qwen_or_gemma4_architecture() {
        let temp_dir = unique_temp_dir("serve-mtp-non-qwen-gemma4");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        let mut args = base_args();
        args.mtp_model_dir = Some(temp_dir.clone());

        let err = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Llama,
            &serde_json::json!({"model_type": "llama"}),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect_err("non-Qwen/Gemma4/Inkling must be rejected");

        assert!(err.to_string().contains("Qwen/Gemma4/Inkling"));
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    #[test]
    fn serve_mtp_config_rejects_missing_dir_and_zero_draft_tokens() {
        let mut args = base_args();
        args.mtp_model_dir = Some(PathBuf::from("/tmp/ironmlx-missing-mtp-dir"));
        let missing = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({"model_type": "qwen3_5", "text_config": {}}),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect_err("missing dir");
        assert!(missing.to_string().contains("local directory"));

        let temp_dir = unique_temp_dir("serve-mtp-zero-draft");
        std::fs::create_dir_all(&temp_dir).expect("create mtp dir");
        args.mtp_model_dir = Some(temp_dir.clone());
        args.mtp_draft_tokens = Some(0);
        let zero = resolve_serve_mtp_config(
            &args,
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({"model_type": "qwen3_5", "text_config": {}}),
            SchedulerServeConfig {
                b_max: 1,
                ..SchedulerServeConfig::default()
            },
        )
        .expect_err("zero draft tokens");
        assert!(zero.to_string().contains("max_draft_tokens must be > 0"));
        std::fs::remove_dir_all(temp_dir).expect("cleanup");
    }

    #[test]
    fn scheduler_profile_health_warning_does_not_prevent_profile_resolution() {
        let mut profile = runtime_profile();
        profile.metadata.created_at_unix_ms = 1811606400000;
        profile.metadata.scenario_coverage = vec![SchedulerAutotuneScenario {
            prompt_len: 1024,
            max_new_tokens: 128,
            concurrency: 1,
            cache_state: SchedulerAutotuneCacheState::Cold,
        }];
        let args = base_args();

        let checked = check_loaded_scheduler_profile_health(
            &profile,
            "different-model-name",
            "test-host",
            &profile.runtime_context,
            1811606400000 + 31 * 24 * 60 * 60 * 1000,
        )
        .expect("warning health should not fail");

        assert_eq!(
            checked.status,
            SchedulerAutotuneProfileHealthStatus::Warning
        );
        assert!(
            resolve_scheduler_runtime_profile(&args, Some(&profile), &profile.runtime_context)
                .is_ok()
        );
    }

    #[test]
    fn scheduler_profile_health_invalid_returns_error() {
        let mut profile = runtime_profile();
        profile.hardware_label = "other-host".to_string();

        let error = check_loaded_scheduler_profile_health(
            &profile,
            "test-model",
            "test-host",
            &profile.runtime_context,
            1811606400000,
        )
        .expect_err("invalid health should fail");

        assert!(format!("{error:#}").contains("invalid scheduler profile"));
    }

    #[test]
    fn serve_auto_loads_matching_profile_from_store_when_cli_profile_absent() {
        let temp_dir = unique_temp_dir("scheduler-profile-store-serve");
        let model_dir = temp_dir.join("GLM-4.7-Flash-4bit");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        let store = SchedulerProfileStore::from_root(temp_dir.join("store"));
        store
            .persist_profile(&model_dir, &runtime_profile())
            .expect("persist profile");
        let args = ServeArgs {
            model: Some(model_dir.to_string_lossy().into_owned()),
            ..base_args()
        };

        let fingerprint = runtime_context().fingerprint();
        let loaded = load_scheduler_profile_for_model(
            &args,
            &model_dir,
            Some(&store),
            "test-host",
            &fingerprint,
        )
        .expect("load profile")
        .expect("stored profile should match");

        assert_eq!(loaded.profile.config, profile_config());
        assert_eq!(
            loaded.path,
            store.profile_path(
                "test-model",
                "test-host",
                runtime_profile().metadata.selection_profile,
                &model_dir,
                &fingerprint,
            )
        );

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    #[test]
    fn explicit_scheduler_profile_overrides_profile_store() {
        let temp_dir = unique_temp_dir("scheduler-profile-explicit");
        let model_dir = temp_dir.join("GLM-4.7-Flash-4bit");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        let store = SchedulerProfileStore::from_root(temp_dir.join("store"));
        store
            .persist_profile(&model_dir, &runtime_profile())
            .expect("persist stored profile");
        let explicit_profile = SchedulerAutotuneRuntimeProfile {
            model_name: "explicit-model".to_string(),
            config: SchedulerAutotuneProfileConfig {
                prefill_chunk_size: 4096,
                ..profile_config()
            },
            ..runtime_profile()
        };
        let explicit_path = temp_dir.join("explicit-profile.json");
        let output = serde_json::to_string_pretty(&explicit_profile).expect("serialize profile");
        std::fs::write(&explicit_path, format!("{output}\n")).expect("write explicit profile");
        let args = ServeArgs {
            model: Some(model_dir.to_string_lossy().into_owned()),
            scheduler_profile: Some(explicit_path.clone()),
            ..base_args()
        };

        let loaded = load_scheduler_profile_for_model(
            &args,
            &model_dir,
            Some(&store),
            "test-host",
            &runtime_context().fingerprint(),
        )
        .expect("load profile")
        .expect("explicit profile should load");

        assert_eq!(loaded.profile.model_name, "explicit-model");
        assert_eq!(loaded.profile.config.prefill_chunk_size, 4096);
        assert_eq!(loaded.path, explicit_path);

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    #[test]
    fn serve_ignores_corrupt_profile_store_index_when_cli_profile_absent() {
        let temp_dir = unique_temp_dir("scheduler-profile-corrupt-index");
        let model_dir = temp_dir.join("GLM-4.7-Flash-4bit");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        let store_root = temp_dir.join("store");
        std::fs::create_dir_all(&store_root).expect("create store dir");
        std::fs::write(store_root.join("index-v5.json"), "not json").expect("write corrupt index");
        let store = SchedulerProfileStore::from_root(store_root);
        let args = ServeArgs {
            model: Some(model_dir.to_string_lossy().into_owned()),
            ..base_args()
        };

        let loaded = load_scheduler_profile_for_model(
            &args,
            &model_dir,
            Some(&store),
            "test-host",
            &runtime_context().fingerprint(),
        )
        .expect("corrupt store should fall back");

        assert!(loaded.is_none());

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    #[test]
    fn serve_ignores_corrupt_auto_loaded_profile_when_cli_profile_absent() {
        let temp_dir = unique_temp_dir("scheduler-profile-corrupt-profile");
        let model_dir = temp_dir.join("GLM-4.7-Flash-4bit");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        let store = SchedulerProfileStore::from_root(temp_dir.join("store"));
        let stored_path = store
            .persist_profile(&model_dir, &runtime_profile())
            .expect("persist profile");
        std::fs::write(&stored_path, "not json").expect("corrupt stored profile");
        let args = ServeArgs {
            model: Some(model_dir.to_string_lossy().into_owned()),
            ..base_args()
        };

        let loaded = load_scheduler_profile_for_model(
            &args,
            &model_dir,
            Some(&store),
            "test-host",
            &runtime_context().fingerprint(),
        )
        .expect("corrupt auto profile should fall back");

        assert!(loaded.is_none());

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}-{nanos}"))
    }
}

use {
    ironmlx_runtime::core::scheduler_resolution::read_model_type,
    ironmlx_runtime::core::scheduler_resolution::resolve_memory_limit_bytes,
    ironmlx_runtime::core::scheduler_resolution::ResolvedSchedulerRuntime,
    ironmlx_runtime::core::scheduler_resolution::SchedulerProfileOutcome,
    ironmlx_runtime::core::scheduler_resolution::SchedulerResolutionOptions,
    ironmlx_runtime::core::scheduler_resolution::SchedulerServeConfig,
    ironmlx_runtime::core::scheduler_resolution::DEFAULT_MAX_CACHE_CAP,
};
impl From<&ServeArgs> for SchedulerResolutionOptions {
    fn from(args: &ServeArgs) -> Self {
        Self {
            prefill_chunk_size: args.prefill_chunk_size,
            b_max: args.b_max,
            admission_deadline_ms: args.admission_deadline_ms,
            admission_queue_max: args.admission_queue_max,
            max_cache_cap: args.max_cache_cap,
            decode_cadence_mid_chunk_cap: args.decode_cadence_mid_chunk_cap,
            scheduler_profile: args.scheduler_profile.clone(),
            kv_quantization: args.kv_quant.profile_context(),
            paged_prefix_cache_dir: args.paged_prefix_cache_dir.clone(),
            paged_prefix_cache_block_size: args.paged_prefix_cache_block_size,
            paged_prefix_cache_max_pages: args.paged_prefix_cache_max_pages,
            prefix_lru_cache_max_bytes: args.prefix_lru_cache_max_bytes,
            ssd_prefix_cache_max_gb: args.ssd_prefix_cache_max_gb,
            active_kv_offload: args.active_kv_offload,
            memory_limit_total_gb: args.memory_limit_total_gb,
            memory_limit_model_gb: args.memory_limit_model_gb,
            scheduler_profile_store_root: None,
        }
    }
}

fn startup_memory_limits(
    args: &ServeArgs,
) -> Result<ironmlx_runtime::core::runtime_config::EnginePoolMemoryLimits> {
    Ok(
        ironmlx_runtime::core::runtime_config::EnginePoolMemoryLimits {
            total_memory_limit_bytes: resolve_memory_limit_bytes(
                args.memory_limit_total_gb,
                "--memory-limit-total-gb",
            )?,
            model_memory_limit_bytes: resolve_memory_limit_bytes(
                args.memory_limit_model_gb,
                "--memory-limit-model-gb",
            )?,
        },
    )
}

/// Settings of the models a DFlash2 server loads beside its own.
fn companion_options(args: &ServeArgs) -> Result<server::model_manager::CompanionOptions> {
    Ok(server::model_manager::CompanionOptions {
        model_dir: PathBuf::from(args.model.as_deref().unwrap_or_default()),
        runtime: engine_runtime_config(args)?,
        max_loaded_models: args.max_loaded_models,
        scheduler_options: SchedulerResolutionOptions::from(args),
    })
}

pub(crate) fn engine_runtime_config(
    args: &ServeArgs,
) -> Result<server::engine::EnginePoolRuntimeConfig> {
    Ok(server::engine::EnginePoolRuntimeConfig {
        network: args.resolved_network_config()?,
        voice_profile_dir: resolve_voice_profile_dir(args)?,
        options: ironmlx_runtime::core::runtime_config::EngineRuntimeOptions {
            m1_profile: args.m1_profile,
            kv_cache_turboquant_bits: args.kv_quant.turboquant_bits(),
            scheduler_autotune_report: args.scheduler_autotune_report,
            paged_prefix_cache: resolve_engine_paged_prefix_cache_settings(args)?,
            prefix_lru_cache_max_bytes: args.prefix_lru_cache_max_bytes,
            max_image_pixels: args.max_image_pixels,
            model_ttl: resolve_model_ttl(args)?,
            memory_limits: startup_memory_limits(args)?,
            active_kv_offload: resolve_active_kv_offload_config(args)?,
            resident_weights: args.resident_weights,
        },
    })
}

fn resolve_voice_profile_dir(args: &ServeArgs) -> Result<PathBuf> {
    match &args.voice_profile_dir {
        Some(path) if path.as_os_str().is_empty() => {
            bail!("--voice-profile-dir must not be empty")
        }
        Some(path) => Ok(path.clone()),
        None => server::voices::VoiceStore::default_root(),
    }
}

#[cfg(test)]
use ironmlx_runtime::core::scheduler_resolution::SchedulerProfileLoad;
