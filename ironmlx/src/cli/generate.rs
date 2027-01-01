//! `ironmlx generate` — single-prompt CLI generation backed by core::generate.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{anyhow, Context};
use clap::Args;

use crate::Result;
use ironmlx_core::sampler::Sampler;
use ironmlx_lm::core::speculative_model::MtpSpeculativeModel;
use ironmlx_lm::core::vision::DenseVlMethods;
use ironmlx_runtime::core::generate::GenerationStream;
use {
    ironmlx_lm::core::chat_template::Message, ironmlx_lm::core::loader::Loader,
    ironmlx_lm::core::model::Model, ironmlx_lm::core::tokenizer::Tokenizer,
    ironmlx_runtime::core::dflash2::DFlash2TextGenerationStream,
};
use {
    ironmlx_runtime::core::generation_types::GenerateEvent,
    ironmlx_runtime::core::generation_types::GenerateRequest,
};
use {
    ironmlx_runtime::core::speculative::resolve_mtp_draft_tokens,
    ironmlx_runtime::core::speculative::MtpDraftTokensArg,
    ironmlx_runtime::core::speculative::MtpSpeculativeConfig,
    ironmlx_runtime::core::speculative::MtpTextGenerationStream,
};

use super::dflash2_target::DFlash2TargetFamily;
use super::KvQuantArg;
use ironmlx_lm::models::dflash2::DFlash2Target;

use ironmlx_lm::core::prompt_images::{inject_image_placeholders, NamedImage, PreparedImages};
use ironmlx_lm::core::vision_input::VisionInputConfig;

/// The CLI keeps the Qwen-family processors' default image cap for every
/// model rather than a server's per-model serving default.
const CLI_MAX_IMAGE_PIXELS: i32 =
    ironmlx_lm::models::qwen3_5::image_processor::DEFAULT_MAX_IMAGE_PIXELS;

fn prepare_images(
    args: &GenerateArgs,
    tokenizer: &Tokenizer,
    default_spatial_merge_size: i32,
    vision_input: impl FnOnce() -> Result<VisionInputConfig>,
) -> Result<PreparedImages> {
    let images = args.images.iter().map(|path| {
        std::fs::read(path)
            .with_context(|| format!("reading --image {}", path.display()))
            .map(|bytes| NamedImage {
                label: format!("--image {}", path.display()),
                bytes,
            })
    });
    ironmlx_lm::core::prompt_images::prepare_images(
        images,
        vision_input,
        tokenizer,
        default_spatial_merge_size,
    )
}

#[derive(Args, Debug)]
pub struct GenerateArgs {
    #[arg(long)]
    pub model: String,

    #[arg(long)]
    pub prompt: String,

    /// Local image path. Repeat to provide multiple images. If the prompt
    /// contains <image> markers, they are replaced in argument order;
    /// otherwise image placeholders are prepended before the prompt.
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,

    #[arg(long, default_value_t = 256)]
    pub max_tokens: usize,

    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,

    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Apply the chat template; set to false to tokenize the raw prompt.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub chat: bool,

    /// Enable thinking-mode chat templates. Defaults off so CLI generation
    /// returns the requested answer directly unless the caller opts in.
    #[arg(long, default_value_t = false)]
    pub enable_thinking: bool,

    /// Prefill chunk size — max tokens per prefill forward call. `0`
    /// disables chunking (single-shot forward over the whole prompt).
    /// Intermediate chunks update the cache only; the last chunk runs
    /// the full forward + lm_head.
    #[arg(long)]
    pub prefill_chunk_size: Option<usize>,

    /// MTP/drafter model directory. When set, generation uses Qwen MTP heads or
    /// Gemma4 assistant drafter weights for greedy or exact sampled speculative decoding.
    #[arg(long = "mtp-model-dir")]
    pub mtp_model_dir: Option<PathBuf>,

    /// Official DFlash2 draft checkpoint directory. This selects the isolated,
    /// text-only DFlash2 path with greedy or exact sampled decoding.
    #[arg(long = "dflash2-model-dir")]
    pub dflash2_model_dir: Option<PathBuf>,

    /// DFlash2 proposal block width. When omitted, use the checkpoint width up
    /// to the qualified Q8 default. Widths above 8 are an explicit Q16 opt-in
    /// and require a compatible draft checkpoint that declares that width.
    #[arg(long)]
    pub dflash2_block_size: Option<usize>,

    /// Runtime affine quantization for the official BF16 DFlash2 draft. Zero
    /// keeps BF16; 4 and 8 select the supported quantized variants. Default:
    /// 4; Flash-Next requires BF16 (0) and selects it by default. Qwen3.6 MoE targets support 4 and 0 (BF16) only.
    #[arg(long)]
    pub dflash2_draft_bits: Option<i32>,

    /// Maximum nodes in the DFlash2 best-first draft tree. Zero keeps the
    /// stable linear proposal path; the P2 tree is capped at 15 nodes.
    /// Default: 15 with an active M5 DFlash2 profile on a Qwen3.8 dense
    /// target, otherwise 0 (including Qwen3.6 MoE targets).
    #[arg(long)]
    pub dflash2_tree_max_nodes: Option<usize>,

    /// DFlash2 profile for Apple GPU generation 17+ (M5): `auto` or `off`
    /// (see `ironmlx serve --help`).
    #[arg(long = "m5-dflash2-profile", default_value = "auto", value_parser = parse_m5_profile_mode)]
    pub m5_dflash2_profile: ironmlx_core::m5_profile::M5ProfileMode,

    /// Opt-in M1 Pro/Max Qwen3.8 affine4 GPU plan. ANE is not used.
    #[arg(long = "m1-profile", default_value = "off", value_parser = parse_m1_profile_mode)]
    pub m1_profile: ironmlx_core::m1_profile::M1ProfileMode,

    /// Opt in to B1 paged verification on qualified M1 Pro Qwen4 + DFlash2 pairs.
    #[arg(long = "qwen4-m1-dflash2", default_value = "off", value_parser = parse_m1_profile_mode)]
    pub qwen4_m1_dflash2: ironmlx_core::m1_profile::M1ProfileMode,

    /// Shared Neural Engine acceleration: auto or off, for ordinary and draft decoding.
    #[arg(long, default_value = "auto")]
    pub ane: ironmlx_core::m5_profile::AneMode,

    /// Use versioned position-keyed sampling for DFlash2. This changes output
    /// for the same seed and is therefore explicit rather than a new default.
    #[arg(long, default_value_t = false)]
    pub dflash2_position_keyed_sampling: bool,

    /// Maximum MTP draft tokens per speculative window. If omitted, ironmlx
    /// picks a model-aware default from local benchmark policy.
    #[arg(long)]
    pub mtp_draft_tokens: Option<usize>,

    /// KV cache quantization used by attention reads: none, turbo3, turbo4, or k3v4.
    #[arg(long = "kv-quant", value_enum, default_value = "none")]
    pub(crate) kv_quant: KvQuantArg,
}

fn ensure_mtp_generation_supported(
    architecture: ironmlx_lm::models::ModelArchitecture,
    _has_images: bool,
    args: &GenerateArgs,
) -> Result<()> {
    if args.kv_quant.packed_int8()
        && architecture != ironmlx_lm::models::ModelArchitecture::Qwen4Moe
    {
        return Err(anyhow!(
            "--kv-quant int8 stores Qwen4 MoE's attention keys and values; this model does not take it"
        ));
    }
    if args.mtp_model_dir.is_none() {
        return Ok(());
    }
    match architecture {
        ironmlx_lm::models::ModelArchitecture::Qwen35Dense
        | ironmlx_lm::models::ModelArchitecture::Qwen35Moe
        | ironmlx_lm::models::ModelArchitecture::Qwen4Moe
        | ironmlx_lm::models::ModelArchitecture::Gemma4
        | ironmlx_lm::models::ModelArchitecture::Inkling2 => Ok(()),
        _ => Err(anyhow!(
            "--mtp-model-dir currently supports Qwen/Gemma4/Inkling generation only"
        )),
    }
}

fn ensure_dflash2_generation_supported(
    architecture: ironmlx_lm::models::ModelArchitecture,
    config_raw: &serde_json::Value,
    args: &GenerateArgs,
) -> Result<Option<DFlash2TargetFamily>> {
    if args.dflash2_model_dir.is_none() {
        return Ok(None);
    }
    if args.mtp_model_dir.is_some() || args.mtp_draft_tokens.is_some() {
        return Err(anyhow!(
            "--dflash2-model-dir cannot be combined with MTP arguments"
        ));
    }
    let family = DFlash2TargetFamily::detect(architecture, config_raw)?;
    if !args.images.is_empty()
        && !matches!(
            family,
            DFlash2TargetFamily::Qwen38FlashNext
                | DFlash2TargetFamily::Qwen4Affine4
                | DFlash2TargetFamily::MuseGlimmerAffine4
        )
    {
        return Err(anyhow!(
            "--dflash2-model-dir is text-only and cannot be combined with --image"
        ));
    }
    if args.kv_quant.turboquant_bits().is_some() {
        return Err(anyhow!(
            "--dflash2-model-dir P0-P2 has not qualified --kv-quant"
        ));
    }
    if args
        .dflash2_block_size
        .is_some_and(|block_size| !(2..=16).contains(&block_size))
    {
        return Err(anyhow!("--dflash2-block-size must be in [2, 16]"));
    }
    family.resolve_draft_bits(args.dflash2_draft_bits)?;
    family.ensure_execution_scope(
        args.dflash2_tree_max_nodes,
        args.dflash2_position_keyed_sampling,
    )?;
    if args.dflash2_position_keyed_sampling && args.temperature <= 0.0 {
        return Err(anyhow!(
            "--dflash2-position-keyed-sampling requires --temperature greater than zero"
        ));
    }
    Ok(Some(family))
}

fn build_sampler(args: &GenerateArgs) -> Sampler {
    let mut sampler = Sampler::greedy();
    if args.temperature > 0.0 {
        sampler = sampler.with_temperature(args.temperature);
    }
    if args.top_p < 1.0 {
        sampler = sampler.with_top_p(args.top_p);
    }
    if args.seed != 0 {
        sampler = sampler.with_seed(args.seed);
    }
    sampler
}

fn encode_generate_prompt(
    tokenizer: &Tokenizer,
    args: &GenerateArgs,
    placeholders: &[String],
) -> Result<Vec<u32>> {
    let kwargs = serde_json::json!({"enable_thinking": args.enable_thinking});
    if args.chat && tokenizer.takes_content_parts() && !placeholders.is_empty() {
        // Match CLI marker placement, keeping user bytes out of image tokens.
        let parts: Vec<_> = args.prompt.split("<image>").collect();
        anyhow::ensure!(
            parts.len() == 1 || parts.len() == placeholders.len() + 1,
            "the number of <image> markers must match --image arguments"
        );
        let mut content = Vec::new();
        for (index, placeholder) in placeholders.iter().enumerate() {
            if parts.len() > 1 {
                content.push(serde_json::json!({"type": "text", "text": parts[index]}));
            }
            let count: usize = ["<|image_pad|>", "<|patch|>"]
                .iter()
                .map(|token| placeholder.matches(token).count())
                .sum();
            content.push(serde_json::json!({"type": "image", "image_token_count": count}));
        }
        content.push(serde_json::json!({"type": "text", "text": parts.last()}));
        return tokenizer.render_and_encode_generation_prompt(
            &[serde_json::json!({"role": "user", "content": content})],
            Some(&kwargs),
        );
    }
    let content = inject_image_placeholders(&args.prompt, placeholders)?;
    if args.chat && tokenizer.has_chat_template() {
        tokenizer.render_and_encode_generation_prompt(
            &[Message {
                role: "user".into(),
                content,
            }],
            Some(&kwargs),
        )
    } else {
        tokenizer.encode(&content, false)
    }
}

fn build_generate_request<M: Model>(
    model: &M,
    tokenizer: &Tokenizer,
    loader: &Loader,
    model_type: &str,
    args: &GenerateArgs,
) -> Result<GenerateRequest> {
    let prepared_images = prepare_images(
        args,
        tokenizer,
        model.model_meta().spatial_merge_size,
        || {
            ironmlx_lm::models::ModelArchitecture::from_model_type(model_type)?
                .vision_input_config(loader, Some(CLI_MAX_IMAGE_PIXELS))
        },
    )?;
    let prompt_ids = encode_generate_prompt(tokenizer, args, &prepared_images.placeholders)?;

    Ok(GenerateRequest {
        priority: Default::default(),
        prompt_ids,
        max_new_tokens: args.max_tokens,
        sampler: build_sampler(args),
        stop_token_ids: tokenizer.eos_token_ids().to_vec(),
        prefill_chunk_size: args.prefill_chunk_size.unwrap_or_else(|| {
            if model_type == ironmlx_lm::models::ModelArchitecture::Inkling2.model_type() {
                let oq = ironmlx_lm::models::inkling2::is_oq_checkpoint(loader.config_raw_value());
                ironmlx_lm::models::inkling2::b1_prefill_chunk_size(oq).unwrap_or(2048)
            } else {
                2048
            }
        }),
        decode_cadence_mid_chunk_cap: 256,
        kv_cache_turboquant_bits: args
            .kv_quant
            .turboquant_bits()
            .filter(|_| model.supports_turboquant_kv()),
        pixel_values: prepared_images.pixel_values,
        image_grid_thw: prepared_images.image_grid_thw,
        image_spatial_merge_size: prepared_images.image_spatial_merge_size,
        image_token_id: prepared_images.image_token_id,
        constraint: None,
    })
}

fn write_generation_events(
    mut next_token: impl FnMut() -> Result<Option<GenerateEvent>>,
) -> Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    while let Some(ev) = next_token()? {
        if !ev.text.is_empty() {
            out.write_all(ev.text.as_bytes())?;
            out.flush()?;
        }
        if ev.finish_reason.is_some() {
            break;
        }
    }
    writeln!(out)?;
    Ok(())
}

fn run_generation_with_model<M: Model + DenseVlMethods>(
    model: &M,
    tokenizer: &Tokenizer,
    loader: &Loader,
    model_type: &str,
    args: &GenerateArgs,
) -> Result<()> {
    let request = build_generate_request(model, tokenizer, loader, model_type, args)?;
    generate_with_model(model, tokenizer, request)
}

fn generate_with_model<M: Model + DenseVlMethods>(
    model: &M,
    tokenizer: &Tokenizer,
    request: GenerateRequest,
) -> Result<()> {
    let has_images = request.pixel_values.is_some();
    let mut stream = if has_images {
        GenerationStream::new(model, tokenizer, request)?
    } else {
        GenerationStream::new_text_only(model, tokenizer, request)?
    };
    write_generation_events(|| stream.next_token())
}

/// `finish_load` runs once the checkpoint's own arrays are gone.
fn run_generation_with_dflash2_model<M>(
    mut model: M,
    finish_load: impl FnOnce(&mut M) -> Result<()>,
    family: DFlash2TargetFamily,
    tokenizer: &Tokenizer,
    loader: Loader,
    model_type: &str,
    args: &GenerateArgs,
) -> Result<()>
where
    M: Model + DenseVlMethods + DFlash2Target,
{
    let request = build_generate_request(&model, tokenizer, &loader, model_type, args)?;
    let draft_dir = args.dflash2_model_dir.as_ref().ok_or_else(|| {
        anyhow!("run_generation_with_dflash2_model called without --dflash2-model-dir")
    })?;
    if !draft_dir.is_dir() {
        return Err(anyhow!(
            "--dflash2-model-dir must point to a local directory (got '{}')",
            draft_dir.display()
        ));
    }
    let draft_loader = Loader::open_dflash2(draft_dir).context("Loader::open_dflash2")?;
    let draft_bits = family.resolve_draft_bits(args.dflash2_draft_bits)?;
    let draft = ironmlx_lm::models::DFlash2DraftModel::from_loader_for_target(
        &draft_loader,
        &model,
        (draft_bits != 0).then_some(draft_bits),
    )
    .context("DFlash2DraftModel::from_loader")?;
    let draft_precision = super::dflash2_target::ensure_loaded_draft_precision(&draft, draft_bits)?;
    let checkpoint_block_size = usize::try_from(draft.config().dflash_config.block_size)
        .context("DFlash2 checkpoint block_size")?;
    family.ensure_tree_supported(&model, args.dflash2_tree_max_nodes.unwrap_or(0))?;
    let block_size_resolution =
        family.resolve_block_size(&model, args.dflash2_block_size, checkpoint_block_size)?;
    if args.qwen4_m1_dflash2 == ironmlx_core::m1_profile::M1ProfileMode::Auto
        && family == DFlash2TargetFamily::Qwen4Affine4
        && block_size_resolution.block_size == 8
    {
        if let Some(verifier) = model.dflash2_m1_paged() {
            verifier.bind(loader.model_dir(), draft_dir, &draft)?;
        }
    }
    // A target may rearrange its weights at its first forward: the checkpoint's
    // own arrays must not outlive that beside them.
    drop(draft_loader);
    drop(loader);
    finish_load(&mut model)?;
    mlx::clear_cache();
    eprintln!(
        "ironmlx generate: DFlash2 target_profile={} draft_bits={} draft_loaded_precision={} draft_projections={} checkpoint_block_size={} resolved_block_size={} block_size_source={}",
        model.dflash2_verify_capabilities().profile,
        draft_bits,
        super::dflash2_target::draft_precision_label(draft_precision),
        draft_precision.projections,
        block_size_resolution.checkpoint_block_size,
        block_size_resolution.block_size,
        if block_size_resolution.explicit { "explicit" } else { "auto" },
    );
    let mut stream = DFlash2TextGenerationStream::new_text_only_with_options(
        &model,
        &draft,
        tokenizer,
        request,
        block_size_resolution.block_size,
        ironmlx_runtime::core::dflash2::DFlash2P2Options {
            tree_max_nodes: args.dflash2_tree_max_nodes.unwrap_or(0),
            position_keyed_sampling: args.dflash2_position_keyed_sampling,
        },
    )?;
    write_generation_events(|| stream.next_token())?;
    eprintln!(
        "ironmlx generate: dflash2_metrics {}",
        serde_json::to_string(&stream.metrics())?
    );
    Ok(())
}

fn run_generation_with_mtp_model<M>(
    model: &M,
    tokenizer: &Tokenizer,
    loader: &Loader,
    model_type: &str,
    args: &GenerateArgs,
) -> Result<()>
where
    M: MtpSpeculativeModel + DenseVlMethods,
{
    let request = build_generate_request(model, tokenizer, loader, model_type, args)?;
    let draft_tokens = mtp_draft_tokens(loader, args);
    generate_with_mtp_model(model, tokenizer, request, draft_tokens, args)
}

fn mtp_draft_tokens(loader: &Loader, args: &GenerateArgs) -> usize {
    resolve_mtp_draft_tokens(
        loader.config_raw_value(),
        args.mtp_draft_tokens
            .map(MtpDraftTokensArg::Explicit)
            .unwrap_or(MtpDraftTokensArg::Omitted),
    )
}

fn generate_with_mtp_model<M>(
    model: &M,
    tokenizer: &Tokenizer,
    request: GenerateRequest,
    draft_tokens: usize,
    args: &GenerateArgs,
) -> Result<()>
where
    M: MtpSpeculativeModel + DenseVlMethods,
{
    let mtp_dir = args
        .mtp_model_dir
        .as_ref()
        .ok_or_else(|| anyhow!("generate_with_mtp_model called without --mtp-model-dir"))?;
    if !mtp_dir.exists() {
        return Err(anyhow!(
            "--mtp-model-dir must point to a local directory (got '{}')",
            mtp_dir.display()
        ));
    }
    let mtp_loader = Loader::open_mtp(mtp_dir).context("Loader::open_mtp")?;
    let mtp = model
        .load_mtp_head(&mtp_loader)
        .context("loading MTP draft head")?;
    let cfg = MtpSpeculativeConfig::new(draft_tokens, request.sampler)?;
    if request.pixel_values.is_some() {
        let mut stream = ironmlx_runtime::core::single_request::MtpSchedulerGenerationStream::new(
            model, &mtp, tokenizer, request, cfg,
        )?;
        write_generation_events(|| stream.next_token())
    } else {
        let mut stream =
            MtpTextGenerationStream::new_text_only(model, &mtp, tokenizer, request, cfg)?;
        write_generation_events(|| stream.next_token())
    }
}

fn run_generation_with_gemma4_drafter_model(
    model: &ironmlx_lm::models::Gemma4Model,
    tokenizer: &Tokenizer,
    loader: &Loader,
    model_type: &str,
    args: &GenerateArgs,
) -> Result<()> {
    let request = build_generate_request(model, tokenizer, loader, model_type, args)?;
    let mtp_dir = args.mtp_model_dir.as_ref().ok_or_else(|| {
        anyhow!("run_generation_with_gemma4_drafter_model called without --mtp-model-dir")
    })?;
    if !mtp_dir.exists() {
        return Err(anyhow!(
            "--mtp-model-dir must point to a local directory (got '{}')",
            mtp_dir.display()
        ));
    }
    let drafter_loader =
        Loader::open_gemma4_drafter(mtp_dir).context("Loader::open_gemma4_drafter")?;
    let drafter = ironmlx_lm::models::gemma4::Gemma4AssistantModel::from_loader(&drafter_loader)
        .context("Gemma4AssistantModel::from_loader")?;
    let draft_tokens = mtp_draft_tokens(loader, args);
    let cfg = MtpSpeculativeConfig::new(draft_tokens, request.sampler)?;
    let mut stream = ironmlx_runtime::core::gemma4_generation::Gemma4DrafterGenerationStream::new(
        model, &drafter, tokenizer, request, cfg,
    )?;
    write_generation_events(|| stream.next_token())
}

fn run_diffusion_gemma_generation(
    model: &ironmlx_lm::models::DiffusionGemmaModel,
    tokenizer: &Tokenizer,
    loader: &Loader,
    args: &GenerateArgs,
) -> Result<()> {
    if args.mtp_model_dir.is_some() {
        return Err(anyhow!(
            "--mtp-model-dir is not supported for DiffusionGemma block diffusion"
        ));
    }
    let default_spatial_merge_size = model
        .config
        .vision_config
        .as_ref()
        .map(|vc| vc.pooling_kernel_size)
        .unwrap_or(3);
    let prepared_images = prepare_images(args, tokenizer, default_spatial_merge_size, || {
        ironmlx_lm::models::diffusion_gemma::vision_input_config(&model.config)
    })?;
    let prompt_content = inject_image_placeholders(&args.prompt, &prepared_images.placeholders)?;
    let prompt = if args.chat && tokenizer.has_chat_template() {
        let messages = vec![Message {
            role: "user".into(),
            content: prompt_content,
        }];
        let extra_kwargs = serde_json::json!({"enable_thinking": args.enable_thinking});
        tokenizer.apply_chat_template(&messages, true, Some(&extra_kwargs))?
    } else {
        prompt_content
    };
    let prompt_ids = tokenizer.encode(&prompt, /* add_special_tokens = */ false)?;
    let generation_config = ironmlx_lm::models::DiffusionGemmaGenerationConfig::from_loader(loader)
        .context("DiffusionGemmaGenerationConfig::from_loader")?;
    let events = match (
        prepared_images.pixel_values.as_deref(),
        prepared_images.image_grid_thw.as_deref(),
    ) {
        (Some(pixel_values), Some(image_grid_thw)) => {
            ironmlx_lm::models::diffusion_gemma::generate_image_text(
                model,
                tokenizer,
                &prompt_ids,
                pixel_values,
                image_grid_thw,
                prepared_images.image_token_id,
                &generation_config,
                args.max_tokens,
                args.temperature,
                Some(args.seed),
            )?
        }
        _ => ironmlx_lm::models::diffusion_gemma::generate_text(
            model,
            tokenizer,
            &prompt_ids,
            &generation_config,
            args.max_tokens,
            args.temperature,
            Some(args.seed),
        )?,
    };

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for ev in events {
        if !ev.text.is_empty() {
            out.write_all(ev.text.as_bytes())?;
            out.flush()?;
        }
        if ev.finish_reason.is_some() {
            break;
        }
    }
    writeln!(out)?;
    Ok(())
}

fn parse_m1_profile_mode(value: &str) -> Result<ironmlx_core::m1_profile::M1ProfileMode, String> {
    value.parse()
}

fn parse_m5_profile_mode(value: &str) -> Result<ironmlx_core::m5_profile::M5ProfileMode, String> {
    value.parse()
}

pub fn run(mut args: GenerateArgs) -> Result<()> {
    if let Some(kv) = args.kv_quant.kv_precision() {
        ironmlx_lm::models::qwen4_moe::set_default_kv_precision(kv);
    }
    let model_dir = PathBuf::from(&args.model);
    ironmlx_core::ane::set_fixed_model(
        ironmlx_runtime::core::runtime_health::ane_model_from_snapshot(&model_dir),
    );
    let dflash2 = args.dflash2_model_dir.is_some();
    let family = dflash2
        .then(|| super::dflash2_target::model_dir_dflash2_family(&model_dir))
        .flatten();
    let profile = ironmlx_core::m5_profile::install_for_target_with_ane(
        args.m5_dflash2_profile,
        args.ane,
        dflash2,
        family
            .map(DFlash2TargetFamily::m5_profile_target)
            .unwrap_or(ironmlx_core::m5_profile::M5ProfileTarget::Unqualified),
    );
    let ane_hw = ironmlx_core::ane::hardware();
    tracing::info!(mode=args.ane.as_str(),chip=?ane_hw.chip,qualified=ane_hw.qualified,available=ane_hw.available,
        model_family=?ironmlx_core::ane::fixed_model().map(|m|m.as_str()),
        model_reason=?ironmlx_core::ane::fixed_model().map(ironmlx_core::ane::reason),
        runtime_error=?ane_hw.runtime_error,"Independent ANE execution policy");
    args.dflash2_tree_max_nodes.get_or_insert(
        family
            .map(|family| family.default_tree_max_nodes(profile.is_active()))
            .unwrap_or(0),
    );
    if dflash2 {
        for setting in profile.hardware_ignored_settings() {
            eprintln!(
                "ironmlx generate: M5 tensor-unit setting {setting} ignored: the GPU is older than Apple GPU generation 17"
            );
        }
        eprintln!(
            "ironmlx generate: M5 DFlash2 profile mode={} status={} target={} effective_settings={}",
            profile.mode.as_str(),
            profile.status.as_str(),
            profile.target.as_str(),
            profile.effective_settings_summary()
        );
    }
    if !model_dir.exists() {
        return Err(anyhow::anyhow!(
            "--model must point to a local directory (got '{}')",
            args.model
        ));
    }
    let flash_plan = if ironmlx_runtime::core::flash_load::is_flash(&model_dir)? {
        let tokenizer = Tokenizer::from_model_dir(&model_dir)?;
        let bounds =
            ironmlx_lm::models::qwen3_5::image_processor::PixelBounds::for_model(&model_dir, None)?;
        let mut placeholders = Vec::new();
        for image in &args.images {
            let bytes = std::fs::read(image)
                .with_context(|| format!("reading --image {}", image.display()))?;
            let (_pixels, h, w) =
                ironmlx_lm::models::qwen3_5::image_processor::preprocess(&bytes, bounds)?;
            let count = usize::try_from(h / 2)?
                .checked_mul(usize::try_from(w / 2)?)
                .context("Flash image token overflow")?;
            placeholders.push(format!(
                "<|vision_start|>{}<|vision_end|>",
                "<|image_pad|>".repeat(count)
            ));
        }
        let cap = encode_generate_prompt(&tokenizer, &args, &placeholders)?
            .len()
            .checked_add(args.max_tokens)
            .context("Flash context overflow")?;
        Some(ironmlx_runtime::core::flash_load::plan(
            &model_dir,
            1,
            cap.max(1),
            args.prefill_chunk_size.unwrap_or(2048),
            if args.dflash2_model_dir.is_some() {
                ironmlx_runtime::core::flash_load::DFLASH2_DRAFT_RESERVE_BYTES
            } else if tokenizer.uses_qwen4_chat() && args.mtp_model_dir.is_some() {
                ironmlx_lm::models::qwen4_moe::mtp::embedded_weight_bytes(&model_dir)?
            } else {
                0
            },
            None,
        )?)
    } else {
        None
    };
    let mut loader = if let Some(plan) = &flash_plan {
        plan.open_loader(&model_dir)?
    } else if args.images.is_empty() {
        Loader::open(&model_dir).context("Loader::open")?
    } else {
        Loader::open_multimodal(&model_dir).context("Loader::open_multimodal")?
    };
    let tokenizer = Tokenizer::from_loader(&loader).context("Tokenizer::from_loader")?;

    let architecture =
        ironmlx_lm::models::ModelArchitecture::from_config_value(loader.config_raw_value())?;
    let model_type = architecture.model_type();
    ensure_mtp_generation_supported(architecture, !args.images.is_empty(), &args)?;
    let dflash2_family =
        ensure_dflash2_generation_supported(architecture, loader.config_raw_value(), &args)?;

    match architecture {
        ironmlx_lm::models::ModelArchitecture::Qwen35Dense => {
            let mut model = if args.dflash2_model_dir.is_some() {
                ironmlx_lm::models::Qwen35Model::from_loader_dflash2(&mut loader)
                    .context("Qwen35Model::from_loader_dflash2")?
            } else {
                ironmlx_lm::models::Qwen35Model::from_loader(&loader)
                    .context("Qwen35Model::from_loader")?
            };
            model.configure_m1_profile(args.m1_profile);
            if let Some(family) = dflash2_family {
                run_generation_with_dflash2_model(
                    model,
                    |_| Ok(()),
                    family,
                    &tokenizer,
                    loader,
                    model_type,
                    &args,
                )
            } else if args.mtp_model_dir.is_some() {
                run_generation_with_mtp_model(&model, &tokenizer, &loader, model_type, &args)
            } else {
                run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
            }
        }
        ironmlx_lm::models::ModelArchitecture::Qwen35Moe => {
            if let Some(family) = dflash2_family {
                let model = ironmlx_lm::models::Qwen35MoeModel::from_loader(&loader)
                    .context("Qwen35MoeModel::from_loader")?;
                return run_generation_with_dflash2_model(
                    model,
                    |_| Ok(()),
                    family,
                    &tokenizer,
                    loader,
                    model_type,
                    &args,
                );
            }
            if args.mtp_model_dir.is_some()
                && ironmlx_lm::models::is_qwen36_moe_config(loader.config_raw_value())
            {
                let model = ironmlx_lm::models::Qwen36MoeModel::from_loader(&loader)
                    .context("Qwen36MoeModel::from_loader")?;
                run_generation_with_mtp_model(&model, &tokenizer, &loader, model_type, &args)
            } else {
                let model = ironmlx_lm::models::Qwen35MoeModel::from_loader(&loader)
                    .context("Qwen35MoeModel::from_loader")?;
                if args.mtp_model_dir.is_some() {
                    run_generation_with_mtp_model(&model, &tokenizer, &loader, model_type, &args)
                } else {
                    run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
                }
            }
        }
        ironmlx_lm::models::ModelArchitecture::Gemma4 => {
            let model = ironmlx_lm::models::Gemma4Model::from_loader(&loader)
                .context("Gemma4Model::from_loader")?;
            if args.mtp_model_dir.is_some() {
                run_generation_with_gemma4_drafter_model(
                    &model, &tokenizer, &loader, model_type, &args,
                )
            } else {
                run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
            }
        }
        ironmlx_lm::models::ModelArchitecture::Qwen38FlashNext => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::FlashNext(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Flash-Next load plan missing");
            };
            anyhow::ensure!(args.mtp_model_dir.is_none(), "Flash-Next has no MTP head");
            let model = plan.build_model(
                &loader,
                ironmlx_runtime::core::resident_weights::ResidentWeightsMode::Auto,
            )?;
            if let Some(family) = dflash2_family {
                run_generation_with_dflash2_model(
                    model,
                    |_| Ok(()),
                    family,
                    &tokenizer,
                    loader,
                    model_type,
                    &args,
                )
            } else {
                run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
            }
        }
        ironmlx_lm::models::ModelArchitecture::Qwen4Moe => {
            let Some(ironmlx_runtime::core::flash_load::FlashPlan::Qwen4(plan)) =
                flash_plan.as_ref()
            else {
                anyhow::bail!("Qwen4 MoE load plan missing");
            };
            let mut model = plan.build_model(
                &loader,
                ironmlx_runtime::core::resident_weights::ResidentWeightsMode::Auto,
            )?;
            if let Some(family) = dflash2_family {
                return run_generation_with_dflash2_model(
                    model,
                    |model| model.finish_load(),
                    family,
                    &tokenizer,
                    loader,
                    model_type,
                    &args,
                );
            }
            if let Some(draft_dir) = &args.mtp_model_dir {
                let validation = ironmlx_runtime::core::model_validation::validate_mtp_pair(
                    &model_dir,
                    draft_dir,
                    args.mtp_draft_tokens,
                )?;
                anyhow::ensure!(validation.compatible, "{}", validation.message);
            }
            let request = build_generate_request(&model, &tokenizer, &loader, model_type, &args)?;
            let draft_tokens = mtp_draft_tokens(&loader, &args);
            // The experts are rearranged once the checkpoint's own arrays are
            // gone: the two do not fit side by side.
            drop(loader);
            model.finish_load()?;
            mlx::clear_cache();
            if args.mtp_model_dir.is_some() {
                generate_with_mtp_model(&model, &tokenizer, request, draft_tokens, &args)
            } else {
                generate_with_model(&model, &tokenizer, request)
            }
        }
        ironmlx_lm::models::ModelArchitecture::Glm4MoeLite => {
            let model = ironmlx_lm::models::Glm4MoeLiteModel::from_loader(&loader)
                .context("Glm4MoeLiteModel::from_loader")?;
            run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
        }
        ironmlx_lm::models::ModelArchitecture::Llama => {
            let model = ironmlx_lm::models::LlamaModel::from_loader(&loader)
                .context("LlamaModel::from_loader")?;
            run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
        }
        ironmlx_lm::models::ModelArchitecture::Inkling2 => {
            let model = ironmlx_lm::models::Inkling2Model::from_loader(&loader)
                .context("Inkling2Model::from_loader")?;
            if let Some(draft_dir) = &args.mtp_model_dir {
                let validated = ironmlx_runtime::core::model_validation::validate_mtp_pair(
                    &model_dir,
                    draft_dir,
                    args.mtp_draft_tokens,
                )?;
                if !validated.compatible {
                    return Err(anyhow!("{}", validated.message));
                }
                let block = ironmlx_runtime::core::model_validation::resolve_inkling_dspark_block(
                    loader.config_raw_value(),
                    args.mtp_draft_tokens,
                )?;
                let draft = ironmlx_lm::models::DFlash2DraftModel::from_inkling_sidecar(
                    &loader,
                    &draft_dir.join("mtp.safetensors"),
                )?;
                let request =
                    build_generate_request(&model, &tokenizer, &loader, model_type, &args)?;
                let mut stream = DFlash2TextGenerationStream::new_text_only(
                    &model, &draft, &tokenizer, request, block,
                )?;
                write_generation_events(|| stream.next_token())?;
                eprintln!(
                    "ironmlx generate: dspark_metrics {}",
                    serde_json::to_string(&stream.metrics())?
                );
                return Ok(());
            }
            run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
        }
        ironmlx_lm::models::ModelArchitecture::MuseGlimmer => {
            if let Some(family) = dflash2_family {
                let model = ironmlx_lm::models::MuseGlimmerModel::from_loader_dflash2(&mut loader)
                    .context("MuseGlimmerModel::from_loader_dflash2")?;
                return run_generation_with_dflash2_model(
                    model,
                    |_| Ok(()),
                    family,
                    &tokenizer,
                    loader,
                    model_type,
                    &args,
                );
            }
            let model = ironmlx_lm::models::MuseGlimmerModel::from_loader(&loader)
                .context("MuseGlimmerModel::from_loader")?;
            run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
        }
        ironmlx_lm::models::ModelArchitecture::MiniCpmV46 => {
            let model = ironmlx_lm::models::minicpmv4_6::model_from_loader(&loader)
                .context("minicpmv4_6::model_from_loader")?;
            run_generation_with_model(&model, &tokenizer, &loader, model_type, &args)
        }
        ironmlx_lm::models::ModelArchitecture::DiffusionGemma => {
            let model = ironmlx_lm::models::DiffusionGemmaModel::from_loader(&loader)
                .context("DiffusionGemmaModel::from_loader")?;
            run_diffusion_gemma_generation(&model, &tokenizer, &loader, &args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct GenerateTestCli {
        #[command(flatten)]
        args: GenerateArgs,
    }

    #[test]
    fn enable_thinking_defaults_off_and_can_be_enabled() {
        let default_cli =
            GenerateTestCli::parse_from(["test", "--model", "/tmp/model", "--prompt", "hello"]);
        assert!(!default_cli.args.enable_thinking);

        let enabled_cli = GenerateTestCli::parse_from([
            "test",
            "--model",
            "/tmp/model",
            "--prompt",
            "hello",
            "--enable-thinking",
        ]);
        assert!(enabled_cli.args.enable_thinking);
    }

    #[test]
    fn m1_profile_cli_is_opt_in() {
        let defaults =
            GenerateTestCli::parse_from(["test", "--model", "/tmp/model", "--prompt", "hello"]);
        assert_eq!(
            defaults.args.m1_profile,
            ironmlx_core::m1_profile::M1ProfileMode::Off
        );
        let enabled = GenerateTestCli::parse_from([
            "test",
            "--model",
            "/tmp/model",
            "--prompt",
            "hello",
            "--m1-profile",
            "auto",
        ]);
        assert_eq!(
            enabled.args.m1_profile,
            ironmlx_core::m1_profile::M1ProfileMode::Auto
        );
        assert_eq!(
            enabled.args.m5_dflash2_profile,
            ironmlx_core::m5_profile::M5ProfileMode::Auto
        );
    }

    #[test]
    fn mtp_args_default_off_and_parse_explicit_model_dir() {
        let default_cli =
            GenerateTestCli::parse_from(["test", "--model", "/tmp/model", "--prompt", "hello"]);
        assert!(default_cli.args.mtp_model_dir.is_none());
        assert!(default_cli.args.dflash2_model_dir.is_none());
        assert_eq!(default_cli.args.mtp_draft_tokens, None);
        assert_eq!(default_cli.args.dflash2_block_size, None);
        assert_eq!(default_cli.args.dflash2_draft_bits, None);
        assert_eq!(default_cli.args.dflash2_tree_max_nodes, None);
        assert_eq!(
            default_cli.args.m5_dflash2_profile,
            ironmlx_core::m5_profile::M5ProfileMode::Auto
        );
        assert!(!default_cli.args.dflash2_position_keyed_sampling);

        let enabled_cli = GenerateTestCli::parse_from([
            "test",
            "--model",
            "/tmp/model",
            "--prompt",
            "hello",
            "--mtp-model-dir",
            "/tmp/mtp",
            "--mtp-draft-tokens",
            "6",
        ]);
        assert_eq!(
            enabled_cli.args.mtp_model_dir.as_deref(),
            Some(std::path::Path::new("/tmp/mtp"))
        );
        assert_eq!(enabled_cli.args.mtp_draft_tokens, Some(6));
    }

    #[test]
    fn dflash2_arg_parses_and_policy_is_strictly_isolated() {
        let mut args = GenerateTestCli::parse_from([
            "test",
            "--model",
            "/tmp/model",
            "--prompt",
            "hello",
            "--dflash2-model-dir",
            "/tmp/dflash2",
        ])
        .args;
        assert_eq!(
            args.dflash2_model_dir.as_deref(),
            Some(std::path::Path::new("/tmp/dflash2"))
        );
        assert!(ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args
        )
        .is_ok());

        let architecture_error = ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Moe,
            &serde_json::json!({}),
            &args,
        )
        .expect_err("reject an unqualified MoE target");
        assert!(architecture_error
            .to_string()
            .contains("qualified Qwen3.6-35B-A3B"));

        args.temperature = 0.8;
        assert!(ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .is_ok());

        args.temperature = 0.0;
        args.mtp_model_dir = Some(PathBuf::from("/tmp/mtp"));
        let isolation_error = ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .expect_err("reject MTP combination");
        assert!(isolation_error.to_string().contains("cannot be combined"));

        args.mtp_model_dir = None;
        args.dflash2_block_size = Some(1);
        let block_error = ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .expect_err("reject invalid block size");
        assert!(block_error.to_string().contains("must be in [2, 16]"));

        args.dflash2_block_size = Some(16);
        args.temperature = 0.8;
        args.dflash2_tree_max_nodes = Some(15);
        args.dflash2_position_keyed_sampling = true;
        assert!(ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .is_ok());

        args.temperature = 0.0;
        let keyed_error = ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .expect_err("position-keyed sampling needs positive temperature");
        assert!(keyed_error
            .to_string()
            .contains("temperature greater than zero"));

        args.dflash2_position_keyed_sampling = false;
        args.dflash2_block_size = Some(5);
        args.dflash2_draft_bits = Some(6);
        let draft_bits_error = ensure_dflash2_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            &serde_json::json!({}),
            &args,
        )
        .expect_err("reject unsupported draft quantization");
        assert!(draft_bits_error.to_string().contains("0, 4, or 8"));
    }

    #[test]
    fn mtp_support_policy_allows_qwen_and_gemma4_text_and_vl() {
        let mut args =
            GenerateTestCli::parse_from(["test", "--model", "/tmp/model", "--prompt", "hello"])
                .args;

        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            false,
            &args
        )
        .is_ok());

        args.mtp_model_dir = Some(PathBuf::from("/tmp/mtp"));
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            false,
            &args
        )
        .is_ok());
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Moe,
            false,
            &args
        )
        .is_ok());
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Dense,
            true,
            &args,
        )
        .is_ok());
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Qwen35Moe,
            true,
            &args
        )
        .is_ok());
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            false,
            &args
        )
        .is_ok());
        assert!(ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Gemma4,
            true,
            &args
        )
        .is_ok());

        let arch_err = ensure_mtp_generation_supported(
            ironmlx_lm::models::ModelArchitecture::Llama,
            false,
            &args,
        )
        .unwrap_err();
        assert!(arch_err.to_string().contains("Qwen/Gemma4/Inkling"));
    }
}
