//! Model image configuration and preprocessing of decoded message parts.

use mlx::Array;

#[derive(Clone)]
pub enum VisionInputConfig {
    TextOnly,
    Inkling2 {
        vision_config: crate::models::inkling2::config::VisionConfig,
        max_pixels: usize,
    },
    Qwen {
        spatial_merge_size: i32,
        /// Pixel range images are resized into: the checkpoint's processor
        /// range with the serving cap applied.
        pixel_bounds: qwen3_5::image_processor::PixelBounds,
    },
    /// Flash follows the pinned MLX-VLM NumPy rescaling arithmetic.
    Qwen38Flash {
        spatial_merge_size: i32,
        pixel_bounds: qwen3_5::image_processor::PixelBounds,
    },
    Qwen4 {
        spatial_merge_size: i32,
        pixel_bounds: qwen3_5::image_processor::PixelBounds,
    },
    Gemma4 {
        vision_config: crate::models::gemma4::Gemma4VisionConfig,
    },
    DiffusionGemma {
        vision_config: crate::models::gemma4::Gemma4VisionConfig,
        image_token_id: Option<i32>,
    },
    MiniCpmV46 {
        /// Effective image-token downsample = 4 (VitMerger 2×2 × Merger 2×2).
        spatial_merge_size: i32,
    },
}

use crate::core::tokenizer::Tokenizer;
use crate::models::{gemma4, qwen3_5};

impl VisionInputConfig {
    /// Resolve the input contract from the same configuration used by the
    /// loader. `max_image_pixels` caps the image size a Qwen checkpoint's
    /// processor allows (`None`: the default cap).
    pub fn from_causal_loader(
        architecture: crate::models::ModelArchitecture,
        loader: &crate::core::Loader,
        max_image_pixels: Option<i32>,
    ) -> anyhow::Result<Self> {
        use crate::models::ModelArchitecture;
        Ok(match architecture {
            ModelArchitecture::Qwen35Dense
            | ModelArchitecture::Qwen35Moe
            | ModelArchitecture::Qwen38FlashNext
            | ModelArchitecture::Qwen4Moe => {
                match loader
                    .config_raw_value()
                    .get("vision_config")
                    .filter(|value| !value.is_null())
                {
                    Some(value) => {
                        let config: qwen3_5::VisionConfig = serde_json::from_value(value.clone())?;
                        let max_image_pixels = max_image_pixels.or((architecture
                            == ModelArchitecture::Qwen4Moe)
                            .then_some(crate::models::qwen4_exp::QWEN4_DEFAULT_MAX_IMAGE_PIXELS));
                        let pixel_bounds = qwen3_5::image_processor::PixelBounds::for_model(
                            loader.model_dir(),
                            max_image_pixels,
                        )?;
                        if architecture == ModelArchitecture::Qwen4Moe {
                            Self::Qwen4 {
                                spatial_merge_size: config.spatial_merge_size,
                                pixel_bounds,
                            }
                        } else if architecture == ModelArchitecture::Qwen38FlashNext {
                            Self::Qwen38Flash {
                                spatial_merge_size: config.spatial_merge_size,
                                pixel_bounds,
                            }
                        } else {
                            Self::Qwen {
                                spatial_merge_size: config.spatial_merge_size,
                                pixel_bounds,
                            }
                        }
                    }
                    None => Self::TextOnly,
                }
            }
            ModelArchitecture::Inkling2 => crate::models::Inkling2Config::from_loader(loader)?
                .vision_config
                .map(|vision_config| Self::Inkling2 {
                    vision_config,
                    max_pixels: max_image_pixels.unwrap_or(4_194_304).max(1) as usize,
                })
                .unwrap_or(Self::TextOnly),
            ModelArchitecture::Gemma4 => crate::models::Gemma4Config::from_loader(loader)?
                .vision_config
                .map(|vision_config| Self::Gemma4 { vision_config })
                .unwrap_or(Self::TextOnly),
            ModelArchitecture::MiniCpmV46 => Self::MiniCpmV46 {
                spatial_merge_size: 4,
            },
            ModelArchitecture::Glm4MoeLite | ModelArchitecture::Llama => Self::TextOnly,
            ModelArchitecture::DiffusionGemma => {
                anyhow::bail!("diffusion vision configuration requires its dedicated loader")
            }
        })
    }

    /// Most pixels an input image keeps before the processor scales it down,
    /// for configurations whose limit a server sets (`--max-image-pixels`).
    pub fn max_image_pixels(&self) -> Option<u64> {
        match self {
            Self::Qwen { pixel_bounds, .. }
            | Self::Qwen38Flash { pixel_bounds, .. }
            | Self::Qwen4 { pixel_bounds, .. } => u64::try_from(pixel_bounds.max_pixels).ok(),
            Self::Inkling2 { max_pixels, .. } => u64::try_from(*max_pixels).ok(),
            _ => None,
        }
    }

    pub fn validate_image_input(&self) -> Result<(), crate::core::image_input::ImageInputError> {
        if matches!(self, Self::TextOnly) {
            Err(crate::core::image_input::ImageInputError::ModelUnsupported)
        } else {
            Ok(())
        }
    }
}

/// A single content part after the endpoint's wire format has been decoded to
/// raw bytes (protocol-agnostic).
pub enum DecodedPart {
    Text(String),
    Image(Vec<u8>),
}

/// A message after wire-format decoding. Both endpoints normalize into this
/// before calling [`expand_decoded_messages`].
pub struct DecodedMessage {
    pub role: String,
    pub parts: Vec<DecodedPart>,
    pub reasoning_content: Option<String>,
}

/// Qwen3.5-VL placeholder: `<|vision_start|>` + N × `<|image_pad|>` + `<|vision_end|>`.
fn qwen_placeholder(n: usize) -> String {
    let mut s = String::from("<|vision_start|>");
    for _ in 0..n {
        s.push_str("<|image_pad|>");
    }
    s.push_str("<|vision_end|>");
    s
}

/// Gemma4 placeholder: `<|image>` + N × `<|image|>` + `<image|>`.
fn gemma4_placeholder(n: usize) -> String {
    let mut s = String::from("<|image>");
    for _ in 0..n {
        s.push_str("<|image|>");
    }
    s.push_str("<image|>");
    s
}

/// Derive `(image_token_id, spatial_merge_size)` for the active model. Both
/// endpoints need `image_token_id` to populate `GenerateRequest`, so this is
/// the single shared source of the derivation (was inline in `openai.rs`).
pub fn derive_image_token_and_merge(
    vision_input: &VisionInputConfig,
    tokenizer: &Tokenizer,
) -> (i32, i32) {
    match vision_input {
        VisionInputConfig::TextOnly => (-1, 1),
        VisionInputConfig::Inkling2 { vision_config, .. } => (
            tokenizer
                .token_to_id(crate::models::inkling2::image_processor::IMAGE_TOKEN)
                .unwrap_or(200_054) as i32,
            vision_config.adapter_merge_size,
        ),
        VisionInputConfig::Qwen {
            spatial_merge_size, ..
        }
        | VisionInputConfig::Qwen38Flash {
            spatial_merge_size, ..
        }
        | VisionInputConfig::Qwen4 {
            spatial_merge_size, ..
        } => (
            tokenizer
                .token_to_id("<|image_pad|>")
                .map(|id| id as i32)
                .unwrap_or(crate::core::model_input::IMAGE_TOKEN_ID),
            *spatial_merge_size,
        ),
        VisionInputConfig::Gemma4 { vision_config } => (
            tokenizer
                .token_to_id("<|image|>")
                .map(|id| id as i32)
                .unwrap_or(258_880),
            vision_config.pooling_kernel_size,
        ),
        VisionInputConfig::DiffusionGemma {
            vision_config,
            image_token_id,
        } => (
            tokenizer
                .token_to_id("<|image|>")
                .map(|id| id as i32)
                .or(*image_token_id)
                .unwrap_or(258_880),
            vision_config.pooling_kernel_size,
        ),
        VisionInputConfig::MiniCpmV46 { spatial_merge_size } => (
            tokenizer
                .token_to_id("<|image_pad|>")
                .map(|id| id as i32)
                .unwrap_or(248_056),
            *spatial_merge_size,
        ),
    }
}

/// Output of [`expand_decoded_messages`]: `(flat_text_messages, pixel_values, image_grid_thw)`.
#[derive(Debug, Clone)]
pub struct PreparedTextMessage {
    pub role: String,
    pub content: String,
    pub native_parts: Option<Vec<serde_json::Value>>,
    pub reasoning_content: Option<String>,
}

pub type ExpandedVisionInputs = (
    Vec<PreparedTextMessage>,
    Option<Vec<Array>>,
    Vec<(i32, i32, i32)>,
);

/// For each `DecodedPart::Image`, run the `vision_input`-specific preprocess
/// (Qwen / Gemma4 / MiniCpmV46), collect `pixel_values` + `grid_thw`, and
/// rewrite every message to plain text with placeholder tokens inserted at the
/// image positions. Wire- and endpoint-agnostic.
///
/// Returns `(flat_text_messages, pixel_values, image_grid_thw)`:
/// - `flat_text_messages` feeds `render_and_encode`,
/// - `pixel_values` is `None` when there are no images (eagerly `eval`'d before
///   return so the tensors are safe to cross into `spawn_blocking`),
/// - `image_grid_thw` has one entry per image (MiniCPM-V multi-slice: one per slice).
pub fn expand_decoded_messages(
    messages: Vec<DecodedMessage>,
    vision_input: &VisionInputConfig,
) -> anyhow::Result<ExpandedVisionInputs> {
    let spatial_merge_size = match vision_input {
        VisionInputConfig::TextOnly => 1,
        VisionInputConfig::Inkling2 { vision_config, .. } => vision_config.adapter_merge_size,
        VisionInputConfig::Qwen {
            spatial_merge_size, ..
        }
        | VisionInputConfig::Qwen38Flash {
            spatial_merge_size, ..
        }
        | VisionInputConfig::Qwen4 {
            spatial_merge_size, ..
        } => *spatial_merge_size,
        VisionInputConfig::Gemma4 { vision_config } => vision_config.pooling_kernel_size,
        VisionInputConfig::DiffusionGemma { vision_config, .. } => {
            vision_config.pooling_kernel_size
        }
        VisionInputConfig::MiniCpmV46 { spatial_merge_size } => *spatial_merge_size,
    };
    if spatial_merge_size <= 0 {
        return Err(anyhow::anyhow!(
            "expand_decoded_messages: spatial_merge_size must be > 0 (got {spatial_merge_size})"
        ));
    }

    let mut all_pixel_values: Vec<Array> = Vec::new();
    let mut grid_thw: Vec<(i32, i32, i32)> = Vec::new();
    let mut placeholders: Vec<String> = Vec::new();

    // First pass: preprocess every image part in order.
    for msg in &messages {
        for part in &msg.parts {
            if let DecodedPart::Image(img_bytes) = part {
                vision_input.validate_image_input()?;
                match vision_input {
                    VisionInputConfig::TextOnly => unreachable!("image input validated above"),
                    VisionInputConfig::Inkling2 {
                        vision_config,
                        max_pixels,
                    } => {
                        let (pixels, gh, gw) =
                            crate::models::inkling2::image_processor::preprocess(
                                img_bytes,
                                vision_config,
                                *max_pixels,
                            )?;
                        let n = (gh / spatial_merge_size * (gw / spatial_merge_size)) as usize;
                        placeholders.push(format!(
                            "<|content_image|>{}<|end_message|>",
                            crate::models::inkling2::image_processor::IMAGE_TOKEN.repeat(n)
                        ));
                        all_pixel_values.push(pixels);
                        grid_thw.push((1, gh, gw));
                    }
                    VisionInputConfig::Qwen { pixel_bounds, .. }
                    | VisionInputConfig::Qwen38Flash { pixel_bounds, .. }
                    | VisionInputConfig::Qwen4 { pixel_bounds, .. } => {
                        let (pv, gh, gw) = if matches!(
                            vision_input,
                            VisionInputConfig::Qwen38Flash { .. } | VisionInputConfig::Qwen4 { .. }
                        ) {
                            qwen3_5::image_processor::preprocess_numpy_rescale(
                                img_bytes,
                                *pixel_bounds,
                            )?
                        } else {
                            qwen3_5::image_processor::preprocess(img_bytes, *pixel_bounds)?
                        };
                        let n = ((gh / spatial_merge_size) * (gw / spatial_merge_size)) as usize;
                        placeholders.push(qwen_placeholder(n));
                        all_pixel_values.push(pv);
                        grid_thw.push((1, gh, gw));
                    }
                    VisionInputConfig::Gemma4 { vision_config } => {
                        let processed =
                            gemma4::image_processor::preprocess(img_bytes, vision_config)?;
                        placeholders.push(gemma4_placeholder(processed.soft_tokens));
                        grid_thw.push((1, processed.grid_h, processed.grid_w));
                        all_pixel_values.push(processed.pixel_values);
                    }
                    VisionInputConfig::DiffusionGemma { vision_config, .. } => {
                        let processed =
                            gemma4::image_processor::preprocess(img_bytes, vision_config)?;
                        placeholders.push(gemma4_placeholder(processed.soft_tokens));
                        grid_thw.push((1, processed.grid_h, processed.grid_w));
                        all_pixel_values.push(processed.pixel_values);
                    }
                    VisionInputConfig::MiniCpmV46 { .. } => {
                        // Multi-slice (LLaVA-UHD): single source of truth for the
                        // divisibility guard, token count, and placeholder.
                        let parts = crate::models::minicpmv4_6::preprocess_sliced_to_parts(
                            img_bytes,
                            spatial_merge_size,
                        )?;
                        all_pixel_values.extend(parts.pixel_values);
                        grid_thw.extend(parts.grid_thw);
                        placeholders.push(parts.placeholder);
                    }
                }
            }
        }
    }

    // Second pass: rewrite messages to plain text with placeholders in-order.
    let mut placeholders = placeholders.into_iter();
    let native_chat = matches!(vision_input, VisionInputConfig::Qwen4 { .. });
    let mut grid_iter = grid_thw.iter();
    let flat_messages: Vec<PreparedTextMessage> = messages
        .into_iter()
        .map(|msg| {
            let mut out = String::new();
            let mut native_parts = native_chat.then(Vec::new);
            for part in msg.parts {
                match part {
                    DecodedPart::Text(text) => {
                        out.push_str(&text);
                        if let Some(parts) = &mut native_parts {
                            parts.push(serde_json::json!({"type":"text", "text":text}));
                        }
                    }
                    DecodedPart::Image(_) => {
                        out.push_str(&placeholders.next().unwrap_or_default());
                        if let Some(parts) = &mut native_parts {
                            let &(t, h, w) = grid_iter.next().expect("preprocessed Qwen4 image");
                            let count = t * (h / spatial_merge_size) * (w / spatial_merge_size);
                            parts.push(
                                serde_json::json!({"type":"image", "image_token_count":count}),
                            );
                        }
                    }
                }
            }
            PreparedTextMessage {
                role: msg.role,
                content: out,
                native_parts,
                reasoning_content: msg.reasoning_content,
            }
        })
        .collect();

    let pixel_values = if all_pixel_values.is_empty() {
        None
    } else {
        // Eagerly materialize on this thread before the tensor crosses into
        // spawn_blocking, where a different worker thread's default MLX stream
        // cannot evaluate this thread's lazy graph.
        for pv in &all_pixel_values {
            mlx::transforms::eval(&[pv])?;
        }
        Some(all_pixel_values)
    };

    Ok((flat_messages, pixel_values, grid_thw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_qwen_wraps_n_pads() {
        assert_eq!(
            qwen_placeholder(2),
            "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
        );
    }

    #[test]
    fn placeholder_gemma4_wraps_n_pads() {
        assert_eq!(gemma4_placeholder(2), "<|image><|image|><|image|><image|>");
    }

    #[test]
    fn text_only_message_passes_through_with_no_pixels() {
        let msgs = vec![DecodedMessage {
            role: "user".to_string(),
            parts: vec![DecodedPart::Text("hello".to_string())],
            reasoning_content: None,
        }];
        let (flat, pv, grid) = expand_decoded_messages(
            msgs,
            &VisionInputConfig::Qwen {
                spatial_merge_size: 2,
                pixel_bounds: qwen3_5::image_processor::PixelBounds::PROCESSOR_DEFAULT,
            },
        )
        .unwrap();
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].content, "hello");
        assert!(pv.is_none());
        assert!(grid.is_empty());
    }

    /// Build a minimal in-memory `Tokenizer` that maps `<|image_pad|>` → 99_999
    /// and `<|image|>` → 88_888.  Uses a hardcoded minimal WordLevel JSON so no
    /// checkpoint or extra crate is needed.
    fn make_stub_tokenizer() -> crate::core::tokenizer::Tokenizer {
        // Minimal tokenizers-0.20 WordLevel JSON with two special tokens.
        // Verified format with the Python `tokenizers` library.
        const JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":99999,"content":"<|image_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":88888,"content":"<|image|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<|image_pad|>":99999,"<|image|>":88888},"unk_token":"[UNK]"}}"#;

        // Write to a per-process-unique temp file so `Tokenizer::from_files` can
        // read it (it requires a `Path`).  The pid suffix avoids races when tests
        // run concurrently in separate processes.  The file is removed immediately
        // after loading since `from_files` has already read it.
        let path = std::env::temp_dir().join(format!(
            "ironmlx_stub_tokenizer_test_{}.json",
            std::process::id()
        ));
        std::fs::write(&path, JSON).expect("write stub tokenizer json");
        let cfg = crate::core::loader::TokenizerConfig {
            chat_template: None,
            eos_token: None,
            bos_token: None,
            pad_token: None,
            eos_token_id: None,
        };
        let tok = crate::core::tokenizer::Tokenizer::from_files(&path, &cfg)
            .expect("load stub tokenizer");
        let _ = std::fs::remove_file(&path); // best-effort cleanup; from_files already read it
        tok
    }

    /// Restored from the deleted `openai.rs` tests: `derive_image_token_and_merge`
    /// must return the correct `spatial_merge_size` (second element) for every
    /// `VisionInputConfig` variant.  Token-id assertions use the stub tokenizer.
    #[test]
    fn derive_image_token_and_merge_returns_correct_merge_size() {
        let tok = make_stub_tokenizer();

        // MiniCpmV46: merge size propagated from config; token id from vocab or fallback.
        let (tok_id, merge) = derive_image_token_and_merge(
            &VisionInputConfig::MiniCpmV46 {
                spatial_merge_size: 4,
            },
            &tok,
        );
        assert_eq!(merge, 4, "MiniCpmV46 spatial_merge_size");
        assert_eq!(tok_id, 99_999, "MiniCpmV46 image_pad token id");

        // Qwen: merge size propagated; same image_pad token.
        let (tok_id, merge) = derive_image_token_and_merge(
            &VisionInputConfig::Qwen {
                spatial_merge_size: 2,
                pixel_bounds: qwen3_5::image_processor::PixelBounds::PROCESSOR_DEFAULT,
            },
            &tok,
        );
        assert_eq!(merge, 2, "Qwen spatial_merge_size");
        assert_eq!(tok_id, 99_999, "Qwen image_pad token id");

        // Gemma4: merge size == pooling_kernel_size; token id comes from <|image|>.
        let vision_config = crate::models::gemma4::Gemma4VisionConfig {
            model_type: "gemma4_vision".to_string(),
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            head_dim: 72,
            global_head_dim: None,
            hidden_activation: "gelu_pytorch_tanh".to_string(),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 8192,
            attention_bias: false,
            attention_dropout: 0.0,
            layer_types: None,
            rope_parameters: None,
            default_output_length: 256,
            patch_size: 14,
            position_embedding_size: 8192,
            pooling_kernel_size: 3,
            use_clipped_linears: false,
            standardize: false,
            mm_embed_dim: 0,
            mm_posemb_size: 0,
            model_patch_size: 0,
            output_proj_dims: 0,
        };
        let (tok_id, merge) =
            derive_image_token_and_merge(&VisionInputConfig::Gemma4 { vision_config }, &tok);
        assert_eq!(merge, 3, "Gemma4 pooling_kernel_size");
        assert_eq!(tok_id, 88_888, "Gemma4 image token id");

        let vision_config = crate::models::gemma4::Gemma4VisionConfig {
            model_type: "gemma4_vision".to_string(),
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            head_dim: 72,
            global_head_dim: None,
            hidden_activation: "gelu_pytorch_tanh".to_string(),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 8192,
            attention_bias: false,
            attention_dropout: 0.0,
            layer_types: None,
            rope_parameters: None,
            default_output_length: 256,
            patch_size: 14,
            position_embedding_size: 8192,
            pooling_kernel_size: 5,
            use_clipped_linears: false,
            standardize: false,
            mm_embed_dim: 0,
            mm_posemb_size: 0,
            model_patch_size: 0,
            output_proj_dims: 0,
        };
        let (tok_id, merge) = derive_image_token_and_merge(
            &VisionInputConfig::DiffusionGemma {
                vision_config,
                image_token_id: Some(77_777),
            },
            &tok,
        );
        assert_eq!(merge, 5, "DiffusionGemma pooling_kernel_size");
        assert_eq!(
            tok_id, 88_888,
            "DiffusionGemma tokenizer image token id wins"
        );
    }

    /// Restored from the deleted `openai.rs` tests: `expand_decoded_messages`
    /// must insert placeholders in the exact order of image parts, preserving
    /// surrounding text.  Two images interleaved: [Text, Image, Text, Image, Text].
    #[test]
    fn expand_decoded_messages_interleaves_placeholders_in_part_order() {
        // Use the real COCO fixture — same bytes the image_processor unit tests use.
        let img_bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ironmlx/tests/fixtures/qwen35_vl/coco_sample.jpg"
        ))
        .expect("read coco_sample.jpg fixture");

        let msgs = vec![DecodedMessage {
            role: "user".to_string(),
            parts: vec![
                DecodedPart::Text("a ".to_string()),
                DecodedPart::Image(img_bytes.clone()),
                DecodedPart::Text(" b ".to_string()),
                DecodedPart::Image(img_bytes),
                DecodedPart::Text(" c".to_string()),
            ],
            reasoning_content: None,
        }];

        let (flat, pv, grid) = expand_decoded_messages(
            msgs,
            &VisionInputConfig::Qwen {
                spatial_merge_size: 2,
                pixel_bounds: qwen3_5::image_processor::PixelBounds::PROCESSOR_DEFAULT,
            },
        )
        .unwrap();

        assert_eq!(flat.len(), 1);
        let text = flat[0].content.clone();

        // Structural ordering: "a <ph1> b <ph2> c"
        assert!(
            text.starts_with("a "),
            "text must start with \"a \": got {text:?}"
        );
        assert!(
            text.ends_with(" c"),
            "text must end with \" c\": got {text:?}"
        );
        // Both placeholders are <|vision_start|>…<|vision_end|>; find their positions.
        let first = text.find("<|vision_start|>").expect("first placeholder");
        let second = text.rfind("<|vision_start|>").expect("second placeholder");
        assert_ne!(first, second, "must be two distinct placeholder blocks");
        // The text " b " must appear between the end of the first placeholder
        // and the start of the second.
        let first_end =
            text.find("<|vision_end|>").expect("first vision_end") + "<|vision_end|>".len();
        let mid = &text[first_end..second];
        assert_eq!(
            mid, " b ",
            "text between the two image placeholders must be \" b \""
        );

        // Pixel values collected for both images; grid has two entries.
        assert!(pv.is_some(), "pixel_values must be Some for image message");
        assert_eq!(grid.len(), 2, "one grid entry per image");
    }
}

#[cfg(test)]
mod text_only_tests {
    use super::*;

    #[test]
    fn text_only_preserves_text_and_rejects_decoded_images() {
        let message = |part| DecodedMessage {
            role: "user".into(),
            parts: vec![part],
            reasoning_content: None,
        };
        let (text, pixels, grid) = expand_decoded_messages(
            vec![message(DecodedPart::Text("hello".into()))],
            &VisionInputConfig::TextOnly,
        )
        .unwrap();
        assert_eq!(text.len(), 1);
        assert!(pixels.is_none() && grid.is_empty());
        let error = expand_decoded_messages(
            vec![message(DecodedPart::Image(Vec::new()))],
            &VisionInputConfig::TextOnly,
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<crate::core::image_input::ImageInputError>(),
            Some(&crate::core::image_input::ImageInputError::ModelUnsupported)
        );
    }
}
