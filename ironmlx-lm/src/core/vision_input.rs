//! Model image configuration and preprocessing of decoded message parts.
//!
//! This layer is model-agnostic: each model module supplies an
//! [`ImageInputProcessor`] that owns its preprocessing, placeholder text,
//! image token and merge geometry, and the shared code below only orders
//! images, collects tensors and rewrites messages.

use std::sync::Arc;

use mlx::Array;

use crate::core::tokenizer::Tokenizer;

/// One image after a model's preprocessing: the tensors (one per slice for
/// multi-slice processors), their `(t, h, w)` patch grids, and the prompt
/// text that stands in for the image.
pub struct PreprocessedImage {
    pub pixel_values: Vec<Array>,
    pub grid_thw: Vec<(i32, i32, i32)>,
    pub placeholder: String,
}

/// A model's image input contract, implemented in the model's own module.
pub trait ImageInputProcessor: Send + Sync {
    /// Patch-grid downsample from preprocessed grid to image tokens.
    fn spatial_merge_size(&self) -> i32;

    /// The id of the token each image embedding replaces.
    fn image_token_id(&self, tokenizer: &Tokenizer) -> i32;

    /// Preprocesses one encoded image.
    fn preprocess(&self, bytes: &[u8]) -> anyhow::Result<PreprocessedImage>;

    /// Most pixels an input image keeps before the processor scales it down,
    /// when a server sets that limit (`--max-image-pixels`).
    fn max_image_pixels(&self) -> Option<u64> {
        None
    }

    /// Whether the chat template takes structured image parts (with an
    /// `image_token_count` each) next to the flattened placeholder text.
    fn native_image_parts(&self) -> bool {
        false
    }
}

#[derive(Clone)]
pub enum VisionInputConfig {
    TextOnly,
    Image(Arc<dyn ImageInputProcessor>),
}

impl VisionInputConfig {
    pub fn image(processor: impl ImageInputProcessor + 'static) -> Self {
        Self::Image(Arc::new(processor))
    }

    /// Resolve the input contract from the same configuration used by the
    /// loader. `max_image_pixels` caps the image size the model's processor
    /// allows (`None`: the model's default cap).
    pub fn from_causal_loader(
        architecture: crate::models::ModelArchitecture,
        loader: &crate::core::Loader,
        max_image_pixels: Option<i32>,
    ) -> anyhow::Result<Self> {
        architecture.vision_input_config(loader, max_image_pixels)
    }

    /// Most pixels an input image keeps before the processor scales it down,
    /// for configurations whose limit a server sets (`--max-image-pixels`).
    pub fn max_image_pixels(&self) -> Option<u64> {
        match self {
            Self::TextOnly => None,
            Self::Image(processor) => processor.max_image_pixels(),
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

/// `open` + `count` × `token` + `close`: the placeholder shape every image
/// processor uses for one image.
pub fn wrapped_placeholder(open: &str, token: &str, count: usize, close: &str) -> String {
    let mut s = String::with_capacity(open.len() + count * token.len() + close.len());
    s.push_str(open);
    for _ in 0..count {
        s.push_str(token);
    }
    s.push_str(close);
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
        VisionInputConfig::Image(processor) => (
            processor.image_token_id(tokenizer),
            processor.spatial_merge_size(),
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

/// For each `DecodedPart::Image`, run the model's [`ImageInputProcessor`],
/// collect `pixel_values` + `grid_thw`, and rewrite every message to plain
/// text with placeholder tokens inserted at the image positions. Wire- and
/// endpoint-agnostic.
///
/// Returns `(flat_text_messages, pixel_values, image_grid_thw)`:
/// - `flat_text_messages` feeds `render_and_encode`,
/// - `pixel_values` is `None` when there are no images (eagerly `eval`'d before
///   return so the tensors are safe to cross into `spawn_blocking`),
/// - `image_grid_thw` has one entry per preprocessed slice (one per image for
///   single-slice processors).
pub fn expand_decoded_messages(
    messages: Vec<DecodedMessage>,
    vision_input: &VisionInputConfig,
) -> anyhow::Result<ExpandedVisionInputs> {
    let spatial_merge_size = match vision_input {
        VisionInputConfig::TextOnly => 1,
        VisionInputConfig::Image(processor) => processor.spatial_merge_size(),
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
                let VisionInputConfig::Image(processor) = vision_input else {
                    unreachable!("image input validated above");
                };
                let image = processor.preprocess(img_bytes)?;
                all_pixel_values.extend(image.pixel_values);
                grid_thw.extend(image.grid_thw);
                placeholders.push(image.placeholder);
            }
        }
    }

    // Second pass: rewrite messages to plain text with placeholders in-order.
    let mut placeholders = placeholders.into_iter();
    let native_chat = matches!(
        vision_input,
        VisionInputConfig::Image(processor) if processor.native_image_parts()
    );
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
                            let &(t, h, w) = grid_iter.next().expect("preprocessed image grid");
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
    use crate::models::qwen3_5;

    fn qwen_input(spatial_merge_size: i32) -> VisionInputConfig {
        VisionInputConfig::image(qwen3_5::image_processor::QwenImageInput {
            spatial_merge_size,
            pixel_bounds: qwen3_5::image_processor::PixelBounds::PROCESSOR_DEFAULT,
            rescale: qwen3_5::image_processor::Rescale::Float,
            native_image_parts: false,
        })
    }

    #[test]
    fn wrapped_placeholder_wraps_n_tokens() {
        assert_eq!(
            wrapped_placeholder("<|vision_start|>", "<|image_pad|>", 2, "<|vision_end|>"),
            "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
        );
        assert_eq!(
            wrapped_placeholder("<|image>", "<|image|>", 2, "<image|>"),
            "<|image><|image|><|image|><image|>"
        );
    }

    #[test]
    fn text_only_message_passes_through_with_no_pixels() {
        let msgs = vec![DecodedMessage {
            role: "user".to_string(),
            parts: vec![DecodedPart::Text("hello".to_string())],
            reasoning_content: None,
        }];
        let (flat, pv, grid) = expand_decoded_messages(msgs, &qwen_input(2)).unwrap();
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
            &VisionInputConfig::image(crate::models::minicpmv4_6::MiniCpmV46ImageInput {
                spatial_merge_size: 4,
                image_token_id: 248_056,
            }),
            &tok,
        );
        assert_eq!(merge, 4, "MiniCpmV46 spatial_merge_size");
        assert_eq!(tok_id, 99_999, "MiniCpmV46 image_pad token id");

        // Qwen: merge size propagated; same image_pad token.
        let (tok_id, merge) = derive_image_token_and_merge(&qwen_input(2), &tok);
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
        let (tok_id, merge) = derive_image_token_and_merge(
            &VisionInputConfig::image(crate::models::gemma4::image_processor::Gemma4ImageInput {
                vision_config,
                image_token_id: None,
            }),
            &tok,
        );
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
            &VisionInputConfig::image(crate::models::gemma4::image_processor::Gemma4ImageInput {
                vision_config,
                image_token_id: Some(77_777),
            }),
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

        let (flat, pv, grid) = expand_decoded_messages(msgs, &qwen_input(2)).unwrap();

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
