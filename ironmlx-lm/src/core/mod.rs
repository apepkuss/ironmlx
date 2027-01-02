//! Model loading, input, output, and computation contracts.
#[cfg(unix)]
pub mod active_pages;
pub mod audio_input;
pub mod cache;
pub mod chat_template;
pub mod constrained;
pub(crate) mod fractional_q4;
pub mod generated_output;
pub mod image_input;
pub(crate) mod image_resample;
pub mod json_schema;
pub mod load_observer;
pub mod loader;
pub mod model;
pub mod model_input;
mod muse_glimmer_chat;
pub mod native_output;
#[cfg(unix)]
pub mod paged_experts;
pub mod paging_stats;
mod qwen4_tokenizer;
pub mod reasoning_budget;
pub mod residency;
pub mod sampler;
mod semantic_constraint;
pub mod speculative_model;
#[cfg(unix)]
pub mod tensor_file;
pub mod tokenizer;
pub mod tool_calling;
mod tool_prompt_cache;
pub mod vision;
pub mod vision_input;
pub mod weights;
pub use cache::KVCache;
pub use chat_template::{ChatTemplate, Message};
pub use generated_output::{
    AudioChunk, CapabilitySupport, CollectedGeneratedOutput, GeneratedFinishReason,
    GeneratedOutputDecoder, GeneratedOutputEvent, ImageArtifact, InputCapabilityProfile,
    ModelCapabilityProfile, OutputCapabilityProfile, ToolOutputDecoderConfig,
};
pub use load_observer::{LoadCancelled, LoadObserver, LoadObserverSnapshot, WeightComponent};
pub use loader::{
    preflight_model_metadata, EosTokenId, Loader, ModelMetadataPreflight, QuantMeta, QuantMode,
    QuantizationMetadataPreflight, TokenizerConfig, WEIGHT_EVAL_CHUNK_BYTES,
};
pub use model::Model;
pub use native_output::{NativeOutputDecoderConfig, NativeOutputDialect, NativeOutputParser};
pub use sampler::Sampler;
pub use tokenizer::Tokenizer;
pub use tool_calling::{AgentMessage, ToolCall, ToolDefinition, ToolDialect};
pub(crate) use weights::logical_width_from_packed;

pub mod speculative_ops;

pub mod prompt_images;

pub mod artifact_identity;
