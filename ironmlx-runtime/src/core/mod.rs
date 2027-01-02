//! Generation infrastructure that's model-agnostic.

pub mod cache;
pub(crate) mod chat_prefix;
pub mod data_root;
pub mod dflash2;
pub mod gemma4_generation;
pub mod generate;
pub mod generation_types;
pub mod kv_growth;
pub mod memory_budget;
pub mod mtp_draft_cap_calibration;
pub mod process_memory;
pub mod prompt_lookup;
pub mod runtime_activity;
pub mod runtime_metrics;
pub mod runtime_usage;
pub mod scheduler;
pub mod scheduler_autotune;
pub mod speculative;
pub mod speculative_qualification;
pub(crate) mod vl_prefix;

pub use dflash2::DFlash2Metrics;
pub use dflash2::DFlash2TextGenerationStream;
pub use generate::{GenerateEvent, GenerateRequest, GenerationStream};
pub use scheduler::{Phase, RequestId, RequestState, Scheduler, SchedulerError, StepEvent};

pub mod resident_weights;
pub mod runtime_config;

pub(crate) mod adaptive_admission;
pub(crate) mod dflash2_actor;
pub(crate) mod dflash2_budget;
pub(crate) mod dflash2_group_cost;
pub(crate) mod dflash2_lookup;
pub(crate) mod dflash2_prefix_store;
pub(crate) mod dflash2_prefix_writer;
pub(crate) mod dflash2_step_diagnostic;
pub(crate) mod dflash2_token_diagnostic;
pub(crate) mod playback_priority;
pub(crate) mod qwen4_m1_budget;
pub mod scheduler_actor;
pub mod task_execution;

pub mod diffusion_execution;
pub mod qwen_image_execution;

pub mod scheduler_profile_context;
pub mod scheduler_profile_store;

pub mod scheduler_resolution;

pub mod page_storage;

pub mod engine_state;
pub mod runtime_health;

pub mod model_validation;

pub mod engine_pool;
pub mod load_error;
pub mod load_registry;

pub mod input_preparation;
pub mod single_request;

pub mod direct_execution;

pub mod model_management;

pub mod model_capacity;

pub mod asr_execution;
pub mod audio_execution;
pub mod decision_execution;

pub mod embedding_execution;

pub mod alignment_execution;
pub mod diarization_execution;
pub mod separation_execution;

pub mod flash_load;
