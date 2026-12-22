//! Building blocks shared by the hybrid QSA models, Qwen3.8 Flash-Next
//! (`qwen4_exp`) and Qwen4 MoE: request state and its durable prefix layout,
//! bounded SSD storage, the checkpoint geometry, and kernels whose geometry
//! comes from the caller. Nothing here may depend on which model is running.
#[cfg(unix)]
pub mod cache;
pub mod config;
pub(crate) mod gdn_kernel;
pub mod history;
pub(crate) mod index_scores;
#[cfg(unix)]
pub(crate) mod indexed_sdpa;
pub mod kv_pack;
#[cfg(unix)]
pub mod layer_state;
pub mod math;
#[cfg(unix)]
pub(crate) mod ordinary_sdpa;
#[cfg(unix)]
pub(crate) mod paged_moe;
#[cfg(unix)]
pub(crate) mod paged_qsa;
pub mod ple_index;
#[cfg(unix)]
pub(crate) mod prefix;
pub(crate) mod qsa_grouped_prefill;
pub(crate) mod qsa_kernel;
#[cfg(unix)]
pub(crate) mod qsa_partial;
pub mod qsa_state;
pub(crate) mod qsa_tensor_prefill;
