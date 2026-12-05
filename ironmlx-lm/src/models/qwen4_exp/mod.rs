//! Flash-Next computation and bounded-storage building blocks.
//!
//! The execution architecture remains unregistered until its complete model,
//! request state and reference gates pass. Importing files does not certify
//! inference. See the pinned component fixtures for the reference identities.
pub mod attention;
#[cfg(unix)]
pub mod cache;
pub mod config;
#[cfg(unix)]
mod dflash2;
pub mod history;
pub mod hyper;
mod index_scores;
#[cfg(unix)]
mod indexed_sdpa;
pub mod math;
#[cfg(unix)]
mod model;
#[cfg(unix)]
mod ordinary_decode;
mod ordinary_hc;
mod ordinary_sdpa;
#[cfg(unix)]
mod paged_moe;
#[cfg(unix)]
mod paged_qsa;
#[cfg(feature = "test-support")]
pub use paged_moe::PagedMoe;
#[cfg(unix)]
pub mod ple;
pub mod ple_index;
#[cfg(unix)]
pub mod ple_rows;
#[cfg(unix)]
mod prefix;
mod qsa_kernel;
pub(crate) mod qwen4_m5;
#[cfg(unix)]
mod qwen4_m5_draft;
mod qwen4_m5_head;
mod qwen4_m5_ple;
mod qwen4_m5_sdpa;
#[cfg(unix)]
pub mod text_model;
#[cfg(unix)]
mod vision;
#[cfg(unix)]
mod weight_residency;

#[cfg(unix)]
pub mod load_plan;

pub(crate) mod gdn_kernel;

pub mod mtp;

mod draft_alignment;
