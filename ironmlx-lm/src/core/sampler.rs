//! Compatibility exports for shared sampling computation.
#[cfg(test)]
pub(crate) use ironmlx_core::sampler::draw_uniforms;
pub use ironmlx_core::sampler::{sample_batch, Sampler};
pub(crate) use ironmlx_core::sampler::{
    sample_target_tokens_with_uniforms_batch, CompactTopKRows, TokenDraws,
};
#[cfg(test)]
pub(crate) use test_support::{SamplingDistribution, SamplingTestExt};

#[cfg(test)]
mod test_support;
