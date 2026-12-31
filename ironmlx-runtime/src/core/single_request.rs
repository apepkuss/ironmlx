//! Synchronous single-request MTP execution, independent of CLI or HTTP output.

use std::collections::VecDeque;

use anyhow::Context;
use ironmlx_lm::core::speculative_model::MtpSpeculativeModel;
use ironmlx_lm::core::tokenizer::{DecodeStream, Tokenizer};
use ironmlx_lm::core::vision::DenseVlMethods;

use super::generation_types::{GenerateEvent, GenerateRequest};
use super::scheduler::{Phase, Scheduler, StepEvent};
use super::speculative::{MtpSpeculativeConfig, QwenMtpDraftPolicyState};
use crate::Result;

fn mtp_scheduler_effective_cap_for_cli(request_cap: usize, model_max_context: i32) -> usize {
    let request_cap =
        request_cap.max(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF as usize);
    let headroom_cap =
        ((request_cap as f64) / crate::core::memory_budget::SOFT_LIMIT_FRAC).ceil() as usize;
    let headroom_cap = headroom_cap.max(request_cap);
    let model_max_context = usize::try_from(model_max_context).unwrap_or(0);
    if model_max_context == 0 {
        headroom_cap
    } else {
        headroom_cap.min(model_max_context)
    }
}

pub struct MtpSchedulerGenerationStream<'m, M: MtpSpeculativeModel> {
    model: &'m M,
    mtp: &'m M::MtpHead,
    scheduler: Scheduler<M>,
    cfg: MtpSpeculativeConfig,
    pending: VecDeque<StepEvent>,
    did_prefill: bool,
    finished: bool,
    detok: DecodeStream<'m>,
}

impl<'m, M: MtpSpeculativeModel + DenseVlMethods> MtpSchedulerGenerationStream<'m, M> {
    pub fn new(
        model: &'m M,
        mtp: &'m M::MtpHead,
        tokenizer: &'m Tokenizer,
        request: GenerateRequest,
        cfg: MtpSpeculativeConfig,
    ) -> Result<Self> {
        let request_cap = request
            .prompt_ids
            .len()
            .saturating_add(request.max_new_tokens)
            .max(ironmlx_lm::models::qwen3_5::MIN_KV_CACHE_CAP_FOR_GPU_PERF as usize);
        let meta = model.model_meta();
        let effective_cap =
            mtp_scheduler_effective_cap_for_cli(request_cap, meta.max_position_embeddings);
        let mut scheduler = Scheduler::<M>::new(1, effective_cap, meta)
            .context("creating MTP generation scheduler")?;
        scheduler
            .admit(request)
            .context("admitting MTP generation request")?;
        Ok(Self {
            model,
            mtp,
            scheduler,
            cfg,
            pending: VecDeque::new(),
            did_prefill: false,
            finished: false,
            detok: tokenizer.decode_stream(true),
        })
    }

    pub fn next_token(&mut self) -> Result<Option<GenerateEvent>> {
        if self.finished {
            return Ok(None);
        }
        loop {
            if let Some(ev) = self.pending.pop_front() {
                let text = self.detok.step(ev.token)?.unwrap_or_default();
                if ev.finish_reason.is_some() {
                    self.finished = true;
                }
                return Ok(Some(GenerateEvent {
                    token: ev.token,
                    text,
                    finish_reason: ev.finish_reason,
                }));
            }
            if !self.did_prefill {
                self.pending.extend(
                    self.scheduler
                        .prefill_admitted_mtp_single(self.model, self.mtp, self.cfg)?,
                );
                self.did_prefill = true;
            } else if self.scheduler.phase() == Phase::Decoding {
                self.pending
                    .extend(self.scheduler.step_mtp_single(self.model, self.mtp)?);
            } else {
                self.finished = true;
                return Ok(None);
            }
        }
    }
}

/// Prompt and output lengths of the startup warmup requests: long enough for
/// the draft policy to open windows of each width it uses, and for a head
/// that fits its drafts to the prompt to do so.
const STARTUP_WARMUP_PROMPT_TOKENS: [u32; 2] = [40, 120];
/// A prompt past one chunk, whose head runs kernels of its own over it.
const STARTUP_WARMUP_LONG_PROMPT_TOKENS: u32 = 2100;
const STARTUP_WARMUP_NEW_TOKENS: usize = 16;

/// Runs short synthetic requests, greedy and sampled, through the
/// single-request MTP pipeline before serving starts, so the Metal libraries
/// and pipelines specialized on the verification width are compiled here
/// instead of inside the first requests (about half a second when the
/// system's shader cache does not hold them). The token ids are fixed and no
/// prefix cache is involved, so serving state is unchanged.
pub fn run_mtp_startup_warmup<M>(
    model: &M,
    mtp: &M::MtpHead,
    tokenizer: &Tokenizer,
    draft_tokens: usize,
    prefill_chunk_size: usize,
    max_requests: usize,
) -> Result<()>
where
    M: MtpSpeculativeModel + DenseVlMethods,
{
    let started = std::time::Instant::now();
    let samplers = [
        ironmlx_core::sampler::Sampler::greedy(),
        ironmlx_core::sampler::Sampler::greedy()
            .with_temperature(1.0)
            .with_top_k(20)
            .with_top_p(0.95),
    ];
    let requests = STARTUP_WARMUP_PROMPT_TOKENS
        .into_iter()
        .flat_map(|length| samplers.map(|sampler| (length, sampler)))
        .chain([(STARTUP_WARMUP_LONG_PROMPT_TOKENS, samplers[0])]);
    for (salt, (length, sampler)) in requests.enumerate() {
        let request = GenerateRequest {
            priority: Default::default(),
            prompt_ids: (0..length)
                .map(|i| 1000 + (i * 7919 + salt as u32 * 104_729) % 50_000)
                .collect(),
            max_new_tokens: STARTUP_WARMUP_NEW_TOKENS,
            sampler,
            stop_token_ids: Vec::new(),
            prefill_chunk_size,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: ironmlx_lm::core::model_input::IMAGE_TOKEN_ID,
            constraint: None,
        };
        let cfg = MtpSpeculativeConfig::new(draft_tokens, sampler)?;
        let mut stream = MtpSchedulerGenerationStream::new(model, mtp, tokenizer, request, cfg)
            .context("MTP startup warmup")?;
        while let Some(event) = stream.next_token()? {
            if event.finish_reason.is_some() {
                break;
            }
        }
    }
    let policy = QwenMtpDraftPolicyState::new(draft_tokens)
        .with_parallel_verifier(model.mtp_shared_window_rows() > 0);
    model.prewarm_mtp_windows_on(
        mtp,
        max_requests,
        policy.current_budget() + 1,
        mlx::StreamOrDevice::default(),
    )?;
    tracing::info!(
        elapsed_ms = started.elapsed().as_millis() as u64,
        "MTP startup warmup finished"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mtp_scheduler_effective_cap_for_cli_leaves_soft_limit_headroom() {
        let cap = mtp_scheduler_effective_cap_for_cli(365, 1_000);
        assert_eq!(cap, 430);
        assert!(
            ((cap as f64) * crate::core::memory_budget::SOFT_LIMIT_FRAC) >= 365.0,
            "cap={cap} should leave enough soft-limit budget for request"
        );

        let min_cap = mtp_scheduler_effective_cap_for_cli(1, 1_000);
        assert_eq!(min_cap, 302);

        let clamped = mtp_scheduler_effective_cap_for_cli(900, 1_000);
        assert_eq!(clamped, 1_000);
    }
}
