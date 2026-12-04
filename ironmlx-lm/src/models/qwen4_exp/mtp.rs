//! Qwen4's embedded MTP decoder consumes the target's unmixed HC streams.
use super::{
    attention::{QsaAttention, QsaState},
    hyper::HyperConnection,
    math::{grouped_residual_rms_on, GroupedRms},
    model::row_lengths,
    text_model::FlashTextModel,
};
use crate::core::{cache::MtpCache, speculative_model::MtpSpeculativeModel, Loader, Model};
use crate::models::qwen3_5_moe::SparseMoeBlock;
use crate::nn::{Linear, MtpStepOutput};
use anyhow::{ensure, Result};
use mlx::{Array, Dtype, StreamOrDevice};

/// Bytes retained when the embedded draft is enabled. The checkpoint index
/// must actually contain the head even if config declares an MTP layer.
pub fn embedded_weight_bytes(path: &std::path::Path) -> Result<u64> {
    let files = crate::core::tensor_file::ModelTensorFiles::open(path)?;
    ensure!(
        files.info("mtp.fc_hidden.weight").is_some()
            && files
                .info("mtp.layers.0.self_attn.indexer.index_qk_proj.weight")
                .is_some(),
        "Qwen4 snapshot is missing its embedded MTP head"
    );
    let bytes = files
        .tensors()
        .filter(|(name, _)| name.starts_with("mtp."))
        .try_fold(0u64, |sum, (_, info)| {
            sum.checked_add(info.bytes())
                .ok_or_else(|| anyhow::anyhow!("Qwen4 MTP size overflow"))
        })?;
    Ok(bytes)
}

pub struct Qwen4Mtp {
    embedding_norm: GroupedRms,
    hidden_norm: GroupedRms,
    embedding_projection: Linear,
    hidden_projection: Linear,
    attention: QsaAttention,
    attention_hc: HyperConnection,
    moe: SparseMoeBlock,
    moe_hc: HyperConnection,
    mixer: HyperConnection,
}

impl MtpSpeculativeModel for FlashTextModel {
    type MtpHead = Qwen4Mtp;
    const MTP_ADMISSION_BATCH_LIMIT: Option<usize> = Some(4);

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead> {
        ensure!(
            self.config.model_type == "qwen4_moe_text",
            "embedded MTP requires Qwen4 MoE"
        );
        let cfg = &self.config;
        let head = Qwen4Mtp {
            embedding_norm: GroupedRms::new(
                loader.tensor("mtp.pre_fc_norm_embedding.weight")?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
            hidden_norm: GroupedRms::new(
                loader.tensor("mtp.pre_fc_norm_hidden.weight")?,
                cfg.hc_count * cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
            embedding_projection: Linear::from_loader(loader, "mtp.fc_embedding")?,
            hidden_projection: Linear::from_loader(loader, "mtp.fc_hidden")?,
            attention: QsaAttention::from_weights(
                loader,
                "mtp.layers.0.self_attn",
                cfg,
                self.qsa_scratch_bytes,
            )?,
            attention_hc: HyperConnection::from_weights(
                loader,
                "mtp.layers.0.attn_hyper_connection",
                cfg,
                true,
            )?,
            moe: SparseMoeBlock::from_loader_flash(
                loader,
                "mtp.layers.0.mlp",
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            )?,
            moe_hc: HyperConnection::from_weights(
                loader,
                "mtp.layers.0.mlp_hyper_connection",
                cfg,
                true,
            )?,
            mixer: HyperConnection::from_weights(loader, "mtp.hyper_connection_mixer", cfg, false)?,
        };
        self.mtp_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(head)
    }

    fn make_mtp_cache(
        &self,
        _mtp: &Qwen4Mtp,
        batch: i32,
        cap: i32,
        dtype: Dtype,
    ) -> Result<MtpCache> {
        MtpCache::new_qsa(batch, cap, dtype)
    }

    fn mtp_hidden_size(&self, _mtp: &Qwen4Mtp) -> i32 {
        self.config.hidden_size * self.config.hc_count
    }

    fn mtp_hidden_dtype(&self, _mtp: &Qwen4Mtp) -> Dtype {
        Dtype::Bfloat16
    }

    fn project_mtp_verify_hidden_on(
        &self,
        hidden: &Array,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let shape = hidden.shape();
        let [batch, seq, width] = *shape.as_slice() else {
            anyhow::bail!("Qwen4 MTP verify states must be [B,S,HC*H]");
        };
        ensure!(
            batch > 0 && seq > 0 && width == self.scheduler_hidden_width(),
            "Qwen4 MTP verify projection shape mismatch"
        );
        let mut logits = Vec::with_capacity(seq as usize);
        for position in 0..seq {
            let token = hidden.slice(&[0, position, 0][..], &[batch, position + 1, width][..])?;
            logits.push(self.project_hidden_on(&token, target)?);
        }
        let refs = logits.iter().collect::<Vec<_>>();
        Ok(mlx::ops::shape::concatenate_on(&refs, 1, target)?)
    }

    fn mtp_forward_hidden_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        token_ids: &Array,
        positions: &Array,
        mask: Option<&Array>,
        cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Array> {
        let target = target.into();
        let shape = hidden.shape();
        let dims = shape.as_slice();
        let [batch, seq, width] = *dims else {
            anyhow::bail!("Qwen4 MTP hidden states must be [B,S,HC*H]")
        };
        let cfg = &self.config;
        ensure!(
            batch > 0
                && seq > 0
                && width == self.mtp_hidden_size(mtp)
                && token_ids.shape().as_slice() == [batch, seq]
                && positions.shape().as_slice() == [3, batch, seq],
            "Qwen4 MTP inputs disagree"
        );
        let mut fresh;
        let rows = if let Some(cache) = cache {
            cache.qsa_rows_mut()?
        } else {
            fresh = (0..batch)
                .map(|_| QsaState::new(seq))
                .collect::<Result<Vec<_>>>()?;
            &mut fresh
        };
        ensure!(
            rows.len() == batch as usize,
            "Qwen4 MTP cache batch mismatch"
        );
        let lengths = row_lengths(batch as usize, seq, None, mask)?;
        let embedded = self.embed_on(token_ids, target)?;
        let embedded = grouped_residual_rms_on(&embedded, &mtp.embedding_norm, target)?;
        let embedded = mtp
            .embedding_projection
            .forward_on(&embedded, target)?
            .reshape_on([batch, seq, 1, cfg.hidden_size], target)?;
        let streams = grouped_residual_rms_on(hidden, &mtp.hidden_norm, target)?
            .reshape_on([batch, seq, cfg.hc_count, cfg.hidden_size], target)?;
        let streams = mtp.hidden_projection.forward_on(&streams, target)?;
        let fused = mlx::ops::binary::add_on(&streams, &embedded, target)?
            .reshape_on([batch, seq, width], target)?;
        let original = rows.to_vec();
        let result = (|| {
            let mut outputs = Vec::with_capacity(rows.len());
            for (row, (&length, state)) in lengths.iter().zip(rows.iter_mut()).enumerate() {
                let row = row as i32;
                if length == 0 {
                    outputs.push(Array::zeros([1, seq, width], Dtype::Bfloat16)?);
                    continue;
                }
                let input = fused.slice(&[row, 0, 0][..], &[row + 1, length, width][..])?;
                let pos = positions.slice(&[0, row, 0][..], &[3, row + 1, length][..])?;
                let branch = mtp.attention_hc.branch_on(&input, target)?;
                let attended =
                    mtp.attention
                        .forward_positions_on(&branch.input, state, Some(&pos), target)?;
                let hidden = branch.combine_on(&attended, target)?;
                let branch = mtp.moe_hc.branch_on(&hidden, target)?;
                let expert = mtp.moe.forward_on(&branch.input, target, 0)?;
                let output = branch.combine_on(&expert, target)?;
                let output = if length == seq {
                    output
                } else {
                    let padding = Array::zeros([1, seq - length, width], output.dtype())?;
                    mlx::ops::shape::concatenate_on(&[&output, &padding], 1, target)?
                };
                outputs.push(output);
            }
            let refs = outputs.iter().collect::<Vec<_>>();
            let result = mlx::ops::shape::concatenate_on(&refs, 0, target)?;
            result.eval()?;
            Ok(result)
        })();
        if result.is_err() {
            rows.clone_from_slice(&original);
        }
        result
    }

    fn mtp_forward_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        tokens: &Array,
        positions: &Array,
        mask: Option<&Array>,
        cache: Option<&mut MtpCache>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<MtpStepOutput> {
        let target = target.into();
        let hidden_states =
            self.mtp_forward_hidden_on(mtp, hidden, tokens, positions, mask, cache, target)?;
        let mixed = mtp.mixer.final_mix_on(&hidden_states, target)?;
        let logits = self.project_on(&mixed, target)?;
        Ok(MtpStepOutput {
            hidden_states,
            logits,
        })
    }
}
