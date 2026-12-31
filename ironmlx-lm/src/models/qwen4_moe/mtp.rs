//! Qwen4's embedded MTP decoder consumes the target's unmixed HC streams.
use super::{
    attention::{DraftContext, DraftContextAccess, QsaAttention, QsaState},
    draft_alignment::DraftAlignment,
    hyper::HyperConnection,
    math::{grouped_residual_rms_on, GroupedRms},
    model::row_lengths,
    qwen4_m5_draft::ContextVocabulary,
    text_model::Qwen4TextModel,
};
use crate::core::{
    cache::{layer::LayerCache, MtpCache},
    speculative_model::{MtpSharedWindow, MtpSpeculativeModel},
    Loader, Model,
};
use crate::models::flash_core::prefix::{
    qsa_durable_tensors, qsa_from_durable, validate_qsa_durable, MTP_QSA_STATE_FORMAT,
};
use crate::models::qwen3_5_moe::SparseMoeBlock;
use crate::nn::{Linear, MtpStepOutput};
use anyhow::{ensure, Context, Result};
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
    target_head: Option<super::qwen4_m5_head::GreedyHead>,
    /// Draft candidate rows; present exactly when `target_head` is.
    draft_base: Option<super::qwen4_m5_draft::DraftBase>,
    embedding_norm: GroupedRms,
    hidden_norm: GroupedRms,
    embedding_projection: Linear,
    hidden_projection: Linear,
    attention: QsaAttention,
    attention_hc: HyperConnection,
    moe: DraftExperts,
    moe_hc: HyperConnection,
    mixer: HyperConnection,
}

enum DraftExperts {
    Ordinary(Box<SparseMoeBlock>),
    Dedicated(Box<super::qwen4_m5::Experts>),
}
impl Qwen4TextModel {
    /// Most rows of a verification window of one pass.
    pub(super) fn verify_window_rows(&self) -> i32 {
        if self.qwen4_m5.window() {
            crate::nn::m5_window::ROWS
        } else {
            4
        }
    }

    /// Two passes over windows of `widths` tokens from `start` on, one for
    /// each cache: the second replays the token the first kept. The caches
    /// end as they were.
    fn prewarm_mtp_pass_on(
        &self,
        mtp: &Qwen4Mtp,
        caches: &mut [Vec<LayerCache>],
        widths: &[usize],
        start: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        let snapshots = |caches: &[Vec<LayerCache>]| -> Vec<Vec<_>> {
            caches
                .iter()
                .map(|cache| cache.iter().map(LayerCache::snapshot).collect())
                .collect()
        };
        let _verify = crate::nn::verify_qmm_scope();
        let prefixes = snapshots(caches);
        for start in [start, start + 1] {
            let bases = snapshots(caches);
            let inputs = widths
                .iter()
                .map(|&width| prewarm_input(start, width as i32))
                .collect::<Result<Vec<_>>>()?;
            for cache in caches.iter_mut() {
                self.begin_mtp_accepted_prefix_capture(cache)?;
            }
            let hidden = if let ([cache], [(ids, positions)]) = (&mut *caches, &inputs[..]) {
                self.forward_text_hidden(ids, positions, None, None, Some(cache), target)?
            } else {
                let mut windows: Vec<_> = caches
                    .iter_mut()
                    .zip(&inputs)
                    .map(|(cache, (ids, _))| MtpSharedWindow { ids, start, cache })
                    .collect();
                let hidden = self.forward_mtp_shared_windows_on(&mut windows, target)?;
                mlx::ops::shape::concatenate_on(&hidden.iter().collect::<Vec<_>>(), 1, target)?
            };
            let mut picks = vec![self.project_mtp_verify_hidden_on(&hidden, target)?];
            picks.extend(self.mtp_verified_argmax_on(mtp, &hidden, target)?);
            mlx::transforms::eval(&picks.iter().collect::<Vec<_>>())?;
            for (cache, base) in caches.iter_mut().zip(&bases) {
                self.restore_prefix_rows_on(cache, base, &[1], target)?;
            }
        }
        // The replay on its own, as a request that leaves runs it.
        let kept: Vec<&Array> = caches
            .iter()
            .flatten()
            .flat_map(LayerCache::diagnostic_buffers)
            .collect();
        mlx::transforms::eval(&kept)?;
        for (cache, prefix) in caches.iter_mut().zip(&prefixes) {
            for (layer, prefix) in cache.iter_mut().zip(prefix) {
                layer.restore(prefix)?;
            }
        }
        Ok(())
    }

    /// Most rows of a pass that several requests' windows share. The window
    /// kernels take eight-bit codes in passes of at most 16.
    fn verify_pass_rows(&self) -> i32 {
        if self.shared_windows_ready() {
            16
        } else {
            self.verify_window_rows()
        }
    }

    fn mtp_input_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        token_ids: &Array,
        batch: i32,
        seq: i32,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let cfg = &self.config;
        let width = cfg.hc_count * cfg.hidden_size;
        let norm = if self.qwen4_m5.is_enabled() && batch == 1 && seq <= 4 {
            super::math::vector_grouped_rms_on
        } else {
            grouped_residual_rms_on
        };
        let embedded = self.embed_on(token_ids, target)?;
        let embedded = norm(&embedded, &mtp.embedding_norm, target)?;
        let embedded = mtp
            .embedding_projection
            .forward_on(&embedded, target)?
            .reshape_on([batch, seq, 1, cfg.hidden_size], target)?;
        let streams = norm(hidden, &mtp.hidden_norm, target)?
            .reshape_on([batch, seq, cfg.hc_count, cfg.hidden_size], target)?;
        let streams = mtp.hidden_projection.forward_on(&streams, target)?;
        let fused = mlx::ops::binary::add_on(&streams, &embedded, target)?
            .reshape_on([batch, seq, width], target)?;
        Ok(fused)
    }
}

/// Version of the MTP prefix state [`Qwen4TextModel`] saves: one QSA row in
/// the shared durable layout, then the draft context it was primed with.
const MTP_PREFIX_STATE_VERSION: i32 = 1;
/// Alignment samples a draft context keeps at most (see `DraftAlignment`).
const MTP_ALIGNMENT_ROWS: i32 = 1024;

impl Qwen4TextModel {
    /// MTP positions primed after `main_len` prompt positions. The M5 prime
    /// skips the first position, which has no preceding target hidden state.
    fn mtp_prefix_len(&self, main_len: i32) -> i32 {
        main_len - i32::from(self.qwen4_m5.is_enabled())
    }
}

/// `rows` tokens for a prewarm pass and their positions from `start` on.
fn prewarm_input(start: i32, rows: i32) -> Result<(Array, Array)> {
    let ids = vec![1000u32; rows as usize];
    let positions: Vec<i32> = (0..3).flat_map(|_| start..start + rows).collect();
    Ok((
        Array::try_from((ids.as_slice(), [1, rows]))?,
        Array::try_from((positions.as_slice(), [3, 1, rows]))?,
    ))
}

impl MtpSpeculativeModel for Qwen4TextModel {
    type MtpHead = Qwen4Mtp;
    const MTP_ADMISSION_BATCH_LIMIT: Option<usize> = Some(4);
    const MTP_JOIN_DECODE_STEPS: Option<usize> = Some(16);

    /// Without the M5 path one chunk can take tens of seconds, so a joining
    /// prompt is read in chunks of the decode cadence instead.
    fn mtp_join_decode_steps(&self) -> Option<usize> {
        self.qwen4_m5
            .is_enabled()
            .then_some(Self::MTP_JOIN_DECODE_STEPS)
            .flatten()
    }

    fn mtp_prefix_state_format(&self, _mtp: &Qwen4Mtp, cache: &MtpCache) -> Option<String> {
        cache.qsa_rows().ok()?;
        // The two arithmetic paths prime different positions.
        let path = if self.qwen4_m5.is_enabled() {
            "m5"
        } else {
            "ordinary"
        };
        Some(format!("qwen4-{MTP_QSA_STATE_FORMAT}:{path}"))
    }

    fn mtp_prefix_state_for_row(
        &self,
        mtp: &Qwen4Mtp,
        cache: &MtpCache,
        row: usize,
        main_len: i32,
    ) -> Result<Vec<Array>> {
        let mut state = cache
            .qsa_rows()?
            .get(row)
            .context("Qwen4 MTP cache row missing")?
            .clone();
        let len = state.offset;
        ensure!(
            len > 0 && len == self.mtp_prefix_len(main_len),
            "Qwen4 MTP row holds {len} positions after {main_len} prompt positions"
        );
        ensure!(
            state.raw_base == 0,
            "Qwen4 MTP row dropped raw index keys its durable layout has no place for"
        );
        let (mut tensors, blocks) = qsa_durable_tensors(&state, mtp.attention.config())?;
        let context = state.draft_context();
        let ids = context.vocabulary.ids();
        let samples = context.alignment.samples().cloned();
        let meta = [
            MTP_PREFIX_STATE_VERSION,
            i32::from(context.origin_consumed),
            len,
            blocks,
            i32::try_from(ids.len())?,
            i32::from(samples.is_some()),
        ];
        tensors.insert(0, Array::try_from((meta.as_slice(), [6]))?);
        let vocabulary = if ids.is_empty() { vec![0] } else { ids };
        tensors.push(Array::try_from((
            vocabulary.as_slice(),
            [i32::try_from(vocabulary.len())?],
        ))?);
        if let Some((draft, main)) = samples {
            tensors.extend([draft, main]);
        }
        Ok(tensors)
    }

    fn restore_mtp_prefix_state_for_row(
        &self,
        mtp: &Qwen4Mtp,
        cache: &mut MtpCache,
        row: usize,
        state: &[Array],
        main_len: i32,
    ) -> Result<()> {
        ensure!(
            matches!(state.len(), 7 | 9)
                && state[0].dtype() == Dtype::Int32
                && state[0].shape().as_slice() == [6],
            "Qwen4 MTP prefix state layout mismatch"
        );
        let meta = state[0].to_vec::<i32>()?;
        let [version, origin, len, blocks, vocabulary, sampled] = meta[..] else {
            anyhow::bail!("Qwen4 MTP prefix metadata mismatch");
        };
        ensure!(
            version == MTP_PREFIX_STATE_VERSION
                && (0..=1).contains(&origin)
                && len > 0
                && len == self.mtp_prefix_len(main_len)
                && (0..=1).contains(&sampled)
                && state.len() == 7 + 2 * sampled as usize
                && (0..=16_384).contains(&vocabulary),
            "Qwen4 MTP prefix metadata mismatch"
        );
        let packed = cache
            .qsa_rows()?
            .get(row)
            .context("Qwen4 MTP cache row missing")?
            .packed_kv();
        validate_qsa_durable(&state[1..6], mtp.attention.config(), len, blocks, 0, packed)?;
        ensure!(
            state[6].dtype() == Dtype::Uint32 && state[6].shape().as_slice() == [vocabulary.max(1)],
            "Qwen4 MTP prefix vocabulary layout mismatch"
        );
        let samples = if sampled == 1 {
            let width = self.mtp_hidden_size(mtp);
            let shape = state[7].shape();
            let rows = shape.as_slice().first().copied().unwrap_or_default();
            ensure!(
                shape.as_slice() == [rows, width]
                    && (1..=MTP_ALIGNMENT_ROWS).contains(&rows)
                    && state[8].shape() == shape
                    && state[8].dtype() == state[7].dtype(),
                "Qwen4 MTP prefix alignment layout mismatch"
            );
            Some((state[7].clone(), state[8].clone()))
        } else {
            None
        };
        let ids = if vocabulary == 0 {
            Vec::new()
        } else {
            state[6].to_vec::<u32>()?
        };
        let rows = cache.qsa_rows_mut()?;
        let template = rows.get(row).context("Qwen4 MTP cache row missing")?;
        ensure!(
            len <= template.cap,
            "Qwen4 MTP prefix exceeds the row capacity"
        );
        let mut restored = qsa_from_durable(template, &state[1..6], len, blocks, 0, 0)?;
        *restored.draft_context() = DraftContext {
            origin_consumed: origin == 1,
            vocabulary: ContextVocabulary::from_ids(ids),
            alignment: DraftAlignment::from_samples(samples),
        };
        rows[row] = restored;
        Ok(())
    }

    fn supports_rowwise_mtp_sampling(&self) -> bool {
        !self.native_paged_batching_enabled()
    }

    fn mtp_shared_window_rows(&self) -> usize {
        if self.use_mtp_hidden() && self.shared_windows_ready() {
            self.verify_pass_rows() as usize
        } else {
            0
        }
    }

    fn forward_mtp_shared_windows_on(
        &self,
        windows: &mut [MtpSharedWindow<'_>],
        target: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        let chain: Vec<i32> = (-1..super::window_tree::MAX_ROWS as i32 - 1).collect();
        let mut lanes = Vec::with_capacity(windows.len());
        let mut ends = Vec::with_capacity(windows.len());
        let mut end = 0;
        for window in windows.iter_mut() {
            let rows = window.ids.size();
            ensure!(
                (2..=chain.len()).contains(&rows),
                "a shared Qwen4 MTP window takes 2 to {} tokens, got {rows}",
                chain.len()
            );
            end += rows as i32;
            ends.push(end);
            lanes.push(crate::models::dflash2::DFlash2WindowLane {
                started: None,
                ids: window.ids.clone(),
                parents: &chain[..rows],
                start: window.start,
                cache: &mut *window.cache,
            });
        }
        let hidden = self
            .forward_shared_window_on(&mut lanes, &[], target)?
            .hidden;
        drop(lanes);
        for window in windows.iter_mut() {
            let rows = window.ids.size();
            for layer in window.cache.iter_mut() {
                if let LayerCache::Flash(layer) = layer {
                    layer.append_window(rows, self.config.indexer_compress_ratio, target)?;
                }
            }
        }
        let width = self.scheduler_hidden_width();
        let mut first = 0;
        ends.into_iter()
            .map(|end| {
                let own = hidden.slice_on([0, first, 0], [1, end, width], target)?;
                first = end;
                Ok(own)
            })
            .collect()
    }

    /// Each width a request's own window has, on a history whose window lies
    /// across a run of 64 positions and on one that selects pages, and each
    /// row count of a pass that several share; then prompts by length, and
    /// longer histories.
    fn prewarm_mtp_windows_on(
        &self,
        mtp: &Qwen4Mtp,
        requests: usize,
        widest: usize,
        target: StreamOrDevice,
    ) -> Result<()> {
        if self.mtp_shared_window_rows() == 0 || widest < 2 {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let prefill = |context: i32| -> Result<Vec<LayerCache>> {
            let mut cache = self.make_cache(1, 4096, Dtype::Bfloat16)?;
            let (ids, positions) = prewarm_input(0, context)?;
            self.forward_text_hidden(&ids, &positions, None, None, Some(&mut cache), target)?
                .eval()?;
            Ok(cache)
        };
        for length in super::dflash2::PREWARM_PROMPT_LENGTHS {
            prefill(length)?;
        }
        let history = self.prewarm_history_on(target)?;
        mlx::transforms::eval(&history.iter().collect::<Vec<_>>())?;
        for context in [63, 2064] {
            let mut cache = [prefill(context)?];
            for width in 2..=widest {
                self.prewarm_mtp_pass_on(mtp, &mut cache, &[width], context, target)?;
            }
        }
        let requests = requests.min(self.mtp_shared_window_rows() / widest);
        if requests > 1 {
            let prefill = |context| {
                (0..requests)
                    .map(|_| prefill(context))
                    .collect::<Result<Vec<_>>>()
            };
            // Requests attend on their own, with the kernels of their own
            // windows, so one context is enough for the row counts.
            let mut caches = prefill(16)?;
            for total in 4..=requests * widest {
                let count = total.div_ceil(widest).max(2);
                // Windows of two rows never add up to an odd pass.
                if total < 2 * count {
                    continue;
                }
                let widths: Vec<_> = (0..count).map(|at| (total + at) / count).collect();
                self.prewarm_mtp_pass_on(mtp, &mut caches[..count], &widths, 16, target)?;
            }
            // Windows across a run of 64 positions take kernels of their
            // own, one set for each number of requests.
            let mut caches = prefill(63)?;
            for count in 2..=requests {
                let widths = vec![2; count];
                self.prewarm_mtp_pass_on(mtp, &mut caches[..count], &widths, 63, target)?;
            }
        }
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Qwen4 MTP windows prewarmed"
        );
        Ok(())
    }

    fn has_parallel_mtp_verifier(&self) -> bool {
        self.qwen4_m5.is_enabled() && self.layer_major_verify
    }

    /// Layer-major verification records every row's recurrent state after
    /// each verified token, so a window that rejects drafts keeps its
    /// accepted prefix instead of replaying it.
    fn supports_mtp_accepted_prefix_restore(&self) -> bool {
        self.has_parallel_mtp_verifier()
    }

    /// Requests verify in one pass only the windows they open together.
    fn mtp_windows_in_lockstep(&self) -> bool {
        self.has_parallel_mtp_verifier()
    }

    fn begin_mtp_accepted_prefix_capture(&self, cache: &mut [LayerCache]) -> Result<()> {
        for layer in cache {
            layer.begin_speculative_prefix_capture()?;
        }
        Ok(())
    }

    fn restore_mtp_accepted_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_lens: &[usize],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.restore_prefix_rows_on(cache, snapshots, accepted_lens, target)
    }

    fn try_restore_mtp_single_prefix_on(
        &self,
        cache: &mut [LayerCache],
        base: &[crate::core::cache::layer::LayerCacheSnapshot],
        accepted_len: usize,
        target: StreamOrDevice,
    ) -> Result<bool> {
        if !self.qwen4_m5.is_enabled() {
            return Ok(false);
        }
        self.restore_prefix_rows_on(cache, base, &[accepted_len], target)?;
        Ok(true)
    }

    fn load_mtp_head(&self, loader: &Loader) -> Result<Self::MtpHead> {
        let cfg = &self.config;
        let target_head = if self.qwen4_m5.mtp_tables_enabled() {
            super::qwen4_m5_head::GreedyHead::new(&self.head, self.qwen4_m5.window())?
        } else {
            None
        };
        let draft_base = target_head
            .is_some()
            .then(|| super::qwen4_m5_draft::DraftBase::new(&self.head, StreamOrDevice::default()))
            .transpose()?;
        let head = Qwen4Mtp {
            target_head,
            draft_base,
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
                self.qwen4_m5,
            )?,
            attention_hc: HyperConnection::from_weights(
                loader,
                "mtp.layers.0.attn_hyper_connection",
                cfg,
                true,
                self.qwen4_m5,
            )?,
            moe: {
                let block = SparseMoeBlock::from_loader_flash(
                    loader,
                    "mtp.layers.0.mlp",
                    cfg.num_experts_per_tok,
                    cfg.norm_topk_prob,
                )?;
                if self.qwen4_m5.is_enabled() {
                    DraftExperts::Dedicated(Box::new(super::qwen4_m5::Experts::new(
                        block,
                        Default::default(),
                    )?))
                } else {
                    DraftExperts::Ordinary(Box::new(block))
                }
            },
            moe_hc: HyperConnection::from_weights(
                loader,
                "mtp.layers.0.mlp_hyper_connection",
                cfg,
                true,
                self.qwen4_m5,
            )?,
            mixer: HyperConnection::from_weights(
                loader,
                "mtp.hyper_connection_mixer",
                cfg,
                false,
                self.qwen4_m5,
            )?,
        };
        self.mtp_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(head)
    }

    fn try_prime_mtp_cache_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        tokens: &Array,
        positions: &Array,
        cache: &mut MtpCache,
        target: StreamOrDevice,
    ) -> Result<bool> {
        if !self.qwen4_m5.is_enabled() {
            return Ok(false);
        }
        let shape = hidden.shape();
        let &[1, seq, width] = shape.as_slice() else {
            return Ok(false);
        };
        let rows = cache.qsa_rows_mut()?;
        if rows.len() != 1
            || width != self.mtp_hidden_size(mtp)
            || seq <= 0
            || tokens.shape().as_slice() != [1, seq]
            || positions.shape().as_slice() != [3, 1, seq]
        {
            return Ok(false);
        }
        // The first prompt token has no preceding target hidden state. On a
        // one-token prefill remember the skip until the next chunk arrives.
        let first = rows[0].offset == 0 && !rows[0].draft_context().origin_consumed;
        rows[0].draft_context().origin_consumed = true;
        if first && seq == 1 {
            return Ok(true);
        }
        let crop = if first {
            Some((
                hidden.slice_on([0, 1, 0], [1, seq, width], target)?,
                tokens.slice_on([0, 1], [1, seq], target)?,
                positions.slice_on([0, 0, 1], [3, 1, seq], target)?,
            ))
        } else {
            None
        };
        let (hidden, tokens, positions) = crop
            .as_ref()
            .map(|(h, t, p)| (h, t, p))
            .unwrap_or((hidden, tokens, positions));
        let seq = seq - i32::from(first);
        // Prompt and accepted tokens both join the draft candidates, so words
        // first produced during generation can be drafted afterwards.
        if let Some(base) = &mtp.draft_base {
            rows[0].draft_context().vocabulary.record(base, tokens)?;
        }
        if mtp.target_head.is_some()
            && seq >= 64
            && (rows[0].offset == 0 || (rows[0].offset + 1) % 2048 == 0)
        {
            let states = self.mtp_forward_hidden_on(
                mtp,
                hidden,
                tokens,
                positions,
                None,
                Some(cache),
                target,
            )?;
            cache.qsa_rows_mut()?[0]
                .draft_context()
                .alignment
                .record(&states, hidden, target)?;
            return Ok(true);
        }
        let mut row = rows[0].clone();
        let input = self.mtp_input_on(mtp, hidden, tokens, 1, seq, target)?;
        let branch = mtp.attention_hc.branch_on(&input, target)?;
        let _ =
            mtp.attention
                .forward_positions_on(&branch.input, &mut row, Some(positions), target)?;
        row.eval_resident(seq <= 4)?;
        rows[0] = row;
        Ok(true)
    }

    fn mtp_verified_argmax_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        t: StreamOrDevice,
    ) -> Result<Option<Array>> {
        let Some(head) = &mtp.target_head else {
            return Ok(None);
        };
        let rows = 2..=self.verify_pass_rows();
        if !matches!(hidden.shape().as_slice(), [1, s, 8192] if rows.contains(s))
            || hidden.dtype() != Dtype::Bfloat16
        {
            return Ok(None);
        }
        let _window = self.qwen4_m5.window_scope();
        let _shared = crate::nn::product_stable_qmm::shared_scope();
        let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
        let mixed = self.mixer.final_mix_on(hidden, t)?;
        Ok(Some(head.argmax_on(&self.head, &mixed, t)?))
    }

    fn mtp_greedy_proposal_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        token: &Array,
        positions: &Array,
        cache: &mut MtpCache,
        target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        let Some(base) = &mtp.draft_base else {
            return Ok(None);
        };
        let states =
            self.mtp_forward_hidden_on(mtp, hidden, token, positions, None, Some(cache), target)?;
        let mixed = mtp.mixer.final_mix_on(&states, target)?;
        let row = &mut cache.qsa_rows_mut()?[0];
        // The committed token arrives from the host; a token drafted in this
        // window is still on the device and is not read back.
        if token.is_available() {
            row.draft_context().vocabulary.record(base, token)?;
        }
        let next = row
            .draft_context()
            .vocabulary
            .propose(base, &self.head, &mixed, target)?;
        Ok(Some((
            row.draft_context().alignment.apply(&states, target)?,
            next,
        )))
    }

    fn mtp_startup_warmup(&self) -> bool {
        // The M5 decode kernels are compiled per window width.
        self.qwen4_m5.is_enabled()
    }

    fn mtp_sampled_proposal_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        token: &Array,
        positions: &Array,
        cache: &mut MtpCache,
        sampling: crate::core::speculative_model::DraftSampling,
        uniforms: &Array,
        uniform: usize,
        target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        let Some(base) = &mtp.draft_base else {
            return Ok(None);
        };
        let states =
            self.mtp_forward_hidden_on(mtp, hidden, token, positions, None, Some(cache), target)?;
        let mixed = mtp.mixer.final_mix_on(&states, target)?;
        let row = &mut cache.qsa_rows_mut()?[0];
        // As in the greedy proposal: only a committed token is on the host.
        if token.is_available() {
            row.draft_context().vocabulary.record(base, token)?;
        }
        let next = row.draft_context().vocabulary.propose_sampled(
            base,
            &self.head,
            &mixed,
            sampling,
            (uniforms, uniform),
            target,
        )?;
        Ok(Some((
            row.draft_context().alignment.apply(&states, target)?,
            next,
        )))
    }

    fn mtp_candidate_scores_on(
        &self,
        mtp: &Qwen4Mtp,
        hidden: &Array,
        token: &Array,
        positions: &Array,
        cache: &mut MtpCache,
        target: StreamOrDevice,
    ) -> Result<Option<crate::core::speculative_model::MtpCandidateScores>> {
        let Some(base) = &mtp.draft_base else {
            return Ok(None);
        };
        let states =
            self.mtp_forward_hidden_on(mtp, hidden, token, positions, None, Some(cache), target)?;
        let mixed = mtp.mixer.final_mix_on(&states, target)?;
        let row = &mut cache.qsa_rows_mut()?[0];
        if token.is_available() {
            row.draft_context().vocabulary.record(base, token)?;
        }
        let vocabulary = &mut row.draft_context().vocabulary;
        let (scores, _) = vocabulary.scores(base, &self.head, &mixed, target)?;
        let ids = vocabulary.host_ids(base);
        // Read in the scores' own type: a cast would be one more dispatch.
        let scores: Vec<f32> = match scores.dtype() {
            Dtype::Bfloat16 => scores
                .to_vec::<half::bf16>()?
                .into_iter()
                .map(f32::from)
                .collect(),
            Dtype::Float32 => scores.to_vec()?,
            _ => scores.astype_on(Dtype::Float32, target)?.to_vec()?,
        };
        ensure!(
            scores.len() == ids.len(),
            "Qwen4 draft scored {} candidates for {} ids",
            scores.len(),
            ids.len()
        );
        Ok(Some(crate::core::speculative_model::MtpCandidateScores {
            hidden: row.draft_context().alignment.apply(&states, target)?,
            scores,
            ids,
        }))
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
        if self.qwen4_m5.is_enabled() && batch == 1 && (2..=self.verify_pass_rows()).contains(&seq)
        {
            let _window = self.qwen4_m5.window_scope();
            let _shared = crate::nn::product_stable_qmm::shared_scope();
            let _stable = crate::nn::product_stable_qmm::q1_batch_scope();
            return self.project_on(hidden, target);
        }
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
        let fused = self.mtp_input_on(mtp, hidden, token_ids, batch, seq, target)?;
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
                let branch = mtp.moe_hc.after_branch_on(&branch, &attended, target)?;
                let output = {
                    let _m5 = self.qwen4_m5.expert_scope();
                    match &mtp.moe {
                        DraftExperts::Ordinary(m) => {
                            branch.combine_on(&m.forward_on(&branch.input, target, 0)?, target)?
                        }
                        DraftExperts::Dedicated(m) => m.forward_branch_on(&branch, target, 0)?,
                    }
                };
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
            if self.qwen4_m5.is_enabled() && seq == 1 {
                mlx::transforms::async_eval(&[&result])?;
            } else {
                result.eval()?;
            }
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
