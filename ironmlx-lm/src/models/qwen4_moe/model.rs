//! Scheduler adapter using independent request rows. Verification starts from
//! an exact Q=1 chain; capability/performance routing is qualified separately.
use super::{
    cache::FlashLayerCache,
    text_model::{FlashCache, LayerSnapshot, LayerState, Qwen4TextModel},
    window_tree,
};
use crate::core::{
    cache::layer::{LayerCache, LayerCacheSnapshot},
    model::ModelMeta,
    Model,
};
use crate::models::dflash2::{DFlash2TargetForwardMode, DFlash2TargetOutput};
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, StreamOrDevice};
use std::sync::Arc;

/// Sizes of the fewest groups of at most `max` that split `count` items
/// as evenly as possible.
fn balanced_groups(count: usize, max: usize) -> impl Iterator<Item = usize> {
    let groups = count.div_ceil(max);
    (0..groups).map(move |g| count / groups + usize::from(g < count % groups))
}

fn pad_time(array: &Array, length: i32, target: StreamOrDevice) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    if dims[1] == length {
        return Ok(array.clone());
    }
    let padding = Array::zeros([1, length - dims[1], dims[2]], array.dtype())?;
    Ok(mlx::ops::shape::concatenate_on(
        &[array, &padding],
        1,
        target,
    )?)
}

pub(crate) fn row_lengths(
    batch: usize,
    seq: i32,
    lengths: Option<&[i32]>,
    mask: Option<&Array>,
) -> Result<Vec<i32>> {
    let mut lengths = lengths.map_or_else(|| vec![seq; batch], |lens| lens.to_vec());
    ensure!(
        lengths.len() == batch && lengths.iter().all(|&n| (0..=seq).contains(&n)),
        "invalid Flash row lengths"
    );
    if let Some(mask) = mask {
        // The scheduler's decode/append mask addresses a padded shared KV
        // tensor. Flash owns unpadded KV independently for each request, so
        // causal visibility is already exact from that row's state and lens.
        // Only the separate Boolean prefill mask encodes new-token padding.
        if mask.dtype() != Dtype::Bool {
            let shape = mask.shape();
            let d = shape.as_slice();
            ensure!(
                lengths.len() == batch
                    && d.len() == 4
                    && d[0] == batch as i32
                    && d[1] == 1
                    && d[2] == seq
                    && d[3] > 0
                    && matches!(
                        mask.dtype(),
                        Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
                    ),
                "invalid Flash scheduler attention mask"
            );
            return Ok(lengths);
        }
        ensure!(
            mask.size() == batch * seq as usize,
            "Flash padding mask must contain B*S booleans"
        );
        let mask = mask.to_vec::<bool>()?;
        for row in 0..batch {
            let values = &mask[row * seq as usize..(row + 1) * seq as usize];
            let valid = values.iter().take_while(|&&value| value).count();
            ensure!(
                values[valid..].iter().all(|&value| !value),
                "Flash supports right-padded rows only"
            );
            lengths[row] = lengths[row].min(valid as i32);
        }
    }
    Ok(lengths)
}

impl Qwen4TextModel {
    pub(super) fn restore_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        accepted: &[usize],
        target: StreamOrDevice,
    ) -> Result<()> {
        ensure!(
            cache.len() == base.len() && cache.len() == self.config.num_hidden_layers,
            "Flash commit layer count mismatch"
        );
        for (cache, base) in cache.iter().zip(base) {
            match (cache, base) {
                (LayerCache::Flash(cache), LayerCacheSnapshot::Flash(base)) => {
                    cache.validate_prefix_rows(base, accepted)?
                }
                _ => anyhow::bail!("Flash commit received foreign cache/snapshot"),
            }
        }
        for (cache, base) in cache.iter_mut().zip(base) {
            if let (LayerCache::Flash(cache), LayerCacheSnapshot::Flash(base)) = (cache, base) {
                cache.commit_prefix_rows(base, accepted, target)?;
            }
        }
        Ok(())
    }

    /// Keep the rows `path` of the window tree last verified on `cache`,
    /// whose state before it is `base`.
    pub(super) fn commit_tree_path_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        path: &[i32],
        target: StreamOrDevice,
    ) -> Result<()> {
        let commit = |cache: &mut [LayerCache]| -> Result<()> {
            for layer in cache {
                let LayerCache::Flash(layer) = layer else {
                    anyhow::bail!("Flash commit received a foreign cache");
                };
                layer.commit_tree_path(path, self.config.indexer_compress_ratio, target)?;
            }
            Ok(())
        };
        ensure!(
            cache.len() == base.len() && cache.len() == self.config.num_hidden_layers,
            "Flash commit layer count mismatch"
        );
        let result = commit(cache);
        if result.is_err() {
            for (layer, base) in cache.iter_mut().zip(base) {
                layer.restore(base)?;
            }
        }
        result
    }

    /// See [`crate::models::dflash2::DFlash2Target::dflash2_forward_shared_window_on`].
    pub(super) fn forward_shared_window_on(
        &self,
        lanes: &mut [crate::models::dflash2::DFlash2WindowLane<'_>],
        capture_layers: &[usize],
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        self.restore_experts()?;
        self.bind_weight_residency(target);
        let mut shared = Vec::with_capacity(lanes.len());
        for lane in lanes.iter() {
            let rows = lane.parents.len();
            let tree = std::rc::Rc::new(window_tree::WindowTree::new(lane.parents)?);
            let last = tree.depths().iter().max().copied().unwrap_or(0);
            ensure!(
                lane.ids.shape().as_slice() == [1, rows as i32]
                    && lane.start >= 0
                    && lane
                        .start
                        .checked_add(last)
                        .is_some_and(|end| (end as u32) < self.config.max_position_embeddings),
                "invalid shared Qwen4 window lane"
            );
            ensure!(
                lane.cache.len() == self.config.num_hidden_layers,
                "Flash cache layer count mismatch"
            );
            let mut at = None;
            for (index, layer) in lane.cache.iter().enumerate() {
                let LayerCache::Flash(layer) = layer else {
                    anyhow::bail!("Flash received a foreign architecture cache");
                };
                ensure!(
                    layer.layer == index
                        && Arc::ptr_eq(&layer.instance, &self.instance)
                        && layer.rows.len() == 1
                        && at.is_none_or(|at| at == (layer.offsets()[0], layer.cap())),
                    "Flash cache instance/layer/row mismatch"
                );
                at = Some((layer.offsets()[0], layer.cap()));
            }
            let (position, cap) = at.context("empty Flash cache")?;
            let positions: Vec<i32> = (0..3)
                .flat_map(|_| tree.depths().iter().map(|depth| lane.start + depth))
                .collect();
            shared.push(super::text_model::SharedLane {
                ids: lane.ids.clone(),
                started: None,
                positions: Array::try_from((positions.as_slice(), [3, 1, rows as i32]))?,
                tree,
                cache: FlashCache {
                    layers: Vec::with_capacity(lane.cache.len()),
                    position,
                    cap,
                    instance: Arc::clone(&self.instance),
                },
            });
        }
        for (lane, own) in lanes.iter_mut().zip(&mut shared) {
            own.started = lane.started.take().map(|started| started.0);
            for layer in lane.cache.iter_mut() {
                if let LayerCache::Flash(layer) = layer {
                    own.cache.layers.append(&mut layer.rows);
                }
            }
        }
        let result = self.verify_shared_window_on(&mut shared, capture_layers, target);
        for (lane, own) in lanes.iter_mut().zip(shared) {
            for (layer, state) in lane.cache.iter_mut().zip(own.cache.layers) {
                if let LayerCache::Flash(layer) = layer {
                    layer.rows.push(state);
                    layer.refresh_offsets();
                    layer.prefixes.clear();
                }
            }
        }
        let (output, prefixes) = result?;
        for (index, layer) in prefixes.into_iter().enumerate() {
            for (lane, prefix) in lanes.iter_mut().zip(layer) {
                if let LayerCache::Flash(layer) = &mut lane.cache[index] {
                    layer.prefixes = vec![prefix];
                }
            }
        }
        let context_hidden = mlx::ops::shape::concatenate_on(
            &output.captures.iter().collect::<Vec<_>>(),
            -1,
            target,
        )?;
        Ok(DFlash2TargetOutput {
            hidden: output.hidden,
            context_hidden,
        })
    }

    /// Decode one token for each row with a nonzero length, in balanced
    /// groups of at most [`Qwen4TextModel::DECODE_ROWS`].
    fn decode_rows(
        &self,
        tokens: &[u32],
        lengths: &[i32],
        rows: &mut [FlashCache],
        position_ids: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let batch = rows.len();
        let width = self.scheduler_hidden_width();
        let mut hidden = (0..batch)
            .map(|_| Array::zeros([1, 1, width], Dtype::Bfloat16))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut active: Vec<(usize, &mut FlashCache)> = rows
            .iter_mut()
            .enumerate()
            .filter(|(r, _)| lengths[*r] > 0)
            .collect();
        let sizes: Vec<usize> = balanced_groups(active.len(), Self::DECODE_ROWS).collect();
        let mut rest = &mut active[..];
        for size in sizes {
            let (group, tail) = std::mem::take(&mut rest).split_at_mut(size);
            rest = tail;
            let owners: Vec<usize> = group.iter().map(|(r, _)| *r).collect();
            let positions = owners
                .iter()
                .map(|&r| {
                    position_ids
                        .map(|p| p.slice(&[0, r as i32, 0][..], &[3, r as i32 + 1, 1][..]))
                        .transpose()
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let group_tokens: Vec<u32> = owners.iter().map(|&r| tokens[r]).collect();
            let outputs = if let [(_, row)] = group {
                vec![
                    self.forward_inputs_on::<false>(
                        &group_tokens,
                        row,
                        &[],
                        positions[0].as_ref(),
                        None,
                        target,
                    )?
                    .hidden,
                ]
            } else {
                let mut caches: Vec<&mut FlashCache> =
                    group.iter_mut().map(|(_, row)| &mut **row).collect();
                self.forward_decode_rows_on(&group_tokens, &mut caches, &positions, target)?
            };
            for (r, output) in owners.into_iter().zip(outputs) {
                hidden[r] = output;
            }
        }
        let hidden =
            mlx::ops::shape::concatenate_on(&hidden.iter().collect::<Vec<_>>(), 0, target)?;
        let context_hidden = Array::zeros([batch as i32, 1, 0], Dtype::Bfloat16)?;
        mlx::transforms::eval(&[&hidden, &context_hidden])?;
        Ok(DFlash2TargetOutput {
            hidden,
            context_hidden,
        })
    }

    pub(crate) fn last_logits_on(
        &self,
        hidden: &Array,
        lengths: &[i32],
        target: StreamOrDevice,
    ) -> Result<Array> {
        let width = self.scheduler_hidden_width();
        let active: Vec<usize> = (0..lengths.len()).filter(|&r| lengths[r] > 0).collect();
        if self.qwen4_m5.is_enabled() && active.len() > 1 {
            // Up to four last positions share one head pass; its products
            // are position-stable, so each row's logits are its own.
            let vocab = self.config.vocab_size as i32;
            let mut rows = (0..lengths.len())
                .map(|_| Array::zeros([1, 1, vocab], Dtype::Bfloat16))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut start = 0;
            for size in balanced_groups(active.len(), Self::DECODE_ROWS) {
                let owners = &active[start..start + size];
                start += size;
                let last = owners
                    .iter()
                    .map(|&r| {
                        let (length, r) = (lengths[r], r as i32);
                        hidden.slice(&[r, length - 1, 0][..], &[r + 1, length, width][..])
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let last =
                    mlx::ops::shape::concatenate_on(&last.iter().collect::<Vec<_>>(), 1, target)?;
                let logits = {
                    let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
                    self.project_on(&last, target)?
                };
                for (i, &r) in owners.iter().enumerate() {
                    let i = i as i32;
                    rows[r] = logits.slice(&[0, i, 0][..], &[1, i + 1, vocab][..])?;
                }
            }
            return Ok(mlx::ops::shape::concatenate_on(
                &rows.iter().collect::<Vec<_>>(),
                0,
                target,
            )?);
        }
        let mut rows = Vec::new();
        for (row, &length) in lengths.iter().enumerate() {
            if length == 0 {
                rows.push(Array::zeros(
                    [1, 1, self.config.vocab_size as i32],
                    Dtype::Bfloat16,
                )?);
            } else {
                rows.push(self.project_on(
                    &hidden.slice(
                        &[row as i32, length - 1, 0][..],
                        &[row as i32 + 1, length, self.scheduler_hidden_width()][..],
                    )?,
                    target,
                )?);
            }
        }
        let refs: Vec<&Array> = rows.iter().collect();
        Ok(mlx::ops::shape::concatenate_on(&refs, 0, target)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn runtime_inputs_on(
        &self,
        ids: &Array,
        position_ids: Option<&Array>,
        embeddings: Option<&Array>,
        lengths: Option<&[i32]>,
        mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        capture_layers: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        self.runtime_inputs_inner::<false>(
            ids,
            position_ids,
            embeddings,
            lengths,
            mask,
            cache,
            capture_layers,
            mode,
            target,
        )
    }

    // Default/M5 calls have no indirect M1 dispatch. Only the already
    // bound pair enters the true specialization through forward_m1.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn runtime_inputs_inner<const M1: bool>(
        &self,
        ids: &Array,
        position_ids: Option<&Array>,
        embeddings: Option<&Array>,
        lengths: Option<&[i32]>,
        mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        capture_layers: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let shape = ids.shape();
        let dims = shape.as_slice();
        ensure!(
            dims.len() == 2 && dims[0] > 0 && dims[1] > 0,
            "Flash token input must be [B,S]"
        );
        // Whichever path the last image took, no layer runs without experts.
        self.restore_experts()?;
        self.bind_weight_residency(target);
        let batch = dims[0] as usize;
        let seq = dims[1];
        let _phase = crate::core::paging_stats::PhaseGuard::enter(if mode.is_verify() {
            crate::core::paging_stats::PagingPhase::Verify
        } else if matches!(mode, DFlash2TargetForwardMode::OrdinaryDecode) {
            crate::core::paging_stats::PagingPhase::Decode
        } else {
            crate::core::paging_stats::PagingPhase::Prefill
        });
        let deferred = self.qwen4_m5.is_enabled()
            && batch == 1
            && ((2..=4).contains(&seq)
                || (self.dflash_instance.is_some() && (5..=8).contains(&seq)))
            && mode.is_verify()
            && self.layer_major_verify
            && lengths.is_none()
            && mask.is_none();
        let ids = ids.astype_on(Dtype::Uint32, target)?;
        if deferred {
            mlx::transforms::async_eval(&[&ids])?;
        }
        if let Some(p) = position_ids {
            ensure!(
                p.shape().as_slice() == [3, dims[0], seq],
                "Flash positions must be [3,B,S]"
            );
            ensure!(
                matches!(p.dtype(), Dtype::Int32 | Dtype::Int64 | Dtype::Uint32),
                "Flash positions must be integers"
            );
            let cap = i64::from(self.config.max_position_embeddings);
            let valid = if p.dtype() == Dtype::Int32 {
                p.to_vec::<i32>()?
                    .into_iter()
                    .all(|v| v >= 0 && i64::from(v) < cap)
            } else {
                p.astype_on(Dtype::Int64, target)?
                    .to_vec::<i64>()?
                    .into_iter()
                    .all(|v| v >= 0 && v < cap)
            };
            ensure!(valid, "Flash position exceeds model context");
        }
        if let Some(e) = embeddings {
            ensure!(
                e.shape().as_slice() == [dims[0], seq, self.config.hidden_size],
                "Flash embeddings must be [B,S,H]"
            );
        }
        let tokens = if deferred {
            Vec::new()
        } else {
            ids.to_vec::<u32>()?
        };
        ensure!(
            tokens.iter().all(|&id| id < self.config.vocab_size),
            "invalid Flash token ID"
        );
        let lengths = row_lengths(batch, seq, lengths, mask)?;
        if self.expert_paging_enabled() {
            self.paging_telemetry
                .experts
                .current()
                .request_width
                .fetch_max(
                    lengths.iter().filter(|&&n| n > 0).count() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
        }
        let mut fresh;
        let cache = match cache {
            Some(cache) => cache,
            None => {
                fresh = self.make_cache(
                    batch as i32,
                    self.config.max_position_embeddings as i32,
                    Dtype::Bfloat16,
                )?;
                &mut fresh
            }
        };
        ensure!(
            cache.len() == self.config.num_hidden_layers,
            "Flash cache layer count mismatch"
        );
        let mut positions = None;
        let mut cap = None;
        for (index, layer) in cache.iter().enumerate() {
            let LayerCache::Flash(layer) = layer else {
                anyhow::bail!("Flash received a foreign architecture cache");
            };
            ensure!(
                layer.layer == index
                    && Arc::ptr_eq(&layer.instance, &self.instance)
                    && layer.rows.len() == batch,
                "Flash cache instance/layer/row mismatch"
            );
            if let Some(positions) = &positions {
                ensure!(
                    layer.offsets() == positions,
                    "Flash layer positions disagree"
                );
            } else {
                positions = Some(layer.offsets().to_vec());
            }
            if let Some(cap) = cap {
                ensure!(cap == layer.cap(), "Flash layer capacities disagree");
            } else {
                cap = Some(layer.cap());
            }
        }
        let positions = positions.expect("nonempty model");
        let cap = cap.unwrap();
        ensure!(
            positions
                .iter()
                .zip(&lengths)
                .all(|(&start, &len)| start.checked_add(len).is_some_and(|end| end <= cap)),
            "Flash context capacity exceeded"
        );
        let mut rows: Vec<FlashCache> = positions
            .into_iter()
            .map(|position| FlashCache {
                layers: Vec::with_capacity(cache.len()),
                position,
                cap,
                instance: Arc::clone(&self.instance),
            })
            .collect();
        for layer in cache.iter_mut() {
            let LayerCache::Flash(layer) = layer else {
                unreachable!()
            };
            for (row, state) in std::mem::take(&mut layer.rows).into_iter().enumerate() {
                rows[row].layers.push(state);
            }
        }
        // A few tokens after a context are a window without proposals: they
        // take its one pass, whose rows are those of decoding them in turn.
        if batch == 1
            && lengths[0] == seq
            && seq <= window_tree::MAX_ROWS as i32
            && !mode.is_verify()
            && self.dflash_instance.is_some()
            && self.layer_major_verify
            && self.qwen4_m5.window()
            && self.active_pages.is_none()
            && !self.use_mtp_hidden()
            && rows[0].position > 0
        {
            let row = &mut rows[0];
            let result = self.forward_verify_hidden_tokens_on(
                &tokens,
                Some(&ids),
                row,
                capture_layers,
                position_ids,
                embeddings,
                target,
            );
            for (layer, state) in cache.iter_mut().zip(row.layers.drain(..)) {
                let LayerCache::Flash(layer) = layer else {
                    unreachable!()
                };
                layer.rows.push(state);
                layer.refresh_offsets();
                layer.prefixes.clear();
            }
            let (output, _) = result?;
            let context_hidden = if output.captures.is_empty() {
                Array::zeros([1, seq, 0], Dtype::Bfloat16)?
            } else {
                mlx::ops::shape::concatenate_on(
                    &output.captures.iter().collect::<Vec<_>>(),
                    -1,
                    target,
                )?
            };
            return Ok(DFlash2TargetOutput {
                hidden: output.hidden,
                context_hidden,
            });
        }
        // forward_inputs_on owns rollback for an unpadded row. Avoid
        // retaining a second snapshot of every QSA history during prefill.
        if batch == 1
            && lengths[0] == seq
            && !mode.is_verify()
            && (capture_layers.is_empty() || self.dflash_instance.is_some())
        {
            let row = &mut rows[0];
            let result = (|| {
                let output = self.forward_inputs_on::<M1>(
                    &tokens,
                    row,
                    capture_layers,
                    position_ids,
                    embeddings,
                    target,
                )?;
                let context_hidden = if output.captures.is_empty() {
                    Array::zeros([1, seq, 0], Dtype::Bfloat16)?
                } else {
                    mlx::ops::shape::concatenate_on(
                        &output.captures.iter().collect::<Vec<_>>(),
                        -1,
                        target,
                    )?
                };
                Ok(DFlash2TargetOutput {
                    hidden: output.hidden,
                    context_hidden,
                })
            })();
            for (layer, state) in cache.iter_mut().zip(row.layers.drain(..)) {
                let LayerCache::Flash(layer) = layer else {
                    unreachable!()
                };
                layer.rows.push(state);
                layer.refresh_offsets();
                layer.prefixes.clear();
            }
            return result;
        }
        // One decode token per request with resident M5 experts runs as
        // batched groups. A failure rolls each row back to its own point;
        // a full snapshot here would make every QSA append copy its history.
        if seq == 1
            && !mode.is_verify()
            && capture_layers.is_empty()
            && embeddings.is_none()
            && self.batched_decode_ready(target)
            && lengths.iter().filter(|&&n| n > 0).count() > 1
            && rows
                .iter()
                .zip(&lengths)
                .all(|(row, &n)| n == 0 || row.position > 0)
        {
            let points: Vec<_> = rows.iter().map(FlashCache::rollback_point).collect();
            let result = self.decode_rows(&tokens, &lengths, &mut rows, position_ids, target);
            if result.is_err() {
                for (row, point) in rows.iter_mut().zip(&points) {
                    row.roll_back(point)?;
                }
            }
            for row in rows {
                for (index, state) in row.layers.into_iter().enumerate() {
                    let LayerCache::Flash(layer) = &mut cache[index] else {
                        unreachable!()
                    };
                    layer.rows.push(state);
                }
            }
            for layer in cache.iter_mut() {
                let LayerCache::Flash(layer) = layer else {
                    unreachable!()
                };
                layer.refresh_offsets();
                layer.prefixes.clear();
            }
            return result;
        }
        // Equal verification windows from several requests that fit the M5
        // Q1 kernels' width run as one layer-major pass.
        if mode.is_verify()
            && batch > 1
            && capture_layers.is_empty()
            && embeddings.is_none()
            && lengths.iter().all(|&n| n == seq)
            && self.verify_rows_ready(batch, seq as usize, target)
            && rows.iter().all(|row| row.position > 0)
        {
            let row_positions = (0..batch as i32)
                .map(|r| {
                    position_ids
                        .map(|p| p.slice(&[0, r, 0][..], &[3, r + 1, seq][..]))
                        .transpose()
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let result = self.forward_verify_rows_on(&tokens, &mut rows, &row_positions, target);
            for row in rows {
                for (index, state) in row.layers.into_iter().enumerate() {
                    let LayerCache::Flash(layer) = &mut cache[index] else {
                        unreachable!()
                    };
                    layer.rows.push(state);
                }
            }
            let (hidden, mut prefixes) = match result {
                Ok(output) => output,
                Err(err) => {
                    for layer in cache.iter_mut() {
                        let LayerCache::Flash(layer) = layer else {
                            unreachable!()
                        };
                        layer.refresh_offsets();
                        layer.prefixes.clear();
                    }
                    return Err(err);
                }
            };
            for (index, layer) in cache.iter_mut().enumerate() {
                let LayerCache::Flash(layer) = layer else {
                    unreachable!()
                };
                layer.refresh_offsets();
                layer.prefixes = std::mem::take(&mut prefixes[index]);
            }
            let hidden =
                mlx::ops::shape::concatenate_on(&hidden.iter().collect::<Vec<_>>(), 0, target)?;
            let context_hidden = Array::zeros([batch as i32, seq, 0], Dtype::Bfloat16)?;
            return Ok(DFlash2TargetOutput {
                hidden,
                context_hidden,
            });
        }
        let bases: Vec<_> = rows.iter().map(FlashCache::snapshot).collect();
        let mut prefixes: Vec<Vec<Vec<LayerSnapshot>>> = (0..cache.len())
            .map(|_| (0..batch).map(|_| Vec::new()).collect())
            .collect();
        let result = (|| {
            if self.native_paged_batching_enabled()
                && batch > 1
                && (!mode.is_verify() || self.layer_major_verify)
            {
                let row_tokens: Vec<_> = (0..batch)
                    .map(|r| {
                        tokens[r * seq as usize..r * seq as usize + lengths[r] as usize].to_vec()
                    })
                    .collect();
                let row_positions = (0..batch)
                    .map(|r| {
                        position_ids
                            .map(|p| {
                                p.slice(&[0, r as i32, 0][..], &[3, r as i32 + 1, lengths[r]][..])
                            })
                            .transpose()
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let row_embeddings = (0..batch)
                    .map(|r| {
                        embeddings
                            .map(|e| {
                                e.slice(
                                    &[r as i32, 0, 0][..],
                                    &[r as i32 + 1, lengths[r], self.config.hidden_size][..],
                                )
                            })
                            .transpose()
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let (outputs, new_prefixes) = self.forward_group_on(
                    &row_tokens,
                    &mut rows,
                    capture_layers,
                    &row_positions,
                    &row_embeddings,
                    mode.is_verify(),
                    target,
                )?;
                prefixes = new_prefixes;
                let mut hidden = Vec::new();
                let mut context = Vec::new();
                for output in outputs {
                    let length = output.hidden.shape().as_slice()[1];
                    let c = if output.captures.is_empty() {
                        Array::zeros(
                            [
                                1,
                                length,
                                (capture_layers.len() as i32) * self.config.hidden_size,
                            ],
                            Dtype::Bfloat16,
                        )?
                    } else {
                        mlx::ops::shape::concatenate_on(
                            &output.captures.iter().collect::<Vec<_>>(),
                            -1,
                            target,
                        )?
                    };
                    hidden.push(pad_time(&output.hidden, seq, target)?);
                    context.push(pad_time(&c, seq, target)?);
                }
                let hidden =
                    mlx::ops::shape::concatenate_on(&hidden.iter().collect::<Vec<_>>(), 0, target)?;
                let context_hidden = mlx::ops::shape::concatenate_on(
                    &context.iter().collect::<Vec<_>>(),
                    0,
                    target,
                )?;
                mlx::transforms::eval(&[&hidden, &context_hidden])?;
                return Ok(DFlash2TargetOutput {
                    hidden,
                    context_hidden,
                });
            }
            if self.expert_paging_enabled() && batch > 1 {
                let count = if self.native_batch_unqualified {
                    &self.paging_telemetry.row_fallback_unqualified
                } else if !self.native_paged_batching_enabled() {
                    &self.paging_telemetry.row_fallback_disabled
                } else {
                    &self.paging_telemetry.row_fallback_verify_order
                };
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let mut hidden = Vec::new();
            let mut context = Vec::new();
            for (row, state) in rows.iter_mut().enumerate() {
                let len = lengths[row];
                if len == 0 {
                    hidden.push(Array::zeros(
                        [1, seq, self.scheduler_hidden_width()],
                        Dtype::Bfloat16,
                    )?);
                    context.push(Array::zeros(
                        [
                            1,
                            seq,
                            (capture_layers.len() as i32) * self.config.hidden_size,
                        ],
                        Dtype::Bfloat16,
                    )?);
                    continue;
                }
                let input = if deferred {
                    &[][..]
                } else {
                    &tokens[row * seq as usize..row * seq as usize + len as usize]
                };
                let row_positions = position_ids
                    .map(|p| p.slice(&[0, row as i32, 0][..], &[3, row as i32 + 1, len][..]))
                    .transpose()?;
                let row_embeddings = embeddings
                    .map(|e| {
                        e.slice(
                            &[row as i32, 0, 0][..],
                            &[row as i32 + 1, len, self.config.hidden_size][..],
                        )
                    })
                    .transpose()?;
                let mut row_hidden = Vec::new();
                let mut row_context = Vec::new();
                if mode.is_verify() && self.layer_major_verify {
                    let (output, captured) = self.verify_positions_on::<M1>(
                        input,
                        deferred.then_some(&ids),
                        state,
                        capture_layers,
                        row_positions.as_ref(),
                        row_embeddings.as_ref(),
                        target,
                    )?;
                    let context = if output.captures.is_empty() {
                        Array::zeros([1, len, 0], Dtype::Bfloat16)?
                    } else {
                        let refs: Vec<&Array> = output.captures.iter().collect();
                        mlx::ops::shape::concatenate_on(&refs, -1, target)?
                    };
                    for (index, captured) in captured.into_iter().enumerate() {
                        prefixes[index][row] = captured;
                    }
                    if deferred && self.dflash_instance.is_some() {
                        // A complete B1 window needs no padding or row joins.
                        // The DFlash2 consumer schedules projection and acceptance
                        // on the same stream before reading the accepted prefix.
                        return Ok(DFlash2TargetOutput {
                            hidden: output.hidden,
                            context_hidden: context,
                        });
                    }
                    row_hidden.push(output.hidden);
                    row_context.push(context);
                } else {
                    let chunks: Vec<&[u32]> = if mode.is_verify() {
                        input.chunks(1).collect()
                    } else {
                        vec![input]
                    };
                    let mut chunk_start = 0;
                    for chunk in chunks {
                        let chunk_end = chunk_start + chunk.len() as i32;
                        let p = row_positions
                            .as_ref()
                            .map(|p| p.slice(&[0, 0, chunk_start][..], &[3, 1, chunk_end][..]))
                            .transpose()?;
                        let e = row_embeddings
                            .as_ref()
                            .map(|e| {
                                e.slice(
                                    &[0, chunk_start, 0][..],
                                    &[1, chunk_end, self.config.hidden_size][..],
                                )
                            })
                            .transpose()?;
                        let output = self.forward_inputs_on::<false>(
                            chunk,
                            state,
                            capture_layers,
                            p.as_ref(),
                            e.as_ref(),
                            target,
                        )?;
                        chunk_start = chunk_end;
                        row_hidden.push(output.hidden);
                        let context = if output.captures.is_empty() {
                            Array::zeros([1, chunk.len() as i32, 0], Dtype::Bfloat16)?
                        } else {
                            let refs: Vec<&Array> = output.captures.iter().collect();
                            mlx::ops::shape::concatenate_on(&refs, -1, target)?
                        };
                        row_context.push(context);
                        if mode.is_verify() {
                            for (index, layer) in state.layers.iter().enumerate() {
                                if matches!(layer, LayerState::Linear { .. }) {
                                    prefixes[index][row].push(layer.snapshot());
                                }
                            }
                        }
                    }
                }
                let refs: Vec<&Array> = row_hidden.iter().collect();
                hidden.push(pad_time(
                    &mlx::ops::shape::concatenate_on(&refs, 1, target)?,
                    seq,
                    target,
                )?);
                let refs: Vec<&Array> = row_context.iter().collect();
                context.push(pad_time(
                    &mlx::ops::shape::concatenate_on(&refs, 1, target)?,
                    seq,
                    target,
                )?);
            }
            let hidden_refs: Vec<&Array> = hidden.iter().collect();
            let context_refs: Vec<&Array> = context.iter().collect();
            let hidden = mlx::ops::shape::concatenate_on(&hidden_refs, 0, target)?;
            let context_hidden = mlx::ops::shape::concatenate_on(&context_refs, 0, target)?;
            mlx::transforms::eval(&[&hidden, &context_hidden])?;
            Ok(DFlash2TargetOutput {
                hidden,
                context_hidden,
            })
        })();
        if result.is_err() {
            for (row, base) in rows.iter_mut().zip(&bases) {
                row.restore(base)?;
            }
        }
        for row in rows {
            for (index, state) in row.layers.into_iter().enumerate() {
                let LayerCache::Flash(layer) = &mut cache[index] else {
                    unreachable!()
                };
                layer.rows.push(state);
            }
        }
        for (index, layer) in cache.iter_mut().enumerate() {
            let LayerCache::Flash(layer) = layer else {
                unreachable!()
            };
            layer.refresh_offsets();
            layer.prefixes = if result.is_ok() && mode.is_verify() {
                std::mem::take(&mut prefixes[index])
            } else {
                Vec::new()
            };
        }
        result
    }
}

impl Qwen4TextModel {
    /// Identity of the execution contract a cached prefix was produced
    /// under. The string predates the split from Flash-Next; stored prefixes
    /// stay valid only while it is unchanged.
    pub(crate) fn execution_fingerprint(&self) -> String {
        let quant = self.quant.map_or_else(
            || "full".into(),
            |q| format!("{}{}g{}", q.mode.mlx_backend_mode(), q.bits, q.group_size),
        );
        let active = self.active_pages.as_ref().map_or_else(String::new, |pool| {
            format!(
                ";active=ssd-indexed-native-sdpa-v1-hot{}-pack{}",
                pool.config.cache_bytes, pool.config.pack_bytes
            )
        });
        // Prefixes of 8-bit keys and values hold other values than BF16 ones,
        // and are stored as those rows; so are their recurrent states.
        let active = if self.packs_kv() {
            format!("{active};kv=int8-rows;state=int8-rows")
        } else {
            active
        };
        if self.dflash_instance.is_some() {
            return format!("qwen4-moe-mlx-lm-v1{active};quant={quant};m5={}{};experts_paged={};layer_verify={};native_batch={};artifact={}",
                self.qwen4_m5.status().as_str(),if self.qwen4_m5.window(){"-window-v1"}else{""},self.expert_paging_enabled(),self.layer_major_verify,self.native_paged_batching_enabled(),self.artifact_identity);
        }
        format!("qwen38-flash-next-vl-v5{active};mlx=65383d68c;numeric-base=a8f66b590;rope=reference-power;quant={quant};capture=completed-hc-mean;ple=bounded-ssd;experts={};dispatch=source-e512;prefill=scheduler-image-tail-v1;verify={};paging-batch={};prefix=v1;artifact={}",
            if self.expert_paging_enabled(){"bounded-ssd"}else{"resident"},if self.layer_major_verify{"layer-major-q1"}else{"token-major-q1"},if self.native_paged_batching_enabled(){"native"}else{"row"}, self.artifact_identity)
    }
}

impl Model for Qwen4TextModel {
    fn execution_cache_fingerprint(&self) -> Option<String> {
        Some(self.execution_fingerprint())
    }
    fn paging_telemetry(&self) -> Option<Arc<crate::core::paging_stats::PagingTelemetry>> {
        Some(Arc::clone(&self.paging_telemetry))
    }
    #[cfg(unix)]
    fn checkpoint_files(&self) -> Option<Arc<crate::core::tensor_file::ModelTensorFiles>> {
        Some(Arc::clone(&self.files))
    }
    fn prefill_chunk_tokens(&self, configured: usize) -> usize {
        self.layer_major_chunk_tokens(configured)
    }
    fn release_optional_residency(&self) -> Result<usize> {
        Ok(self.release_resident_ple()? + self.release_expert_cache()?)
    }
    fn requires_split_batched_prefill_for_token_parity(&self) -> bool {
        !self.native_paged_batching_enabled()
    }

    fn requires_b1_prefill_partition(&self) -> bool {
        true
    }

    fn requires_row_isolated_multimodal_prefill(&self) -> bool {
        true
    }

    fn prefix_disk_cost(
        &self,
        _meta: &crate::core::model::ModelMeta,
        mtp: bool,
    ) -> crate::core::model::CacheCost {
        let mut cost = self.config.prefix_disk_cost(mtp);
        if self.packs_kv() {
            // The target's attention layers store their packed rows; the
            // draft head's stay BF16.
            cost.bytes_per_token -= self.config.packed_kv_saved_bytes_per_token();
            cost.fixed_bytes_per_sequence -= self.config.packed_state_saved_bytes();
        }
        cost
    }

    fn scheduler_resident_cache_cost(&self) -> Option<(usize, usize)> {
        Some(self.active_cache_cost())
    }

    fn scheduler_cache_cost() -> Option<(usize, usize)> {
        Some((
            super::load_plan::FLASH_CACHE_BYTES_PER_TOKEN as usize,
            super::load_plan::FLASH_FIXED_BYTES_PER_SEQUENCE as usize,
        ))
    }

    fn make_cache(&self, batch: i32, cap: i32, dtype: Dtype) -> Result<Vec<LayerCache>> {
        ensure!(
            batch > 0 && dtype == Dtype::Bfloat16,
            "Flash cache requires positive batch and BF16 dtype"
        );
        let mut layers: Vec<Vec<LayerState>> = (0..self.config.num_hidden_layers)
            .map(|_| Vec::new())
            .collect();
        for _ in 0..batch {
            for (index, state) in self.new_cache(cap)?.layers.into_iter().enumerate() {
                layers[index].push(state);
            }
        }
        layers
            .into_iter()
            .enumerate()
            .map(|(index, rows)| {
                let mut cache = FlashLayerCache::new(rows, Arc::clone(&self.instance), index, cap)?;
                cache.prefix_config = Some(Arc::new(self.config.clone()));
                cache.prefix_contract = self.execution_cache_fingerprint();
                cache.packs_recurrent = self.packs_kv();
                Ok(LayerCache::Flash(cache))
            })
            .collect()
    }
    fn forward_on(
        &self,
        ids: &Array,
        positions: &Array,
        lengths: Option<&[i32]>,
        mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let shape = ids.shape();
        let dims = shape.as_slice();
        ensure!(
            dims.len() == 2 && dims[0] > 0 && dims[1] > 0,
            "Flash token input must be [B,S]"
        );
        let valid_lengths = row_lengths(dims[0] as usize, dims[1], lengths, mask)?;
        let output = self.runtime_inputs_on(
            ids,
            Some(positions),
            None,
            lengths,
            mask,
            cache,
            &[],
            if dims[1] == 1
                && !matches!(
                    crate::core::paging_stats::phase_hint(),
                    Some(crate::core::paging_stats::PagingPhase::Prefill)
                )
            {
                DFlash2TargetForwardMode::OrdinaryDecode
            } else {
                DFlash2TargetForwardMode::Prefill
            },
            target,
        )?;
        self.last_logits_on(&output.hidden, &valid_lengths, target)
    }

    fn batched_prefill(
        &self,
        ids: &Array,
        positions: &Array,
        _attention_mask: &Array,
        linear_mask: &Array,
        lengths: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let lengths = row_lengths(
            ids.shape().as_slice()[0] as usize,
            ids.shape().as_slice()[1],
            Some(lengths),
            Some(linear_mask),
        )?;
        let output = self.runtime_inputs_on(
            ids,
            Some(positions),
            None,
            Some(&lengths),
            Some(linear_mask),
            cache,
            &[],
            DFlash2TargetForwardMode::Prefill,
            target,
        )?;
        self.last_logits_on(&output.hidden, &lengths, target)
    }
    fn batched_prefill_causal(
        &self,
        ids: &Array,
        positions: &Array,
        lengths: &[i32],
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let output = self.runtime_inputs_on(
            ids,
            Some(positions),
            None,
            Some(lengths),
            None,
            cache,
            &[],
            DFlash2TargetForwardMode::Prefill,
            target,
        )?;
        self.last_logits_on(&output.hidden, lengths, target)
    }

    fn forward_text_hidden(
        &self,
        ids: &Array,
        positions: &Array,
        lengths: Option<&[i32]>,
        mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        Ok(self
            .runtime_inputs_on(
                ids,
                Some(positions),
                None,
                lengths,
                mask,
                cache,
                &[],
                if self.use_mtp_hidden() && crate::nn::verify_qmm::is_armed() {
                    DFlash2TargetForwardMode::SampledVerify
                } else {
                    DFlash2TargetForwardMode::Prefill
                },
                target,
            )?
            .hidden)
    }
    fn supports_exact_batched_speculative_verify(
        &self,
        batch_width: usize,
        context_tokens: usize,
        verify_width: usize,
    ) -> bool {
        // Qwen4 MTP uses the same row-private Q=1 arithmetic in the
        // ordinary and verification paths, including expert paging. Where
        // ordinary decode runs several rows as one batch, MTP keeps only the
        // window shape that also verifies them in one pass, and otherwise
        // retires so the rows decode batched.
        self.use_mtp_hidden()
            && (batch_width == 1
                || self.verify_rows_ready(batch_width, verify_width, StreamOrDevice::Default)
                || (batch_width > 1
                    && !self.batched_decode_ready(StreamOrDevice::Default)
                    && !self.native_paged_batching_enabled()))
            && (1..=4).contains(&verify_width)
            && context_tokens <= self.config.max_position_embeddings as usize
    }

    fn project_hidden_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        let shape = hidden.shape();
        let dims = shape.as_slice();
        ensure!(
            dims.len() == 3 && dims[0] > 0 && dims[2] == self.scheduler_hidden_width(),
            "invalid Flash hidden projection"
        );
        let mut rows = Vec::new();
        for row in 0..dims[0] {
            rows.push(self.project_on(
                &hidden.slice(&[row, 0, 0][..], &[row + 1, dims[1], dims[2]][..])?,
                target,
            )?);
        }
        let refs: Vec<&Array> = rows.iter().collect();
        Ok(mlx::ops::shape::concatenate_on(&refs, 0, target)?)
    }
    fn requires_position_ids(&self) -> bool {
        true
    }
    fn model_meta(&self) -> ModelMeta {
        let cfg = &self.config;
        ModelMeta {
            num_hidden_layers: cfg.num_hidden_layers as i32,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            hidden_size: cfg.hidden_size,
            head_dim: Some(cfg.head_dim),
            weight_bytes: self.resident_bytes,
            max_position_embeddings: cfg.max_position_embeddings as i32,
            spatial_merge_size: 2,
            // The same per-token and per-sequence cost the scheduler charges
            // through `scheduler_resident_cache_cost`.
            cache_cost: Some({
                let (per_token, fixed) = self.active_cache_cost();
                crate::core::model::CacheCost {
                    bytes_per_token: per_token,
                    fixed_bytes_per_sequence: fixed,
                }
            }),
            // QSA reads a bounded key budget, so a chunk never holds a dense
            // score matrix: see `load_plan::prefill_peak`.
            prefill_peak: self.prefill_peak.map(|peak| {
                super::load_plan::scheduler_prefill_peak(peak, self.active_pages.is_some())
            }),
        }
    }
    fn num_hidden_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
}
