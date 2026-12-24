//! Scheduler adapter using independent request rows. Verification starts from
//! an exact Q=1 chain; capability/performance routing is qualified separately.
use super::{
    cache::FlashLayerCache,
    text_model::{FlashCache, FlashTextModel, LayerSnapshot, LayerState},
};
use crate::core::{
    cache::layer::{LayerCache, LayerCacheSnapshot},
    model::ModelMeta,
    Model,
};
use crate::models::dflash2::{DFlash2TargetForwardMode, DFlash2TargetOutput};
use anyhow::{ensure, Result};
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

impl FlashTextModel {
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

    /// Decode one token for each row with a nonzero length, in balanced
    /// groups of at most [`FlashTextModel::DECODE_ROWS`].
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
                    self.forward_inputs_on(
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
        let shape = ids.shape();
        let dims = shape.as_slice();
        ensure!(
            dims.len() == 2 && dims[0] > 0 && dims[1] > 0,
            "Flash token input must be [B,S]"
        );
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
        let ids = ids.astype_on(Dtype::Uint32, target)?;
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
        let tokens = ids.to_vec::<u32>()?;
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
        // One decode token per request with resident experts runs as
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
                let input = &tokens[row * seq as usize..row * seq as usize + len as usize];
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
                    let (output, captured) = self.forward_verify_hidden_tokens_on(
                        input,
                        state,
                        capture_layers,
                        row_positions.as_ref(),
                        row_embeddings.as_ref(),
                        target,
                    )?;
                    row_hidden.push(output.hidden);
                    let context = if output.captures.is_empty() {
                        Array::zeros([1, len, 0], Dtype::Bfloat16)?
                    } else {
                        let refs: Vec<&Array> = output.captures.iter().collect();
                        mlx::ops::shape::concatenate_on(&refs, -1, target)?
                    };
                    row_context.push(context);
                    for (index, captured) in captured.into_iter().enumerate() {
                        prefixes[index][row] = captured;
                    }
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
                        let output = self.forward_inputs_on(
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

impl Model for FlashTextModel {
    fn release_optional_residency(&self) -> Result<usize> {
        self.release_expert_cache()
    }
    fn execution_cache_fingerprint(&self) -> Option<String> {
        Some(<Self as crate::models::dflash2::DFlash2Target>::dflash2_execution_fingerprint(self))
    }
    fn paging_telemetry(&self) -> Option<Arc<crate::core::paging_stats::PagingTelemetry>> {
        Some(Arc::clone(&self.paging_telemetry))
    }
    #[cfg(unix)]
    fn checkpoint_files(&self) -> Option<Arc<crate::core::tensor_file::ModelTensorFiles>> {
        Some(Arc::clone(&self.files))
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
        self.config.prefix_disk_cost(mtp)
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
                DFlash2TargetForwardMode::Prefill,
                target,
            )?
            .hidden)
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
            prefill_peak: None,
        }
    }
    fn num_hidden_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
}
