//! Muse Glimmer as the target of a DFlash2 drafter.
//!
//! On the M5 tensor units a window of proposals, which may branch, verifies
//! in one pass whose rows have the bits of single-token steps. Elsewhere a
//! window is a chain of at most eight rows, whose projections share one read
//! of the weights and whose attention runs row by row.
use super::{layers::WindowLane, model::MuseGlimmerModel, ops::*, window, window::WindowTree};
use crate::core::vision::DenseVlMethods;
use crate::core::{
    cache::layer::{LayerCache, LayerCacheSnapshot},
    Loader, Model,
};
use crate::models::dflash2::{
    chain, DFlash2Target, DFlash2TargetCacheCost, DFlash2TargetForwardMode, DFlash2TargetOutput,
    DFlash2TargetSpec, DFlash2VerifyCapabilities, DFlash2VerifyShape, DFlash2VerifyStart,
    DFlash2WindowLane,
};
use crate::nn::product_stable_qmm;
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, StreamOrDevice};
use std::sync::atomic::Ordering;

/// Widest window where its rows run on the ordinary GPU cores.
const PLAIN_ROWS: usize = crate::nn::rs4_qmm::MAX_ROWS as usize;

/// How a window's rows run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Windows {
    /// On the M5 tensor units, from the one tiled copy of every weight that
    /// prefill and single-token steps use too.
    Tensor,
    /// On the ordinary GPU cores.
    Plain,
}

impl MuseGlimmerModel {
    /// The model set up to verify a drafter's windows. Takes the layers'
    /// tensors out of `loader`, so that weights laid out anew for the M5
    /// tensor units are resident once.
    pub fn from_loader_dflash2(loader: &mut Loader) -> Result<Self> {
        let mut model = Self::from_loader(loader)?;
        let mut taken: Vec<String> = (0..model.layers.len())
            .map(|layer| format!("model.layers.{layer}"))
            .collect();
        taken.push("lm_head".into());
        loader.release_projection_prefixes(&taken);
        model.prepare_speculative_windows()?;
        Ok(model)
    }

    fn prepare_speculative_windows(&mut self) -> Result<()> {
        ensure!(
            window::supports(&self.config.text_config) && self.cache_dtype() == Dtype::Bfloat16,
            "this Muse Glimmer checkpoint does not run with a drafter"
        );
        let tensor = crate::nn::m5_affine4::tensor_unit_available()
            && crate::nn::dense_fast_path::prefill_tiled_requested()
            && self
                .layers
                .iter_mut()
                .flat_map(|layer| layer.projections())
                .chain([&mut self.head])
                .all(|projection| projection.m5_route_capable());
        if tensor {
            let t = StreamOrDevice::default();
            let projections = self
                .layers
                .iter_mut()
                .flat_map(|layer| layer.projections())
                .chain([&mut self.head]);
            for projection in projections {
                ensure!(
                    projection.share_whole()?.is_some() && projection.tile_shared_on(t)?,
                    "Muse Glimmer projection has no tiled layout"
                );
            }
            mlx::clear_cache();
        }
        self.windows = Some(if tensor {
            Windows::Tensor
        } else {
            Windows::Plain
        });
        tracing::info!(
            windows = ?self.windows,
            prefill_mlp = self.prefill_mlp(),
            "Muse Glimmer speculative windows"
        );
        Ok(())
    }

    /// What the MLPs of prefill chunks multiply. Only the tensor route's
    /// prefill arms the M5 scope, so nothing else reaches the int8 kernels.
    fn prefill_mlp(&self) -> &'static str {
        if self.tensor_windows() && crate::nn::int8_prefill::requested() {
            "int8"
        } else {
            "bf16"
        }
    }

    /// Every way a window's `logits` `[rows, vocab]` pick their tokens.
    fn prewarm_picks(&self, logits: &Array, t: StreamOrDevice) -> Result<()> {
        let rows = logits.shape_at(0);
        let uniforms = Array::try_from((vec![0.5_f32; rows as usize].as_slice(), [rows]))?;
        let seeds = Array::zeros([rows, 2], Dtype::Uint32)?;
        let draws = Array::zeros([window::MAX_ROWS as i32 - 1, 48], Dtype::Uint32)?;
        let layout = "Muse Glimmer logits have no window sampling layout";
        let greedy = crate::nn::fast_argmax::argmax_last_on(logits, t)?.context(layout)?;
        mlx::transforms::eval(&[&greedy])?;
        for top_k in [chain::WINDOW_TOP_K, chain::MAX_WINDOW_TOP_K] {
            let filters = chain::WindowSampling {
                temperature: 1.0,
                top_k,
                top_p: 0.95,
                min_p: 0.0,
            };
            let sampled =
                chain::sample_window_on(logits, &uniforms, filters, t)?.context(layout)?;
            let rejected = chain::reject_window_on(logits, &seeds, filters, &draws, rows, t)?
                .context(layout)?;
            let candidates = chain::window_candidates_on(logits, top_k, t)?.context(layout)?;
            mlx::transforms::eval(&[&sampled.0, &rejected.0, &candidates.0, &candidates.1])?;
        }
        Ok(())
    }

    fn tensor_windows(&self) -> bool {
        self.windows == Some(Windows::Tensor)
    }

    fn max_window_rows(&self) -> usize {
        match self.windows {
            Some(Windows::Tensor) => window::MAX_ROWS,
            Some(Windows::Plain) => PLAIN_ROWS,
            None => 0,
        }
    }

    /// One pass over the rows `ids` `[1, rows]` of the windows in `lanes`.
    fn forward_lanes_on(
        &self,
        ids: &Array,
        lanes: &mut [WindowLane<'_>],
        captures: &[usize],
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        ensure!(
            lanes
                .iter()
                .all(|lane| lane.cache.len() == self.layers.len()),
            "Muse Glimmer cache count differs from the layer count"
        );
        let tensor = self.tensor_windows();
        let _window = tensor.then(product_stable_qmm::window_scope);
        let _shared = tensor.then(product_stable_qmm::shared_scope);
        let _plain = (!tensor).then(crate::nn::rs4_qmm::scope);
        let mut taps = Taps::new(captures, self.cache_dtype(), t);
        let mut x = self.enter(&self.embed(ids, t)?, t)?;
        let mut normalized = None;
        for (index, layer) in self.layers.iter().enumerate() {
            (x, normalized) = layer.forward_window(
                &x,
                normalized.as_ref(),
                self.layers.get(index + 1),
                index,
                lanes,
                tensor,
                t,
            )?;
            taps.take(index, &x)?;
        }
        Ok(DFlash2TargetOutput {
            hidden: self.norm.forward_on(&x, t)?,
            context_hidden: taps.join()?,
        })
    }

    fn prefill_tapped(
        &self,
        embeddings: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let _tensor = self.tensor_windows().then(crate::nn::m5_affine4::scope);
        let mut taps = Taps::new(captures, self.cache_dtype(), t);
        let hidden = self.run_tapped(
            embeddings,
            None,
            cache,
            &mut |index, x| taps.take(index, x),
            t,
        )?;
        Ok(DFlash2TargetOutput {
            hidden,
            context_hidden: taps.join()?,
        })
    }
}

/// The residual stream after the layers a drafter reads.
struct Taps<'a> {
    captures: &'a [usize],
    taken: Vec<Array>,
    dtype: Dtype,
    t: StreamOrDevice,
}

impl<'a> Taps<'a> {
    fn new(captures: &'a [usize], dtype: Dtype, t: StreamOrDevice) -> Self {
        Self {
            captures,
            taken: Vec::with_capacity(captures.len()),
            dtype,
            t,
        }
    }

    fn take(&mut self, layer: usize, x: &Array) -> Result<()> {
        if self.captures.get(self.taken.len()) == Some(&layer) {
            self.taken.push(x.astype_on(self.dtype, self.t)?);
        }
        Ok(())
    }

    /// `[1, rows, hidden * captures]`.
    fn join(self) -> Result<Array> {
        ensure!(
            !self.taken.is_empty() && self.taken.len() == self.captures.len(),
            "invalid Muse Glimmer capture layers {:?}",
            self.captures
        );
        cat(&self.taken.iter().collect::<Vec<_>>(), 2, self.t)
    }
}

fn offset_of(cache: &[LayerCache]) -> Result<i32> {
    match cache.first() {
        Some(LayerCache::Full(kv)) if kv.offsets().len() == 1 => Ok(kv.offsets()[0]),
        _ => anyhow::bail!("Muse Glimmer windows take one request's K/V cache"),
    }
}

/// Whether `config` is a checkpoint that runs with a drafter: uniformly
/// affine 4-bit in groups of 64, with this model's attention shape.
pub fn ensure_dflash2_target(config: &serde_json::Value) -> Result<()> {
    let parsed = super::MuseGlimmerConfig::from_value(config)?;
    let affine4 = serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
    ensure!(
        window::supports(&parsed.text_config) && config["quantization"] == affine4,
        "Muse Glimmer DFlash2 requires the uniform affine 4-bit checkpoint"
    );
    Ok(())
}

impl DFlash2Target for MuseGlimmerModel {
    fn dflash2_target_spec(&self) -> DFlash2TargetSpec {
        let c = &self.config.text_config;
        DFlash2TargetSpec {
            hidden_size: c.hidden_size,
            vocab_size: c.vocab_size,
            max_position_embeddings: c.max_position_embeddings,
            num_hidden_layers: c.num_hidden_layers as i32,
            rms_norm_eps: c.rms_norm_eps,
            rope_theta: c.layer_rope_theta.iter().copied().fold(0.0, f32::max),
        }
    }

    fn dflash2_target_cache_cost(&self) -> DFlash2TargetCacheCost {
        let cost = self
            .model_meta()
            .cache_cost
            .expect("Muse Glimmer provides a cache cost");
        DFlash2TargetCacheCost {
            bytes_per_token: cost.bytes_per_token,
            fixed_bytes_per_sequence: cost.fixed_bytes_per_sequence,
        }
    }

    fn dflash2_verify_capabilities(&self) -> DFlash2VerifyCapabilities {
        DFlash2VerifyCapabilities {
            profile: if self.tensor_windows() {
                "muse-glimmer-tensor-window".into()
            } else {
                "muse-glimmer-row-stable".into()
            },
            row_bit_exact_qmm: true,
            row_bit_exact_attention: true,
            transactional_state_restore: true,
            supported_shapes: (2..=self.max_window_rows())
                .map(|verify_width| DFlash2VerifyShape {
                    batch_width: 1,
                    verify_width,
                })
                .collect(),
            lane_kernel_pack: None,
            flat_tree_max_nodes: 0,
            ragged_rows_only: false,
        }
    }

    fn dflash2_execution_fingerprint(&self) -> String {
        // A cached prefix holds either every layer's whole K/V or the
        // sliding-window layers' windows; the two do not restore into each
        // other. One prefilled with int8 MLP inputs continues only a prefill
        // of the same kind, so that a prompt's result does not depend on
        // which server wrote its cached prefix.
        let full = self.full_kv_history.load(Ordering::Relaxed);
        format!(
            "muse-glimmer-dflash2-v1;windows={:?};kv={};mlp={}",
            self.windows,
            if full { "full" } else { "window" },
            self.prefill_mlp()
        )
    }

    /// Windows of every width on a history inside the sliding window and on
    /// one past it, with the kernels that pick their tokens, so that they
    /// exist before the first request.
    fn dflash2_prewarm(&self) -> Result<()> {
        if !self.tensor_windows() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let t = StreamOrDevice::default();
        let captures: Vec<usize> = (0..5).collect();
        let vocab = self.config.text_config.vocab_size;
        let tokens = |rows: usize| -> Result<Array> {
            Ok(Array::try_from((
                vec![1000_u32; rows].as_slice(),
                [1, rows as i32],
            ))?)
        };
        // Two branches from the second row on.
        let parents: Vec<i32> = (0..window::MAX_ROWS as i32)
            .map(|row| if row < 3 { row.min(1) - 1 } else { row - 2 })
            .collect();
        for context in [16, 2064] {
            let mut cache = self.make_cache(1, 4096, self.cache_dtype())?;
            let prompt = self.embed(&tokens(context)?, t)?;
            let prefilled = self.prefill_tapped(&prompt, Some(&mut cache), &captures, t)?;
            mlx::transforms::eval(&[&prefilled.hidden, &prefilled.context_hidden])?;
            let base = cache
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()?;
            for rows in 1..=window::MAX_ROWS {
                let out = self.dflash2_forward_window_on(
                    None,
                    &tokens(rows)?,
                    &parents[..rows],
                    context as i32,
                    &mut cache,
                    &captures,
                    t,
                )?;
                let logits = self.dflash2_project_hidden_on(&out.hidden, t)?;
                mlx::transforms::eval(&[&logits, &out.context_hidden])?;
                self.prewarm_picks(&logits.reshape([rows as i32, vocab])?, t)?;
                let path: Vec<i32> = (0..rows as i32).step_by(2).collect();
                self.dflash2_commit_tree_on(&mut cache, &base, &path, t)?;
                let kept: Vec<&Array> = cache
                    .iter()
                    .flat_map(LayerCache::diagnostic_buffers)
                    .collect();
                mlx::transforms::eval(&kept)?;
                self.dflash2_restore_target_prefix_on(&mut cache, &base, 0, t)?;
            }
            // Two requests' windows in one pass.
            let mut other = self.make_cache(1, 4096, self.cache_dtype())?;
            self.prefill_tapped(&prompt, Some(&mut other), &captures, t)?;
            for rows in 1..=window::MAX_ROWS {
                let mut lanes = [(&mut cache, window::MAX_ROWS), (&mut other, rows)]
                    .into_iter()
                    .map(|(cache, rows)| {
                        Ok(DFlash2WindowLane {
                            started: None,
                            ids: tokens(rows)?,
                            parents: &parents[..rows],
                            start: context as i32,
                            cache,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let out = self.dflash2_forward_shared_window_on(&mut lanes, &captures, t)?;
                let logits = self.dflash2_project_hidden_on(&out.hidden, t)?;
                mlx::transforms::eval(&[&logits, &out.context_hidden])?;
                self.dflash2_restore_target_prefix_on(&mut cache, &base, 0, t)?;
                self.dflash2_restore_target_prefix_on(&mut other, &base, 0, t)?;
            }
        }
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Muse Glimmer windows prewarmed"
        );
        Ok(())
    }

    fn dflash2_supports_durable_prefix(&self) -> bool {
        true
    }

    fn dflash2_draft_fast_paths(&self) -> bool {
        self.tensor_windows()
    }

    fn dflash2_draft_window_kernels(&self) -> bool {
        self.tensor_windows()
    }

    fn dflash2_path_width_policy(&self) -> bool {
        self.tensor_windows()
    }

    fn dflash2_rejection_sampling(&self) -> bool {
        self.tensor_windows()
    }

    fn dflash2_window_tree_rows(&self) -> usize {
        if self.tensor_windows() {
            window::MAX_ROWS
        } else {
            0
        }
    }

    fn dflash2_chain_window_rows(&self) -> usize {
        if self.tensor_windows() {
            window::CHAIN_ROWS
        } else {
            0
        }
    }

    fn dflash2_shared_window_rows(&self) -> usize {
        if self.tensor_windows() {
            2 * window::MAX_ROWS
        } else {
            0
        }
    }

    fn dflash2_embed_on(&self, ids: &Array, t: StreamOrDevice) -> Result<Array> {
        // The drafter reads the embedding rows as they are; the norm this
        // model puts on them belongs to its own first layer.
        self.embed(ids, t)
    }

    fn dflash2_lookup_rows(&self) -> bool {
        self.tensor_windows()
    }

    fn dflash2_window_top_k(&self) -> i32 {
        // The checkpoint's own generation config samples with a top-k of 64.
        chain::MAX_WINDOW_TOP_K
    }

    fn dflash2_unsplit_cold_prefill(&self) -> bool {
        // The last token costs a pass of its own otherwise.
        self.tensor_windows()
    }

    fn dflash2_multi_axis_images(&self) -> bool {
        false
    }

    fn dflash2_supports_images(&self) -> bool {
        self.has_vision()
    }

    fn dflash2_load_vision(&self, on_loaded: &dyn Fn(&Loader)) -> Result<bool> {
        self.load_vision(on_loaded)
    }

    fn dflash2_vision_embeds_on(
        &self,
        pixels: &[Array],
        grids: &[(i32, i32, i32)],
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.compute_vision_embeds(pixels, grids, t)
    }

    fn dflash2_forward_target_vl_on(
        &self,
        ids: &Array,
        image_embeds: &Array,
        image_token_id: i32,
        _positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let embeddings = self.splice(
            ids,
            self.embed(ids, t)?,
            Some(image_embeds),
            image_token_id,
            t,
        )?;
        self.prefill_tapped(&embeddings, cache, captures, t)
    }

    fn dflash2_forward_target_on(
        &self,
        ids: &Array,
        _positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        mode: DFlash2TargetForwardMode,
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        if mode == DFlash2TargetForwardMode::Prefill {
            return self.prefill_tapped(&self.embed(ids, t)?, cache, captures, t);
        }
        let cache = cache.context("Muse Glimmer requires a K/V cache per layer")?;
        let rows = ids.shape_at(1) as usize;
        ensure!(
            ids.shape_at(0) == 1 && (1..=self.max_window_rows()).contains(&rows),
            "Muse Glimmer does not verify windows of {rows} rows"
        );
        let tree = WindowTree::chain(rows, offset_of(cache)?)?;
        self.forward_lanes_on(ids, &mut [WindowLane { tree, cache }], captures, t)
    }

    fn dflash2_forward_window_on(
        &self,
        _started: Option<DFlash2VerifyStart>,
        ids: &Array,
        parents: &[i32],
        start: i32,
        cache: &mut [LayerCache],
        captures: &[usize],
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        ensure!(
            self.tensor_windows() && ids.shape().as_slice() == [1, parents.len() as i32],
            "Muse Glimmer window does not match its tree"
        );
        ensure!(
            offset_of(cache)? == start,
            "Muse Glimmer window at {start} does not continue its cache"
        );
        let tree = WindowTree::new(parents, start)?;
        self.forward_lanes_on(ids, &mut [WindowLane { tree, cache }], captures, t)
    }

    fn dflash2_forward_shared_window_on(
        &self,
        lanes: &mut [DFlash2WindowLane<'_>],
        captures: &[usize],
        t: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let rows: usize = lanes.iter().map(|lane| lane.parents.len()).sum();
        ensure!(
            self.tensor_windows() && rows <= self.dflash2_shared_window_rows(),
            "Muse Glimmer does not share windows of {rows} rows"
        );
        let ids = cat(
            &lanes.iter().map(|lane| &lane.ids).collect::<Vec<_>>(),
            1,
            t,
        )?;
        ensure!(
            ids.shape().as_slice() == [1, rows as i32],
            "Muse Glimmer windows do not match their trees"
        );
        let mut lanes = lanes
            .iter_mut()
            .map(|lane| {
                ensure!(
                    offset_of(lane.cache)? == lane.start,
                    "Muse Glimmer window does not continue its cache"
                );
                Ok(WindowLane {
                    tree: WindowTree::new(lane.parents, lane.start)?,
                    cache: &mut *lane.cache,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.forward_lanes_on(&ids, &mut lanes, captures, t)
    }

    fn dflash2_commit_tree_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[LayerCacheSnapshot],
        rows: &[i32],
        t: StreamOrDevice,
    ) -> Result<()> {
        ensure!(
            cache.len() == snapshots.len(),
            "Muse Glimmer window checkpoint size mismatch"
        );
        // Rows that already lie where the path puts them stay.
        let placed = (0..).zip(rows).take_while(|(at, &row)| *at == row).count();
        let moved = &rows[placed..];
        let mut gathered = Vec::with_capacity(cache.len());
        for (layer, before) in cache.iter_mut().zip(snapshots) {
            let (LayerCache::Full(kv), LayerCacheSnapshot::Full(before)) = (layer, before) else {
                anyhow::bail!("Muse Glimmer layers use K/V caches")
            };
            let base = before.offsets()[0];
            if moved.is_empty() {
                kv.restore_offsets(&[base + placed as i32])?;
            } else {
                gathered.push((base, kv.gather_tree_rows(base, moved, t)?));
            }
        }
        if moved.is_empty() {
            return Ok(());
        }
        // Encoded before the writes, the gathers no longer hold the caches'
        // buffers, which are then updated in place.
        let arrays: Vec<&Array> = gathered.iter().flat_map(|(_, (k, v))| [k, v]).collect();
        mlx::transforms::async_eval(&arrays)?;
        for (layer, (base, (keys, values))) in cache.iter_mut().zip(&gathered) {
            if let LayerCache::Full(kv) = layer {
                kv.write_tree_rows(base + placed as i32, keys, values, t)?;
            }
        }
        Ok(())
    }

    fn dflash2_restore_target_prefix_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[LayerCacheSnapshot],
        accepted_len: usize,
        _t: StreamOrDevice,
    ) -> Result<()> {
        ensure!(
            cache.len() == snapshots.len(),
            "Muse Glimmer window checkpoint size mismatch"
        );
        for (layer, before) in cache.iter_mut().zip(snapshots) {
            let (LayerCache::Full(kv), LayerCacheSnapshot::Full(before)) = (layer, before) else {
                anyhow::bail!("Muse Glimmer layers use K/V caches")
            };
            kv.restore_offsets(&[before.offsets()[0] + i32::try_from(accepted_len)?])?;
        }
        Ok(())
    }

    fn dflash2_restore_target_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[LayerCacheSnapshot],
        accepted_lens: &[usize],
        t: StreamOrDevice,
    ) -> Result<()> {
        let &[accepted] = accepted_lens else {
            anyhow::bail!("Muse Glimmer verifies one request's rows at a time");
        };
        self.dflash2_restore_target_prefix_on(cache, snapshots, accepted, t)
    }

    fn dflash2_project_hidden_on(&self, hidden: &Array, t: StreamOrDevice) -> Result<Array> {
        let tensor = self.tensor_windows();
        let _window = tensor.then(product_stable_qmm::window_scope);
        let _shared = tensor.then(product_stable_qmm::shared_scope);
        let _plain = (!tensor).then(crate::nn::rs4_qmm::scope);
        self.project_hidden_on(hidden, t)
    }

    fn dflash2_project_draft_on(&self, hidden: &Array, t: StreamOrDevice) -> Result<Array> {
        let tensor = self.tensor_windows();
        let _window = tensor.then(product_stable_qmm::window_scope);
        let _shared = tensor.then(product_stable_qmm::shared_scope);
        let _plain = (!tensor).then(crate::nn::rs4_qmm::scope);
        self.head_on(hidden, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::ops::reduction;

    const TAPS: [usize; 5] = [1, 13, 25, 37, 49];

    fn bits(a: &Array) -> Result<Vec<u32>> {
        let values = a.astype(Dtype::Float32)?.to_vec::<f32>()?;
        ensure!(values.iter().all(|v| v.is_finite()), "value is not finite");
        Ok(values.into_iter().map(f32::to_bits).collect())
    }

    fn row_of(tokens: &[u32]) -> Result<Array> {
        Ok((tokens, &[1, tokens.len() as i32][..]).try_into()?)
    }

    fn snapshot(cache: &[LayerCache]) -> Result<Vec<LayerCacheSnapshot>> {
        cache
            .iter()
            .map(LayerCache::dflash2_transaction_snapshot)
            .collect()
    }

    /// Log-probabilities of every row, `[rows, vocab]`.
    fn log_probs(logits: &Array) -> Result<Array> {
        let t = StreamOrDevice::default();
        let logits = logits
            .astype(Dtype::Float32)?
            .reshape([logits.shape_at(1), logits.shape_at(2)])?;
        let total = reduction::logsumexp_on(&logits, -1, true, t)?;
        let out = logits.try_sub_on(&total, t)?;
        mlx::transforms::eval(&[&out])?;
        Ok(out)
    }

    /// Mean KL divergence of `q` from `p` and the rows whose top token moved,
    /// over the rows both have.
    fn distance(p: &[Array], q: &[Array]) -> Result<(f64, usize)> {
        let t = StreamOrDevice::default();
        let (mut total, mut rows, mut moved) = (0.0, 0, 0);
        let whole = |parts: &[Array]| cat(&parts.iter().collect::<Vec<_>>(), 0, t);
        let (p, q) = (whole(p)?, whole(q)?);
        let both = p.shape_at(0).min(q.shape_at(0));
        for first in (0..both).step_by(64) {
            let part = |a: &Array| slice(a, 0, first, (first + 64).min(both), t);
            let (p, q) = (&part(&p)?, &part(&q)?);
            let kl = &p.exp_on(t)? * &(p - q);
            total += f64::from(reduction::sum(&kl, reduction::All, false)?.item::<f32>()?);
            rows += p.shape_at(0);
            let top = |a: &Array| -> Result<Vec<u32>> {
                Ok(reduction::argmax(a, -1, false)?.to_vec::<u32>()?)
            };
            moved += top(p)?.iter().zip(top(q)?).filter(|(a, b)| *a != b).count();
        }
        ensure!(f64::is_finite(total), "KL is not finite");
        Ok((total / f64::from(rows), moved))
    }

    /// `tokens` prefilled in chunks, with the log-probabilities from `from` on.
    fn prefill(
        model: &MuseGlimmerModel,
        tokens: &[u32],
        chunk: usize,
        from: usize,
    ) -> Result<(Vec<LayerCache>, Vec<Array>)> {
        let t = StreamOrDevice::default();
        let mut cache = model.make_cache(1, 1 << 17, Dtype::Bfloat16)?;
        let mut out = Vec::new();
        for (index, part) in tokens.chunks(chunk).enumerate() {
            let hidden = if model.windows.is_some() {
                let positions = row_of(&[0])?;
                let mode = DFlash2TargetForwardMode::Prefill;
                let ids = row_of(part)?;
                model
                    .dflash2_forward_target_on(&ids, &positions, Some(&mut cache), &TAPS, mode, t)?
                    .hidden
            } else {
                let embedded = model.embed(&row_of(part)?, t)?;
                model.run_tapped(&embedded, None, Some(&mut cache), &mut |_, _| Ok(()), t)?
            };
            let start = index * chunk;
            let skip = from.saturating_sub(start).min(part.len());
            for first in (skip..part.len()).step_by(16) {
                let last = (first + 16).min(part.len());
                let rows = slice(&hidden, 1, first as i32, last as i32, t)?;
                // The head of ordinary decoding, for both.
                let logits = if model.windows.is_some() {
                    model.dflash2_project_hidden_on(&rows, t)?
                } else {
                    model.project_hidden_on(&rows, t)?
                };
                out.push(log_probs(&logits)?);
            }
            let arrays: Vec<&Array> = cache
                .iter()
                .flat_map(LayerCache::diagnostic_buffers)
                .collect();
            mlx::transforms::eval(&arrays)?;
        }
        Ok((cache, out))
    }

    /// Windows decode text with the bits of single-token steps, and stay as
    /// close to MLX's arithmetic as another prefill chunk size does.
    #[test]
    #[ignore = "requires IRONMLX_MUSE_GLIMMER, a Muse Glimmer checkpoint, and IRONMLX_MUSE_TEXT"]
    fn windows_match_single_steps_on_a_checkpoint() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("IRONMLX_MUSE_GLIMMER")?);
        let text = std::fs::read_to_string(std::env::var("IRONMLX_MUSE_TEXT")?)?;
        let t = StreamOrDevice::default();
        mlx::memory::set_cache_limit(2 << 30);
        let tokenizer = crate::core::Tokenizer::from_model_dir(&root)?;
        let all = tokenizer.encode(&text, false)?;
        let context = std::env::var("IRONMLX_MUSE_CONTEXT").map_or(Ok(3000), |v| v.parse())?;
        ensure!(all.len() >= context + 512, "text of {} tokens", all.len());
        let tokens = &all[..context + 512];
        let mut model = MuseGlimmerModel::from_loader(&Loader::open(&root)?)?;
        let from = context;
        let (_, reference) = prefill(&model, tokens, 2048, from)?;
        let (_, other) = prefill(&model, tokens, 512, from)?;
        let floor = distance(&reference, &other)?;
        let (step_ms, steps) = {
            let (mut cache, _) = prefill(&model, &tokens[..context], 2048, context)?;
            let (mut times, mut steps) = (Vec::new(), Vec::new());
            for &token in &tokens[context..] {
                let started = std::time::Instant::now();
                let ids = row_of(&[token])?;
                let out = model.forward_on(&ids, &ids, None, None, Some(&mut cache), t)?;
                mlx::transforms::eval(&[&out])?;
                times.push(started.elapsed().as_secs_f64() * 1e3);
                steps.push(log_probs(&out)?);
            }
            times.sort_by(f64::total_cmp);
            (times[times.len() / 2], steps)
        };
        if std::env::var("IRONMLX_MUSE_PLAIN").is_ok() {
            model.windows = Some(Windows::Plain);
        } else {
            model.prepare_speculative_windows()?;
        }
        eprintln!(
            "{:?}: ordinary step {step_ms:.2} ms, active {:.2} GiB",
            model.windows,
            mlx::memory::snapshot().active_bytes as f64 / f64::from(1 << 30)
        );
        let started = std::time::Instant::now();
        let (_, prefilled) = prefill(&model, tokens, 2048, from)?;
        let prefill_ms = started.elapsed().as_millis();
        eprintln!(
            "chunk noise {floor:?}, MLX's steps {:?}, prefill {:?} in {prefill_ms} ms",
            distance(&reference, &steps)?,
            distance(&reference, &prefilled)?
        );
        let most = model.max_window_rows();
        // The same text in windows of every width.
        let mut single: Option<(Vec<u32>, Vec<u32>)> = None;
        for width in [1, 2, 5, 8, 16].into_iter().filter(|w| *w <= most) {
            let (mut cache, _) = prefill(&model, &tokens[..context], 2048, context)?;
            let (mut logits, mut taps, mut probs) = (Vec::new(), Vec::new(), Vec::new());
            let rows = if width == 1 { 512 } else { 64 };
            for part in tokens[context..context + rows].chunks(width) {
                let ids = row_of(part)?;
                let mode = DFlash2TargetForwardMode::GreedyVerify;
                let out = model.dflash2_forward_target_on(
                    &ids,
                    &ids,
                    Some(&mut cache),
                    &TAPS,
                    mode,
                    t,
                )?;
                let row = model.dflash2_project_hidden_on(&out.hidden, t)?;
                if logits.len() < 64 * 202_048 {
                    logits.extend(bits(&row)?);
                    taps.extend(bits(&out.context_hidden)?);
                }
                probs.push(log_probs(&row)?);
            }
            match &single {
                None => {
                    eprintln!("steps {:?}", distance(&reference, &probs)?);
                    single = Some((logits, taps));
                }
                Some((expected, context)) => {
                    assert!(logits == *expected, "logits of windows of {width}");
                    assert!(taps == *context, "taps of windows of {width}");
                }
            }
        }
        let (expected, expected_taps) = single.context("no single steps")?;
        let (mut cache, _) = prefill(&model, &tokens[..context], 2048, context)?;
        if model.dflash2_window_tree_rows() > 0 {
            // A tree that holds the text on its second branch, twice.
            let vocab = 202_048;
            let wide = expected_taps.len() / 64;
            let mut at = 0;
            for _ in 0..2 {
                let text = &tokens[context + at..];
                let ids = [
                    text[0], 9, text[1], 11, text[2], 7, text[3], text[4], 3, text[5],
                ];
                let parents = [-1, 0, 0, 1, 2, 4, 4, 6, 7, 7];
                let path = [0, 2, 4, 6, 7, 9];
                let before = snapshot(&cache)?;
                let start = (context + at) as i32;
                let out = model.dflash2_forward_window_on(
                    None,
                    &row_of(&ids)?,
                    &parents,
                    start,
                    &mut cache,
                    &TAPS,
                    t,
                )?;
                let logits = bits(&model.dflash2_project_hidden_on(&out.hidden, t)?)?;
                let taps = bits(&out.context_hidden)?;
                for (depth, &row) in path.iter().enumerate() {
                    let row = row as usize;
                    assert!(
                        logits[row * vocab..][..vocab] == expected[(at + depth) * vocab..][..vocab],
                        "tree row {row} at {at}"
                    );
                    assert!(
                        taps[row * wide..][..wide] == expected_taps[(at + depth) * wide..][..wide],
                        "tree taps {row} at {at}"
                    );
                }
                model.dflash2_commit_tree_on(&mut cache, &before, &path, t)?;
                at += path.len();
            }
            // Chains wider than a tree, the second one kept in part.
            for (rows, kept) in [(model.dflash2_chain_window_rows(), 20), (17, 17)] {
                let ids = &tokens[context + at..][..rows];
                let parents: Vec<i32> = (-1..rows as i32 - 1).collect();
                let before = snapshot(&cache)?;
                let started = std::time::Instant::now();
                let out = model.dflash2_forward_window_on(
                    None,
                    &row_of(ids)?,
                    &parents,
                    (context + at) as i32,
                    &mut cache,
                    &TAPS,
                    t,
                )?;
                let logits = bits(&model.dflash2_project_hidden_on(&out.hidden, t)?)?;
                let taps = bits(&out.context_hidden)?;
                eprintln!(
                    "chain of {rows}: {:.2} ms",
                    started.elapsed().as_secs_f64() * 1e3
                );
                let known = rows.min(64 - at);
                assert!(
                    logits[..known * vocab] == expected[at * vocab..][..known * vocab],
                    "chain of {rows} at {at}"
                );
                assert!(
                    taps[..known * wide] == expected_taps[at * wide..][..known * wide],
                    "taps of a chain of {rows} at {at}"
                );
                let path: Vec<i32> = (0..kept).collect();
                model.dflash2_commit_tree_on(&mut cache, &before, &path, t)?;
                at += kept as usize;
            }
        }
        for width in [1, 2, 4, 8, 12, 16].into_iter().filter(|w| *w <= most) {
            let ids = row_of(&tokens[context..context + width])?;
            let mut times = Vec::new();
            for _ in 0..12 {
                let before = snapshot(&cache)?;
                let started = std::time::Instant::now();
                let mode = DFlash2TargetForwardMode::GreedyVerify;
                let out = model.dflash2_forward_target_on(
                    &ids,
                    &ids,
                    Some(&mut cache),
                    &TAPS,
                    mode,
                    t,
                )?;
                let logits = model.dflash2_project_hidden_on(&out.hidden, t)?;
                let built = started.elapsed().as_secs_f64() * 1e3;
                mlx::transforms::eval(&[&logits, &out.context_hidden])?;
                times.push((started.elapsed().as_secs_f64() * 1e3, built));
                model.dflash2_restore_target_prefix_on(&mut cache, &before, 0, t)?;
            }
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            eprintln!(
                "window of {width}: {:.2} ms ({:.2} building)",
                times[6].0, times[6].1
            );
        }
        Ok(())
    }
}
