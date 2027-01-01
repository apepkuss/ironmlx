//! Muse Glimmer model, integrated with the shared causal scheduler.
use super::{
    config::MuseGlimmerConfig,
    layers::{DecoderLayer, StepMasks},
    ops::*,
    vision::VisionTower,
};
use crate::core::{
    cache::{layer::LayerCache, KVCache},
    model::{CacheCost, ModelMeta, PrefillPeak},
    vision::DenseVlMethods,
    Loader, Model,
};
use crate::nn::{Embedding, Linear, RmsNorm};
use anyhow::{ensure, Context, Result};
use mlx::ops::indexing;
use mlx::{Array, Dtype, StreamOrDevice};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

/// Positions a sliding-window layer keeps behind its window, so that a
/// cancelled append can be rolled back.
const WINDOW_ROLLBACK: i32 = 64;

/// Largest prefill chunk the fixed part of the cache cost allows for.
const PREFILL_CHUNK: i32 = 2048;

pub struct MuseGlimmerModel {
    pub(super) config: MuseGlimmerConfig,
    embedding: Embedding,
    pub(super) layers: Vec<DecoderLayer>,
    pub(super) norm: RmsNorm,
    pub(super) head: Linear,
    /// The vision tower, which may load only when an image needs it.
    vision: OnceLock<VisionTower>,
    /// Where the vision tower loads from; `None` without one.
    vision_source: Option<PathBuf>,
    weight_bytes: usize,
    /// Set when a prefix cache will save and restore K/V: sliding-window
    /// layers then keep their whole history instead of just the window.
    pub(super) full_kv_history: AtomicBool,
    /// How windows of speculative decoding run, once it is set up.
    pub(super) windows: Option<super::dflash2::Windows>,
}

impl MuseGlimmerModel {
    pub fn from_loader(loader: &Loader) -> Result<Self> {
        let config = MuseGlimmerConfig::from_loader(loader)?;
        let c = &config.text_config;
        let embedding = Embedding::from_loader(loader, "model.embed_tokens")?;
        let dtype = embedding.output_dtype();
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                DecoderLayer::load(loader, c, i, dtype)
                    .with_context(|| format!("Muse Glimmer layer {i}"))
            })
            .collect::<Result<_>>()?;
        let vision = OnceLock::new();
        if let Some(v) = &config.vision_config {
            if loader.contains("vision_projection.weight") {
                let _ = vision.set(VisionTower::load(loader, v, c.rms_norm_eps)?);
            }
        }
        let vision_source = config
            .vision_config
            .is_some()
            .then(|| loader.model_dir().to_path_buf());
        Ok(Self {
            embedding,
            layers,
            norm: RmsNorm::from_loader(loader, "model.norm", c.rms_norm_eps)?,
            head: Linear::from_loader(loader, "lm_head")?,
            vision,
            vision_source,
            weight_bytes: loader.loaded_tensor_bytes(),
            full_kv_history: AtomicBool::new(false),
            windows: None,
            config,
        })
    }

    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    pub(super) fn has_vision(&self) -> bool {
        self.vision_source.is_some()
    }

    /// Loads the vision tower if the model was built without it. `on_loaded`
    /// sees the loader whose tensors it holds. `true` when this call did.
    pub(super) fn load_vision(&self, on_loaded: &dyn Fn(&Loader)) -> Result<bool> {
        if self.vision.get().is_some() {
            return Ok(false);
        }
        let (Some(dir), Some(config)) = (&self.vision_source, &self.config.vision_config) else {
            anyhow::bail!("Muse Glimmer checkpoint has no vision tower");
        };
        let loader = Loader::open_vision(dir)?;
        let eps = self.config.text_config.rms_norm_eps;
        let tower = VisionTower::load(&loader, config, eps)?;
        let loaded = self.vision.set(tower).is_ok();
        if loaded {
            on_loaded(&loader);
        }
        Ok(loaded)
    }

    /// The window a layer's K/V cache keeps; 0 keeps the whole history.
    fn kept_window(&self, layer: usize) -> i32 {
        let c = &self.config.text_config;
        if c.is_sliding(layer) && !self.full_kv_history.load(Ordering::Relaxed) {
            c.sliding_window
        } else {
            0
        }
    }

    pub(super) fn embed(&self, ids: &Array, t: StreamOrDevice) -> Result<Array> {
        self.embedding
            .forward_on(&ids.astype_on(Dtype::Int32, t)?, t)
    }

    /// Final hidden states of token and image `embeddings`.
    fn run(
        &self,
        embeddings: &Array,
        lens: Option<&[i32]>,
        caches: Option<&mut [LayerCache]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.run_tapped(embeddings, lens, caches, &mut |_, _| Ok(()), t)
    }

    /// The residual stream before the first layer.
    pub(super) fn enter(&self, embeddings: &Array, t: StreamOrDevice) -> Result<Array> {
        let eps = self.config.text_config.rms_norm_eps;
        Ok(mlx::fast::rms_norm_on(embeddings, None, eps, t)?.astype_on(Dtype::Float32, t)?)
    }

    /// [`Self::run`], handing `tap` the residual stream after every layer.
    pub(super) fn run_tapped(
        &self,
        embeddings: &Array,
        lens: Option<&[i32]>,
        caches: Option<&mut [LayerCache]>,
        tap: &mut dyn FnMut(usize, &Array) -> Result<()>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let (b, s) = (embeddings.shape_at(0), embeddings.shape_at(1));
        let lens = lens.map_or_else(|| vec![s; b as usize], ToOwned::to_owned);
        ensure!(
            lens.len() == b as usize && lens.iter().all(|n| (0..=s).contains(n)),
            "invalid Muse Glimmer per-row lengths"
        );
        let caches = caches.context("Muse Glimmer requires a K/V cache per layer")?;
        ensure!(
            caches.len() == self.layers.len(),
            "Muse Glimmer cache count differs from the layer count"
        );
        let mut masks = StepMasks::new();
        let mut x = self.enter(embeddings, t)?;
        for (index, (layer, cache)) in self.layers.iter().zip(caches).enumerate() {
            let LayerCache::Full(cache) = cache else {
                anyhow::bail!("Muse Glimmer layers use K/V caches")
            };
            x = layer.forward(&x, cache, &lens, &mut masks, t)?;
            tap(index, &x)?;
        }
        self.norm.forward_on(&x, t)
    }

    /// The LM head's own output, before the multiplier and the soft cap.
    pub(super) fn head_on(&self, hidden: &Array, t: StreamOrDevice) -> Result<Array> {
        self.head
            .forward_on(&hidden.astype_on(self.cache_dtype(), t)?, t)
    }

    /// Logits of each row's last real token.
    fn last_logits(
        &self,
        hidden: &Array,
        lens: Option<&[i32]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let (b, s) = (hidden.shape_at(0), hidden.shape_at(1));
        if s == 1 {
            return self.project_hidden_on(hidden, t);
        }
        let last = |row: usize| lens.map_or(s, |lens| lens[row]).max(1) - 1;
        if b == 1 {
            return self.project_hidden_on(&slice(hidden, 1, last(0), last(0) + 1, t)?, t);
        }
        let positions: Vec<i32> = (0..b as usize).map(last).collect();
        let positions: Array = (positions.as_slice(), &[b, 1, 1][..]).try_into()?;
        self.project_hidden_on(&indexing::take_along_axis_on(hidden, &positions, 1, t)?, t)
    }

    /// Token embeddings with image placeholders replaced, in order, by the
    /// rows of `vision`.
    pub(super) fn splice(
        &self,
        ids: &Array,
        embeddings: Array,
        vision: Option<&Array>,
        image_token: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let Some(vision) = vision else {
            return Ok(embeddings);
        };
        let flat = ids
            .astype_on(Dtype::Int32, t)?
            .reshape_on((-1,), t)?
            .to_vec::<i32>()?;
        let mut next = 0;
        let mut rows = Vec::with_capacity(flat.len());
        let mut is_image = Vec::with_capacity(flat.len());
        for token in flat {
            is_image.push(token == image_token);
            rows.push(if token == image_token { next } else { 0 });
            next += i32::from(token == image_token);
        }
        ensure!(
            next == vision.shape_at(0),
            "Muse Glimmer image placeholder count differs from the encoded image rows"
        );
        if next == 0 {
            return Ok(embeddings);
        }
        let (b, s) = (embeddings.shape_at(0), embeddings.shape_at(1));
        let rows: Array = (rows.as_slice(), &[b, s][..]).try_into()?;
        let is_image: Array = (is_image.as_slice(), &[b, s, 1][..]).try_into()?;
        let values = indexing::take_on(vision, &rows, 0, t)?.astype_on(embeddings.dtype(), t)?;
        Ok(is_image.where_on(&values, &embeddings, t)?)
    }
}

impl Model for MuseGlimmerModel {
    fn cache_dtype(&self) -> Dtype {
        self.embedding.output_dtype()
    }

    fn make_cache(&self, batch: i32, cap: i32, dtype: Dtype) -> Result<Vec<LayerCache>> {
        let c = &self.config.text_config;
        Ok((0..c.num_hidden_layers)
            .map(|layer| {
                LayerCache::Full(
                    KVCache::new(
                        batch,
                        c.num_key_value_heads,
                        c.head_dim,
                        c.head_dim,
                        dtype,
                        cap,
                    )
                    .with_step(crate::core::cache::kv_growth_step(cap))
                    .with_window(self.kept_window(layer), WINDOW_ROLLBACK),
                )
            })
            .collect())
    }

    fn keep_full_kv_history(&self) {
        self.full_kv_history.store(true, Ordering::Relaxed);
    }

    fn prefix_cache_keeps_dense_kv(&self) -> bool {
        // Attention takes K/V as one contiguous array.
        true
    }

    fn supports_turboquant_kv(&self) -> bool {
        false
    }

    fn forward_on(
        &self,
        ids: &Array,
        _positions: &Array,
        lens: Option<&[i32]>,
        _mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.last_logits(&self.run(&self.embed(ids, t)?, lens, cache, t)?, lens, t)
    }

    fn batched_prefill(
        &self,
        ids: &Array,
        _positions: &Array,
        _attention: &Array,
        _linear: &Array,
        lens: &[i32],
        cache: Option<&mut [LayerCache]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let lens = Some(lens);
        self.last_logits(&self.run(&self.embed(ids, t)?, lens, cache, t)?, lens, t)
    }

    fn forward_text_hidden(
        &self,
        ids: &Array,
        _positions: &Array,
        lens: Option<&[i32]>,
        _mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.run(&self.embed(ids, t)?, lens, cache, t)
    }

    fn project_hidden_on(&self, hidden: &Array, t: StreamOrDevice) -> Result<Array> {
        let c = &self.config.text_config;
        let logits = self.head_on(hidden, t)?.astype_on(Dtype::Float32, t)?;
        let cap = c.final_logit_softcapping;
        scale(
            &scale(&logits, c.output_multiplier / cap, t)?.tanh_on(t)?,
            cap,
            t,
        )
    }

    fn requires_position_ids(&self) -> bool {
        false
    }

    fn vl_positions_sequential(&self) -> bool {
        true
    }

    fn model_meta(&self) -> ModelMeta {
        let c = &self.config.text_config;
        let token_bytes = c.num_key_value_heads * c.head_dim * 4;
        let mut growing = 0;
        let mut fixed = 0;
        for layer in 0..c.num_hidden_layers {
            match self.kept_window(layer) {
                0 => growing += token_bytes,
                // The window, the rollback margin and the widest write.
                window => {
                    let held = window - 1 + WINDOW_ROLLBACK + PREFILL_CHUNK.max(window);
                    fixed += (held + 255) / 256 * 256 * token_bytes;
                }
            }
        }
        ModelMeta {
            num_hidden_layers: self.num_hidden_layers() as i32,
            num_attention_heads: c.num_attention_heads,
            num_key_value_heads: c.num_key_value_heads,
            hidden_size: c.hidden_size,
            head_dim: Some(c.head_dim),
            weight_bytes: self.weight_bytes,
            max_position_embeddings: c.max_position_embeddings,
            spatial_merge_size: self
                .config
                .vision_config
                .as_ref()
                .map_or(1, |v| v.merge_size),
            cache_cost: Some(CacheCost {
                bytes_per_token: growing as usize,
                fixed_bytes_per_sequence: fixed as usize,
            }),
            // Attention is fused on every layer and never holds a score
            // matrix: measured on M5 up to a 24K context, a chunk's
            // transient does not grow with the context (0.6 GiB at 256
            // tokens, 1.0 GiB at 2048, 1.2 GiB at 4096, first chunks
            // included). The figures below leave room above that.
            prefill_peak: Some(PrefillPeak {
                fixed_bytes: 1 << 30,
                bytes_per_token: 128 << 10,
                pass_tokens: 0,
                bytes_per_chunk_token: 0,
                bytes_per_context_token: 0,
                bytes_per_token_per_context_token: 0,
                kv_bytes_per_token: 0,
            }),
        }
    }

    fn num_hidden_layers(&self) -> usize {
        self.config.text_config.num_hidden_layers
    }
}

impl DenseVlMethods for MuseGlimmerModel {
    fn batched_prefill_vl(
        &self,
        ids: &Array,
        _positions: &Array,
        _attention: &Array,
        _linear: &Array,
        lens: &[i32],
        pixels: &[Option<&[Array]>],
        grids: &[Option<&[(i32, i32, i32)]>],
        image_token: i32,
        cache: Option<&mut [LayerCache]>,
        t: StreamOrDevice,
    ) -> Result<Array> {
        ensure!(
            pixels.len() == ids.shape_at(0) as usize && grids.len() == pixels.len(),
            "Muse Glimmer vision batch length mismatch"
        );
        let mut rows = Vec::with_capacity(pixels.len());
        for (row, (pixels, grids)) in pixels.iter().zip(grids).enumerate() {
            let row_ids = slice(ids, 0, row as i32, row as i32 + 1, t)?;
            let vision = pixels
                .map(|pixels| {
                    let grids = grids.context("missing Muse Glimmer image grids")?;
                    self.compute_vision_embeds(pixels, grids, t)
                })
                .transpose()?;
            let embeddings = self.embed(&row_ids, t)?;
            rows.push(self.splice(&row_ids, embeddings, vision.as_ref(), image_token, t)?);
        }
        let embeddings = cat(&rows.iter().collect::<Vec<_>>(), 0, t)?;
        let lens = Some(lens);
        self.last_logits(&self.run(&embeddings, lens, cache, t)?, lens, t)
    }

    fn estimate_vision_prefill_tensor_bytes(
        &self,
        pixels: &[Array],
        grids: &[(i32, i32, i32)],
    ) -> Result<usize> {
        let c = self
            .config
            .vision_config
            .as_ref()
            .context("Muse Glimmer has no vision tower")?;
        ensure!(
            pixels.len() == grids.len() && !pixels.is_empty(),
            "Muse Glimmer requires one grid per image"
        );
        crate::core::vision::estimate_transformer_vision_prefill_tensor_bytes(
            pixels,
            grids,
            crate::core::vision::VisionPrefillMemoryProfile {
                hidden_size: c.hidden_size as usize,
                intermediate_size: c.intermediate_size as usize,
                num_attention_heads: c.num_attention_heads as usize,
                output_hidden_size: self.config.text_config.hidden_size as usize,
                spatial_merge_area: (c.merge_size * c.merge_size) as usize,
                activation_bytes: 4,
                attention: crate::core::vision::VisionAttention::FusedSdpa {
                    head_dim: (c.hidden_size / c.num_attention_heads) as usize,
                },
            },
        )
    }

    fn compute_vision_embeds(
        &self,
        pixels: &[Array],
        grids: &[(i32, i32, i32)],
        t: StreamOrDevice,
    ) -> Result<Array> {
        let tower = self
            .vision
            .get()
            .context("Muse Glimmer vision weights were not loaded")?;
        ensure!(
            !pixels.is_empty() && pixels.len() == grids.len(),
            "Muse Glimmer requires one grid per image"
        );
        let features = pixels
            .iter()
            .zip(grids)
            .map(|(pixels, &(frames, rows, cols))| {
                ensure!(frames == 1, "Muse Glimmer takes still images only");
                tower.forward(pixels, rows, cols, t)
            })
            .collect::<Result<Vec<_>>>()?;
        cat(&features.iter().collect::<Vec<_>>(), 0, t)
    }

    fn forward_vl_chunk(
        &self,
        ids: &Array,
        positions: &Array,
        lens: Option<&[i32]>,
        mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        vision: Option<&Array>,
        image_token: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.last_logits(
            &self.forward_vl_hidden(ids, positions, lens, mask, cache, vision, image_token, t)?,
            lens,
            t,
        )
    }

    fn forward_vl_hidden(
        &self,
        ids: &Array,
        _positions: &Array,
        lens: Option<&[i32]>,
        _mask: Option<&Array>,
        cache: Option<&mut [LayerCache]>,
        vision: Option<&Array>,
        image_token: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let embeddings = self.splice(ids, self.embed(ids, t)?, vision, image_token, t)?;
        self.run(&embeddings, lens, cache, t)
    }
}
