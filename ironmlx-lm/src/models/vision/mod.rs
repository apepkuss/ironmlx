//! Qwen3.5 vision tower (24-layer ViT).

pub mod block;
pub mod dump;
pub mod merger;
pub mod patch_embed;
mod projection;

use anyhow::Result;
use mlx::{ops, Array};

pub use crate::models::qwen3_5::VisionConfig;
use crate::nn::Embedding;
use ironmlx_core::weights::WeightSource;

use self::block::{VisionRotary, VitBlock};
use self::dump::dump_tensor;
use self::merger::PatchMerger;
use self::patch_embed::PatchEmbed;

// ---------------------------------------------------------------------------
// VisionTower
// ---------------------------------------------------------------------------

/// Qwen3.5 VisionTower: composes PatchEmbed + learned pos_embed + 24 ViT blocks
/// + PatchMerger into a single forward pass.
///
/// Weight loading requires a source that retains `vision_tower.*` keys.
pub struct VisionTower {
    patch_embed: PatchEmbed,
    /// Learned positional embedding table. Shape: `[num_position_embeddings, hidden_size]`
    /// e.g. `[2304, 1024]`. Used in `add_learned_pos_embed` for bilinear interpolation.
    pos_embed: Embedding,
    /// Half of head_dim — used as the rotary dimension. E.g. 32 for head_dim=64.
    rotary_dim: i32,
    /// Rotary base frequency (10000.0 for Qwen3.5 VL).
    rotary_theta: f32,
    blocks: Vec<VitBlock>,
    merger: PatchMerger,
    deepstack_mergers: Vec<(usize, PatchMerger)>,
    hidden_size: i32,
    /// Square root of `num_position_embeddings`, e.g. 48 for 2304 embeddings.
    num_grid_per_side: i32,
    spatial_merge_size: i32,
    reference_position_linspace: bool,
}

/// Main visual embedding plus the intermediate DeepStack features injected
/// into the first language-model layers by Qwen3-VL.
pub struct VisionTowerOutput {
    pub pooled: Array,
    pub deepstack: Vec<Array>,
}

#[cfg(test)]
pub(crate) fn init_test_metallib() {
    static METALLIB: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    METALLIB.get_or_init(|| {
        let metallib = std::path::PathBuf::from(
            std::env::var("MLX_DIR").expect("MLX_DIR must point to the local MLX install"),
        )
        .join("lib/mlx.metallib");
        mlx::metal::set_metallib_path(
            metallib
                .to_str()
                .expect("MLX_DIR/lib/mlx.metallib must be UTF-8"),
        )
        .expect("load MLX metallib");
    });
}

/// Conservative estimate of a Qwen3.5 vision tower's weight bytes: the
/// vision stack of the MLX VL checkpoints is bf16 (also under 4-bit text
/// weights), so it is budgeted at 2 bytes per parameter.
pub fn approx_weight_bytes(cfg: &VisionConfig) -> usize {
    let h = cfg.hidden_size as usize;
    let depth = cfg.depth as usize;
    let inter = cfg.intermediate_size as usize;
    let out_h = cfg.out_hidden_size as usize;
    let patch = cfg.patch_size as usize;
    let temporal = cfg.temporal_patch_size as usize;
    let in_channels = cfg.in_channels as usize;
    let pos = cfg.num_position_embeddings as usize;
    let merge = cfg.spatial_merge_size as usize;
    let merge_hidden = merge * merge * h;

    let patch_embed = h * temporal * patch * patch * in_channels + h;
    let pos_embed = pos * h;
    let block =
        2 * h + (3 * h * h + 3 * h) + (h * h + h) + 2 * h + (inter * h + inter) + (h * inter + h);
    let blocks = depth * block;
    let merger = 2 * h + merge_hidden * merge_hidden + merge_hidden + out_h * merge_hidden + out_h;

    2 * (patch_embed + pos_embed + blocks + merger)
}

/// A model's vision tower: loaded with the model when its loader retained
/// the `vision_tower.*` tensors, or recorded with its checkpoint so it can be
/// loaded on first use when the serving path left it out
/// ([`crate::core::Loader::drop_vision_tower`]). Once loaded it stays
/// resident.
pub struct VisionSlot {
    tower: std::sync::OnceLock<VisionTower>,
    deferred: Option<(std::path::PathBuf, VisionConfig)>,
    numerics: VisionNumerics,
}

/// Arithmetic a model asks its vision tower to use. The tower holds no
/// knowledge of which model owns it; each model chooses its numerics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionNumerics {
    /// The tower's own kernels: padded fused attention, fused rotary and
    /// fast GELU where the device allows them.
    Default,
    /// The pinned reference arithmetic: D72 -> D80 fused attention geometry,
    /// reference GELU, linspace position interpolation and the reference
    /// patch convolution. For models whose language graph amplifies small
    /// BF16 image perturbations.
    PinnedReference,
}

impl VisionSlot {
    /// No vision encoder (a text-only checkpoint).
    pub fn none() -> Self {
        Self {
            tower: std::sync::OnceLock::new(),
            deferred: None,
            numerics: VisionNumerics::Default,
        }
    }

    /// The tower of a checkpoint with `cfg` (`None` for text-only models):
    /// built now when `loader` retained its tensors, deferred otherwise.
    /// `numerics` is the owning model's choice of tower arithmetic.
    pub fn from_loader(
        loader: &crate::core::Loader,
        cfg: Option<&VisionConfig>,
        numerics: VisionNumerics,
    ) -> Result<Self> {
        let Some(cfg) = cfg else {
            return Ok(Self::none());
        };
        let tower = std::sync::OnceLock::new();
        if loader.contains("vision_tower.patch_embed.proj.weight") {
            let _ = tower.set(Self::load_tower(loader, cfg, numerics)?);
            return Ok(Self {
                tower,
                deferred: None,
                numerics,
            });
        }
        Ok(Self {
            tower,
            deferred: Some((loader.model_dir().to_path_buf(), cfg.clone())),
            numerics,
        })
    }

    fn load_tower(
        loader: &crate::core::Loader,
        cfg: &VisionConfig,
        numerics: VisionNumerics,
    ) -> Result<VisionTower> {
        let mut tower = VisionTower::from_loader(loader, cfg)?;
        if numerics == VisionNumerics::PinnedReference {
            for block in &mut tower.blocks {
                block.preserve_attention_geometry();
            }
            tower.merger.preserve_reference_gelu();
            tower.reference_position_linspace = true;
            tower.patch_embed.preserve_reference_convolution();
        }
        Ok(tower)
    }

    /// The resident tower, if loaded.
    pub fn get(&self) -> Option<&VisionTower> {
        self.tower.get()
    }

    /// Whether the checkpoint has a vision encoder (loaded or deferred).
    pub fn available(&self) -> bool {
        self.tower.get().is_some() || self.deferred.is_some()
    }

    /// Loads a deferred tower from its checkpoint (only its tensors are read)
    /// on the calling thread, whose stream then owns every derived weight.
    /// Returns `true` when this call loaded it, `false` when it was resident.
    /// `on_loaded` sees the loader whose tensors the new tower holds, before
    /// the loader is dropped.
    pub fn load_deferred(&self, on_loaded: &dyn Fn(&crate::core::Loader)) -> Result<bool> {
        if self.tower.get().is_some() {
            return Ok(false);
        }
        let (model_dir, cfg) = self
            .deferred
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("model has no vision encoder"))?;
        let loader = crate::core::Loader::open_vision(model_dir)?;
        let tower = Self::load_tower(&loader, cfg, self.numerics)?;
        // A concurrent load that won keeps its tower; this one is dropped.
        let loaded = self.tower.set(tower).is_ok();
        if loaded {
            on_loaded(&loader);
        }
        Ok(loaded)
    }
}

impl VisionTower {
    /// Construct VisionTower by loading all sub-module weights from `loader`.
    ///
    /// The source must retain `vision_tower.*` tensor keys.
    pub fn from_loader(loader: &(impl WeightSource + ?Sized), cfg: &VisionConfig) -> Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_heads;
        let patch_embed =
            PatchEmbed::from_loader(loader, "vision_tower.patch_embed.proj", cfg.hidden_size)?;
        let pos_embed = Embedding::from_loader(loader, "vision_tower.pos_embed")?;
        let mut blocks = Vec::with_capacity(cfg.depth as usize);
        for i in 0..cfg.depth {
            blocks.push(VitBlock::from_loader(
                loader,
                &format!("vision_tower.blocks.{i}"),
                cfg.num_heads,
                head_dim,
            )?);
        }
        let merger =
            PatchMerger::from_loader(loader, "vision_tower.merger", cfg.spatial_merge_size)?;
        // Qwen3-VL checkpoints carry DeepStack mergers, while Qwen3.5's
        // vision model inherits the config field but removes those modules.
        // Key off the actual checkpoint rather than the shared config alone.
        let mut deepstack_mergers = Vec::new();
        if loader.contains("vision_tower.deepstack_merger_list.0.norm.weight") {
            deepstack_mergers.reserve(cfg.deepstack_visual_indexes.len());
            for (merger_index, &block_index) in cfg.deepstack_visual_indexes.iter().enumerate() {
                if block_index < 0 || block_index >= cfg.depth {
                    return Err(anyhow::anyhow!(
                        "vision DeepStack block index {block_index} is outside 0..{}",
                        cfg.depth
                    ));
                }
                deepstack_mergers.push((
                    block_index as usize,
                    PatchMerger::from_loader_postshuffle(
                        loader,
                        &format!("vision_tower.deepstack_merger_list.{merger_index}"),
                        cfg.spatial_merge_size,
                    )?,
                ));
            }
        }
        let num_grid_per_side = (cfg.num_position_embeddings as f64).sqrt() as i32;
        Ok(Self {
            patch_embed,
            pos_embed,
            rotary_dim: head_dim / 2,
            rotary_theta: 10_000.0,
            blocks,
            merger,
            deepstack_mergers,
            hidden_size: cfg.hidden_size,
            num_grid_per_side,
            spatial_merge_size: cfg.spatial_merge_size,
            reference_position_linspace: false,
        })
    }

    /// Returns the number of ViT blocks in the tower (e.g. 24 for Qwen3.5-VL).
    pub fn depth(&self) -> i32 {
        self.blocks.len() as i32
    }

    /// Number of intermediate visual features produced for language-model
    /// DeepStack injection. Qwen3.5 checkpoints legitimately report zero.
    pub fn deepstack_feature_count(&self) -> usize {
        self.deepstack_mergers.len()
    }

    /// Full forward pass through the vision tower.
    ///
    /// `pixel_values`: pre-processed patches, shape `[N, T, C, H, W]`.
    /// `grid_thw`: per-image `(temporal, height, width)` grid dimensions.
    ///
    /// Returns merged patch features, shape `[total_patches / m², out_hidden]`.
    pub fn forward(&self, pixel_values: &Array, grid_thw: &[(i32, i32, i32)]) -> Result<Array> {
        Ok(self.forward_with_deepstack(pixel_values, grid_thw)?.pooled)
    }

    /// Full visual forward pass including the intermediate DeepStack merger
    /// outputs required by Qwen3-VL image-conditioned text encoding.
    pub fn forward_with_deepstack(
        &self,
        pixel_values: &Array,
        grid_thw: &[(i32, i32, i32)],
    ) -> Result<VisionTowerOutput> {
        let mut x = self.patch_embed.forward(pixel_values)?;
        dump_tensor("01_patch_embed_out", &x);

        x = self.add_learned_pos_embed(&x, grid_thw)?;
        dump_tensor("03_after_pos_embed", &x);

        let freqs = self.compute_rotary_pos_emb(grid_thw)?;
        dump_tensor("04_rotary_freqs", &freqs);
        let rotary = VisionRotary::new(&freqs)?;

        let cu_seqlens: Vec<i32> = {
            let mut v = vec![0_i32];
            let mut total = 0_i32;
            for (t, h, w) in grid_thw {
                total += t * h * w;
                v.push(total);
            }
            v
        };
        let mut deepstack = Vec::with_capacity(self.deepstack_mergers.len());
        for (i, blk) in self.blocks.iter().enumerate() {
            let prefix = format!("{:02}_block_{:02}", 5 + i, i);
            x = blk.forward_with_name_prefix(&x, &rotary, &cu_seqlens, &prefix)?;
            dump_tensor(&format!("{prefix}_out"), &x);
            if let Some((_, merger)) = self
                .deepstack_mergers
                .iter()
                .find(|(block_index, _)| *block_index == i)
            {
                deepstack.push(merger.forward(&x)?);
            }
        }
        let pooled = self.merger.forward(&x)?;
        dump_tensor("29_merger_out", &pooled);
        Ok(VisionTowerOutput { pooled, deepstack })
    }

    /// Add learned positional embedding to patch features via bilinear interpolation.
    ///
    /// For each grid (t, h, w), bilinearly interpolates the `[num_grid_per_side²,
    /// hidden]` embedding table to the target (h, w) size, tiles over t frames,
    /// then reorders patches into spatial-merge-block-consecutive order via a
    /// reshape + transpose matching the 2×2 spatial merge layout.
    fn add_learned_pos_embed(&self, x: &Array, grid_thw: &[(i32, i32, i32)]) -> Result<Array> {
        let num_g = self.num_grid_per_side; // e.g. 48

        // Collect bilinear-interpolation indices and weights across all grids.
        // For each corner (top-left, top-right, bottom-left, bottom-right) we
        // accumulate flat indices into the [num_g*num_g, hidden] table.
        // Use i64 for the sum to avoid i32 overflow on adversarial multi-image
        // inputs (audit ref A11). Single-image Qwen3.5-VL caps at
        // MAX_PIXELS = 14*14*4*1280 → total_hw ≤ 3920, so 1M is a comfortable
        // upper bound even for many-image P7 expansions.
        let total_hw_i64: i64 = grid_thw
            .iter()
            .map(|(_, h, w)| (*h as i64) * (*w as i64))
            .sum();
        const MAX_TOTAL_HW: i64 = 1_000_000;
        if total_hw_i64 > MAX_TOTAL_HW {
            return Err(anyhow::anyhow!(
                "add_learned_pos_embed: total_hw {total_hw_i64} exceeds MAX_TOTAL_HW {MAX_TOTAL_HW}"
            ));
        }
        let total_hw = total_hw_i64 as i32;
        let mut idx = [
            Vec::<i32>::with_capacity(total_hw as usize),
            Vec::<i32>::with_capacity(total_hw as usize),
            Vec::<i32>::with_capacity(total_hw as usize),
            Vec::<i32>::with_capacity(total_hw as usize),
        ];
        let mut wgt = [
            Vec::<f32>::with_capacity(total_hw as usize),
            Vec::<f32>::with_capacity(total_hw as usize),
            Vec::<f32>::with_capacity(total_hw as usize),
            Vec::<f32>::with_capacity(total_hw as usize),
        ];

        for &(_t, h, w) in grid_thw {
            // linspace(0, num_g-1, h) and linspace(0, num_g-1, w)
            // MLX linspace divides the index before multiplying by the endpoint.
            // Multiplying first can round interpolation weights across a BF16 boundary.
            let h_idxs: Vec<f32> = if self.reference_position_linspace {
                ops::constructors::linspace(0.0, (num_g - 1) as f64, h, mlx::Dtype::Float32)?
                    .to_vec()?
            } else if h == 1 {
                vec![0.0_f32]
            } else {
                (0..h)
                    .map(|i| i as f32 * (num_g - 1) as f32 / (h - 1) as f32)
                    .collect()
            };
            let w_idxs: Vec<f32> = if self.reference_position_linspace {
                ops::constructors::linspace(0.0, (num_g - 1) as f64, w, mlx::Dtype::Float32)?
                    .to_vec()?
            } else if w == 1 {
                vec![0.0_f32]
            } else {
                (0..w)
                    .map(|i| i as f32 * (num_g - 1) as f32 / (w - 1) as f32)
                    .collect()
            };

            let h_floor: Vec<i32> = h_idxs.iter().map(|v| *v as i32).collect();
            let w_floor: Vec<i32> = w_idxs.iter().map(|v| *v as i32).collect();
            let h_ceil: Vec<i32> = h_floor.iter().map(|&v| (v + 1).min(num_g - 1)).collect();
            let w_ceil: Vec<i32> = w_floor.iter().map(|&v| (v + 1).min(num_g - 1)).collect();

            let dh: Vec<f32> = h_idxs
                .iter()
                .zip(h_floor.iter())
                .map(|(v, &f)| v - f as f32)
                .collect();
            let dw: Vec<f32> = w_idxs
                .iter()
                .zip(w_floor.iter())
                .map(|(v, &f)| v - f as f32)
                .collect();

            let base_h: Vec<i32> = h_floor.iter().map(|&v| v * num_g).collect();
            let base_h_ceil: Vec<i32> = h_ceil.iter().map(|&v| v * num_g).collect();

            // Bilinear corners: iterate all (row, col) pairs in row-major order
            for r in 0..h as usize {
                for c in 0..w as usize {
                    idx[0].push(base_h[r] + w_floor[c]); // top-left
                    idx[1].push(base_h[r] + w_ceil[c]); // top-right
                    idx[2].push(base_h_ceil[r] + w_floor[c]); // bottom-left
                    idx[3].push(base_h_ceil[r] + w_ceil[c]); // bottom-right

                    wgt[0].push((1.0 - dh[r]) * (1.0 - dw[c]));
                    wgt[1].push((1.0 - dh[r]) * dw[c]);
                    wgt[2].push(dh[r] * (1.0 - dw[c]));
                    wgt[3].push(dh[r] * dw[c]);
                }
            }
        }

        // Build idx_tensor [4, total_hw] and weight_tensor [4, total_hw]
        let total = total_hw as usize;
        let idx_flat: Vec<i32> = idx[0]
            .iter()
            .chain(idx[1].iter())
            .chain(idx[2].iter())
            .chain(idx[3].iter())
            .copied()
            .collect();
        let idx_tensor: Array = (idx_flat.as_slice(), &[4_i32, total as i32][..]).try_into()?;

        let wgt_flat: Vec<f32> = wgt[0]
            .iter()
            .chain(wgt[1].iter())
            .chain(wgt[2].iter())
            .chain(wgt[3].iter())
            .copied()
            .collect();
        let wgt_tensor: Array = (wgt_flat.as_slice(), &[4_i32, total as i32][..]).try_into()?;
        // Cast weights to pos_embed dtype (bfloat16 for this model)
        let pe_dtype = self.pos_embed.output_dtype();
        let wgt_tensor = ops::cast::astype(&wgt_tensor, pe_dtype)?;
        let idx_tensor_i32 = ops::cast::astype(&idx_tensor, mlx::Dtype::Int32)?;

        // Look up pos_embed at each corner index: take(pe_w, idx_tensor_i32.reshape(-1), 0)
        // idx_tensor_i32 is [4, total_hw]; flatten to [4*total_hw], take, reshape back
        let flat_idx = idx_tensor_i32.reshape(&[4 * total as i32][..])?;
        // take requires uint32 indices
        let flat_idx_u32 = ops::cast::astype(&flat_idx, mlx::Dtype::Uint32)?;
        let gathered_flat = self.pos_embed.forward(&flat_idx_u32)?;
        // gathered_flat: [4*total, hidden]
        let gathered = gathered_flat.reshape(&[4_i32, total as i32, self.hidden_size][..])?;
        // gathered: [4, total_hw, hidden]

        // Weighted sum: gathered * wgt_tensor[:, :, None] → bilinear interpolated
        let wgt_bc = ops::shape::expand_dims(&wgt_tensor, &[2][..])?; // [4, total_hw, 1]
        let weighted = &gathered * &wgt_bc; // [4, total_hw, hidden]

        // Sum over 4 corners → [total_hw, hidden]
        // Use sequential addition (((c0+c1)+c2)+c3) to match mlx-vlm's Python:
        //   `patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]`
        // which evaluates left-to-right.  In bfloat16, the paired form
        // `(c0+c1) + (c2+c3)` can differ by 1 ULP from the sequential form,
        // and those differences propagate and amplify through 24 ViT blocks.
        let corner_parts = ops::shape::split_n(&weighted, 4, 0)?;
        let c0 = ops::shape::squeeze(&corner_parts[0], &[0][..])?;
        let c1 = ops::shape::squeeze(&corner_parts[1], &[0][..])?;
        let c2 = ops::shape::squeeze(&corner_parts[2], &[0][..])?;
        let c3 = ops::shape::squeeze(&corner_parts[3], &[0][..])?;
        let patch_pos_embeds = &(&(&c0 + &c1) + &c2) + &c3; // [total_hw, hidden]

        // For each grid, permute patches so that within each 2×2 merged block
        // the 4 sub-patches are consecutive (spatial-merge-block order).
        // Reshape, transpose axes (0,1,3,2,4,5), then flatten.
        let m = self.spatial_merge_size; // 2
        let hidden = self.hidden_size;
        let mut pieces: Vec<Array> = Vec::with_capacity(grid_thw.len());
        let mut offset: i32 = 0;

        for &(t, h, w) in grid_thw {
            let hw = h * w;
            // Slice this grid's embeddings from the flat buffer
            let pe = ops::slice(
                &patch_pos_embeds,
                &[offset, 0][..],
                &[offset + hw, hidden][..],
            )?; // [hw, hidden]

            // Tile over temporal frames (mx.tile(pe, (t,1)) == repeat along axis=0)
            let pe = if t > 1 {
                ops::shape::repeat(&pe, t, 0)?
            } else {
                pe
            };

            // Reorder into spatial-merge-block order:
            // reshape → [t, h/m, m, w/m, m, hidden]
            // transpose → [t, h/m, w/m, m, m, hidden] (axes: 0,1,3,2,4,5)
            // reshape → [-1, hidden]
            let pe = pe.reshape(&[t, h / m, m, w / m, m, hidden][..])?;
            let pe = ops::shape::transpose_axes(&pe, &[0_i32, 1, 3, 2, 4, 5][..])?;
            let thw = t * h * w;
            let pe = pe.reshape(&[thw, hidden][..])?;

            pieces.push(pe);
            offset += hw;
        }

        // Concatenate across all grids → [total_tokens, hidden]
        let refs: Vec<&Array> = pieces.iter().collect();
        let pos_embed_all = ops::concatenate(&refs, 0)?;
        dump_tensor("02_pos_embed_contrib", &pos_embed_all);

        // Add to patch features without downcasting the patch-embed activations,
        // as mlx-vlm performs `hidden_states + pos_embeds` directly: MLX
        // promotion decides the block input dtype (bf16 for the bf16 Qwen3.5 and
        // Qwen3.6 towers, whose patch projection and positional table are bf16).
        let result = x + &pos_embed_all;
        Ok(result)
    }

    /// Compute rotary positional embeddings for the given grid layout.
    ///
    /// For each grid (t, h, w) with `merge_size = 2`:
    ///   - Builds a 2D position index grid of shape `[merged_h, merged_w, 2, 2]`
    ///     where each entry carries its (row, col) absolute position in the
    ///     full patch grid.
    ///   - Flattens to `[merged_h * merged_w * 4, 2]` coordinate pairs.
    ///   - Looks up `freq_table[row]` and `freq_table[col]` and concatenates
    ///     along dim=-1 to yield `[tokens_this_grid, rotary_dim]`.
    ///
    /// Returns `[total_patches, rotary_dim]` float32. `rotary_dim = head_dim / 2`.
    fn compute_rotary_pos_emb(&self, grid_thw: &[(i32, i32, i32)]) -> Result<Array> {
        let merge_size = self.spatial_merge_size; // 2

        // Max H or W across all grids — determines freq table length.
        let max_hw: i32 = grid_thw
            .iter()
            .flat_map(|&(_t, h, w)| [h, w])
            .max()
            .unwrap_or(1);

        // freq_table: [max_hw, rotary_dim/2] — half-dim table for one spatial axis.
        // `rotary_dim = head_dim/2` and `build_rotary_freqs(seqlen, dim, theta)`
        // returns [seqlen, dim/2]. To get [max_hw, rotary_dim/2]:
        //   build_rotary_freqs(max_hw, rotary_dim*2, theta) gives [max_hw, rotary_dim].
        // Wait — let's be precise:
        //   mlx-vlm: VisionRotaryEmbedding(dim = head_dim//2 = rotary_dim)
        //   its __call__: inv_freq length = dim/2 = rotary_dim/2
        //                 freq_table shape = [seqlen, rotary_dim/2]
        //   Our build_rotary_freqs(seqlen, dim, theta) returns [seqlen, dim/2].
        //   So build_rotary_freqs(max_hw, rotary_dim*2, theta) gives [max_hw, rotary_dim].
        // No wait: we want [max_hw, rotary_dim/2]:
        //   build_rotary_freqs(max_hw, rotary_dim, theta) gives [max_hw, rotary_dim/2].
        //   Then h_emb [tokens, rotary_dim/2] concat w_emb [tokens, rotary_dim/2]
        //   = [tokens, rotary_dim]. That matches.
        let freq_table = build_rotary_freqs(max_hw, self.rotary_dim, self.rotary_theta)?;
        // freq_table: [max_hw, rotary_dim/2]

        // Build row/col position indices for all grids, then gather from freq_table.
        let mut all_h_emb: Vec<Array> = Vec::with_capacity(grid_thw.len());
        let mut all_w_emb: Vec<Array> = Vec::with_capacity(grid_thw.len());

        for &(num_frames, height, width) in grid_thw {
            let merged_h = height / merge_size;
            let merged_w = width / merge_size;
            // Total tokens for this grid = num_frames * height * width
            let tokens_this = num_frames * height * width;

            // Build row_idx and col_idx each of shape [merged_h * merged_w * 4].
            // Index order (C-contiguous across (block_row, block_col, intra_row, intra_col)):
            //   row_pos(br, bc, ir, ic) = br * merge_size + ir
            //   col_pos(br, bc, ir, ic) = bc * merge_size + ic
            let inner = (merged_h * merged_w * merge_size * merge_size) as usize;
            let mut row_pos: Vec<i32> = Vec::with_capacity(inner);
            let mut col_pos: Vec<i32> = Vec::with_capacity(inner);

            for br in 0..merged_h {
                for bc in 0..merged_w {
                    for ir in 0..merge_size {
                        for ic in 0..merge_size {
                            row_pos.push(br * merge_size + ir);
                            col_pos.push(bc * merge_size + ic);
                        }
                    }
                }
            }

            // If multi-frame, tile the per-frame coords for each frame
            // (num_frames > 1 case: tile coords num_frames times).
            let (row_pos, col_pos) = if num_frames > 1 {
                let r_tiled: Vec<i32> = row_pos
                    .iter()
                    .cycle()
                    .take(tokens_this as usize)
                    .copied()
                    .collect();
                let c_tiled: Vec<i32> = col_pos
                    .iter()
                    .cycle()
                    .take(tokens_this as usize)
                    .copied()
                    .collect();
                (r_tiled, c_tiled)
            } else {
                (row_pos, col_pos)
            };

            let n = tokens_this as usize;
            let row_arr: Array = (row_pos.as_slice(), &[n as i32][..]).try_into()?;
            let col_arr: Array = (col_pos.as_slice(), &[n as i32][..]).try_into()?;

            // Take from freq_table: h_emb = freq_table[row_arr], shape [n, rotary_dim/2]
            // `take` requires uint32 indices.
            let row_u32 = ops::cast::astype(&row_arr, mlx::Dtype::Uint32)?;
            let col_u32 = ops::cast::astype(&col_arr, mlx::Dtype::Uint32)?;
            let h_emb = ops::indexing::take(&freq_table, &row_u32, 0)?;
            let w_emb = ops::indexing::take(&freq_table, &col_u32, 0)?;

            all_h_emb.push(h_emb);
            all_w_emb.push(w_emb);
        }

        // Concat all grids: h_emb [total, rotary_dim/2], w_emb [total, rotary_dim/2]
        let h_refs: Vec<&Array> = all_h_emb.iter().collect();
        let w_refs: Vec<&Array> = all_w_emb.iter().collect();
        let h_all = ops::concatenate(&h_refs, 0)?;
        let w_all = ops::concatenate(&w_refs, 0)?;

        // Concat h + w → [total, rotary_dim]
        ops::concatenate(&[&h_all, &w_all], 1).map_err(anyhow::Error::from)
    }
}

/// Vision rotary frequency table: `freqs[s, i] = s * (1 / theta^(2i/dim))`,
/// `i ∈ [0, dim/2)`. Output shape: `[seqlen, dim/2]`.
pub fn build_rotary_freqs(seqlen: i32, dim: i32, theta: f32) -> Result<Array> {
    use mlx::ops;

    let half = dim / 2;

    let exponents: Vec<f32> = (0..half).map(|i| (2 * i) as f32 / dim as f32).collect();
    let exponents_arr: Array = (exponents.as_slice(), &[half][..])
        .try_into()
        .map_err(|e| anyhow::anyhow!("build_rotary_freqs: exponents Array: {e}"))?;

    let theta_arr: Array = (&[theta][..], ())
        .try_into()
        .map_err(|e| anyhow::anyhow!("build_rotary_freqs: theta Array: {e}"))?;
    let theta_pow = ops::power(&theta_arr, &exponents_arr)?;
    let inv_freq = ops::reciprocal(&theta_pow)?;

    let seq: Vec<f32> = (0..seqlen).map(|i| i as f32).collect();
    let seq_arr: Array = (seq.as_slice(), &[seqlen][..])
        .try_into()
        .map_err(|e| anyhow::anyhow!("build_rotary_freqs: seq Array: {e}"))?;
    let seq2 = ops::shape::reshape(&seq_arr, &[seqlen, 1][..])?;
    let inv2 = ops::shape::reshape(&inv_freq, &[1, half][..])?;

    Ok(&seq2 * &inv2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Loader;

    #[test]
    fn rotary_pos_emb_shape() {
        init_test_metallib();
        let freqs = build_rotary_freqs(8, 32, 10000.0).unwrap();
        assert_eq!(freqs.shape().as_slice(), &[8, 16]); // dim/2 = 16 entries
    }

    #[test]
    fn rotary_pos_emb_values_match_mlx_vlm() {
        init_test_metallib();
        let freqs = build_rotary_freqs(4, 32, 10000.0).unwrap();
        let v: Vec<f32> = freqs.to_vec().unwrap();
        let expected_1_1 = 1.0_f32 / 10000.0_f32.powf(2.0 / 32.0);
        assert!((v[0] - 0.0).abs() < 1e-5);
        assert!((v[16] - 1.0).abs() < 1e-5); // [1, 0]
        assert!((v[17] - expected_1_1).abs() < 1e-5); // [1, 1]
    }

    /// Load VisionTower from the real Qwen3.5-4B-MLX-4bit checkpoint and verify
    /// structural integrity (depth == 24). Requires the model on disk.
    ///
    /// Run with:
    /// ```
    /// QWEN35_MODEL=<path> cargo test -p ironmlx-lm --lib --release vision_tower_load_qwen35_4b -- --ignored
    /// ```
    #[test]
    #[ignore] // real-model heavy
    fn vision_tower_load_qwen35_4b() {
        let env = std::env::var("QWEN35_MODEL").expect("QWEN35_MODEL not set");
        let loader =
            Loader::open_multimodal(std::path::Path::new(&env)).expect("loader open_multimodal");
        let cfg = crate::models::qwen3_5::Qwen35Config::from_loader(&loader).expect("Qwen35Config");
        let vc = cfg.vision_config.expect("vision_config present");
        let tower = VisionTower::from_loader(&loader, &vc).expect("VisionTower::from_loader");
        assert_eq!(tower.depth(), vc.depth);
    }
}
