//! Muse Glimmer's vision tower: patches in raster order, bilinear positions,
//! 2D RoPE, and blocks that attend inside square windows or to the whole
//! image, followed by a 2x2 channel-major merge and the text projection.
use super::{
    config::{VisionConfig, VisionLayerKind},
    ops::*,
};
use crate::core::Loader;
use crate::nn::{LayerNorm, Linear};
use anyhow::{ensure, Result};
use mlx::ops::indexing;
use mlx::{Array, Dtype, StreamOrDevice};

struct Block {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    windowed: bool,
}

pub(super) struct VisionTower {
    config: VisionConfig,
    patch: Linear,
    positions: Array,
    norm_pre: LayerNorm,
    norm_post: LayerNorm,
    blocks: Vec<Block>,
    adapter1: Linear,
    adapter2: Linear,
    projection: Linear,
    /// Epsilon of the final norm, the text model's.
    output_eps: f32,
    dtype: Dtype,
}

/// Same-sized windows that follow each other in [`Layout::order`].
struct WindowGroup {
    windows: i32,
    patches: i32,
}

/// How one image's patches are ordered for attention.
struct Layout {
    /// Raster index of the patch at each position.
    order: Vec<i32>,
    /// Position of each merged token's patches, block by block.
    merge: Vec<i32>,
    groups: Vec<WindowGroup>,
}

impl Layout {
    /// Patches window by window. Windows cut short by the right or bottom
    /// edge are grouped by size, so that each group is one attention batch.
    fn new(rows: i32, cols: i32, window: i32, merge: i32) -> Self {
        let bands = |len: i32| {
            let whole = len / window * window;
            [(0, whole, window), (whole, len, len - whole)]
        };
        let mut order = Vec::with_capacity((rows * cols) as usize);
        let mut groups = Vec::new();
        for (top, bottom, height) in bands(rows) {
            for (left, right, width) in bands(cols) {
                if top == bottom || left == right {
                    continue;
                }
                groups.push(WindowGroup {
                    windows: (bottom - top) / height * ((right - left) / width),
                    patches: height * width,
                });
                for y in (top..bottom).step_by(height as usize) {
                    for x in (left..right).step_by(width as usize) {
                        for row in y..y + height {
                            order.extend((x..x + width).map(|col| row * cols + col));
                        }
                    }
                }
            }
        }
        let mut position = vec![0; order.len()];
        for (at, raster) in order.iter().enumerate() {
            position[*raster as usize] = at as i32;
        }
        let mut merged = Vec::with_capacity(order.len());
        for y in (0..rows).step_by(merge as usize) {
            for x in (0..cols).step_by(merge as usize) {
                for row in y..y + merge {
                    merged.extend((x..x + merge).map(|col| position[(row * cols + col) as usize]));
                }
            }
        }
        Self {
            order,
            merge: merged,
            groups,
        }
    }
}

fn index_array(values: &[i32]) -> Result<Array> {
    Ok((values, &[values.len() as i32][..]).try_into()?)
}

impl VisionTower {
    pub(super) fn load(loader: &Loader, c: &VisionConfig, output_eps: f32) -> Result<Self> {
        let p = "vision_tower";
        let blocks = c
            .layer_types
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let linear =
                    |name: &str| Linear::from_loader(loader, &format!("{p}.layers.{i}.{name}"));
                // The blocks' own norms use a fixed epsilon.
                let norm = |name: &str| {
                    LayerNorm::from_loader(loader, &format!("{p}.layers.{i}.{name}"), 1e-5)
                };
                Ok(Block {
                    q: linear("attn.q_proj")?,
                    k: linear("attn.k_proj")?,
                    v: linear("attn.v_proj")?,
                    o: linear("attn.proj")?,
                    fc1: linear("mlp.fc1")?,
                    fc2: linear("mlp.fc2")?,
                    norm1: norm("norm1")?,
                    norm2: norm("norm2")?,
                    windowed: *kind == VisionLayerKind::WindowAttention,
                })
            })
            .collect::<Result<_>>()?;
        let norm =
            |name: &str| LayerNorm::from_loader(loader, &format!("{p}.{name}"), c.layer_norm_eps);
        let patch_name = format!("{p}.patch_embedder.patch_embedding");
        Ok(Self {
            patch: Linear::from_loader(loader, &patch_name)?,
            positions: loader
                .tensor(&format!(
                    "{p}.patch_embedder.position_embedding_table.weight"
                ))?
                .clone(),
            norm_pre: norm("ln_pre")?,
            norm_post: norm("ln_post")?,
            blocks,
            adapter1: Linear::from_loader(loader, "vision_adapter.fc1")?,
            adapter2: Linear::from_loader(loader, "vision_adapter.fc2")?,
            projection: Linear::from_loader(loader, "vision_projection")?,
            output_eps,
            dtype: loader.tensor(&format!("{patch_name}.weight"))?.dtype(),
            config: c.clone(),
        })
    }

    /// The position table resampled to a `rows`x`cols` grid (bilinear, pixel
    /// centers aligned, zeros outside the table), in raster order.
    fn position_embeddings(&self, rows: i32, cols: i32, t: StreamOrDevice) -> Result<Array> {
        let side = self.config.pos_emb_height;
        let axis = |len: i32| -> Vec<[(i32, f32); 2]> {
            (0..len)
                .map(|i| {
                    let at = (i as f32 + 0.5) * side as f32 / len as f32 - 0.5;
                    let low = at.floor();
                    [low, low + 1.0].map(|tap| {
                        let inside = tap >= 0.0 && tap < side as f32;
                        let weight = if inside { 1.0 - (at - tap).abs() } else { 0.0 };
                        ((tap as i32).clamp(0, side - 1), weight)
                    })
                })
                .collect()
        };
        // Without `use_ij_pos_encoding` the grid is laid out transposed.
        let (outer, inner) = if self.config.use_ij_pos_encoding {
            (axis(rows), axis(cols))
        } else {
            (axis(cols), axis(rows))
        };
        let n = rows * cols;
        let mut taps = Vec::with_capacity(4 * n as usize);
        let mut weights = Vec::with_capacity(4 * n as usize);
        for y in &outer {
            for x in &inner {
                for (row, wy) in y {
                    for (col, wx) in x {
                        taps.push(row * side + col);
                        weights.push(wy * wx);
                    }
                }
            }
        }
        let taps: Array = (taps.as_slice(), &[n, 4][..]).try_into()?;
        let weights: Array = (weights.as_slice(), &[n, 4, 1][..]).try_into()?;
        Ok(indexing::take_on(&self.positions, &taps, 0, t)?
            .astype_on(Dtype::Float32, t)?
            .try_mul_on(&weights, t)?
            .sum_on(1, false, t)?)
    }

    /// `cos` and `sin` of every patch's rotary angles, `[N, 1, head_dim / 2]`:
    /// the column's frequencies, then the row's, both counted from one.
    fn rotary_angles(&self, order: &[i32], cols: i32) -> Result<(Array, Array)> {
        let quarter = self.config.hidden_size / self.config.num_attention_heads / 4;
        let frequencies: Vec<f32> = (0..quarter)
            .map(|i| {
                1.0 / self
                    .config
                    .rope_parameters
                    .rope_theta
                    .powf(i as f32 / quarter as f32)
            })
            .collect();
        let mut cos = Vec::with_capacity(order.len() * 2 * quarter as usize);
        let mut sin = Vec::with_capacity(cos.capacity());
        for raster in order {
            for position in [raster % cols + 1, raster / cols + 1] {
                for frequency in &frequencies {
                    let angle = position as f32 * frequency;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        let shape = [order.len() as i32, 1, 2 * quarter];
        Ok((
            (cos.as_slice(), &shape[..]).try_into()?,
            (sin.as_slice(), &shape[..]).try_into()?,
        ))
    }

    /// Text embeddings `[rows * cols / merge^2, text hidden]` of one image
    /// whose `pixels` are `[rows * cols, 3 * patch * patch]`.
    pub(super) fn forward(
        &self,
        pixels: &Array,
        rows: i32,
        cols: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let c = &self.config;
        let n = rows * cols;
        ensure!(
            rows > 0
                && cols > 0
                && rows % c.merge_size == 0
                && cols % c.merge_size == 0
                && pixels.shape().as_slice() == [n, 3 * c.patch_size * c.patch_size],
            "Muse Glimmer image does not match its patch grid"
        );
        let layout = Layout::new(rows, cols, c.pos_emb_height, c.merge_size);
        // A still image fills every frame of a patch.
        let frames = vec![pixels; c.patch_temporal as usize];
        let patches = cat(&frames, 1, t)?.astype_on(self.dtype, t)?;
        let embedded = self
            .patch
            .forward_on(&patches, t)?
            .astype_on(Dtype::Float32, t)?
            .try_add_on(&self.position_embeddings(rows, cols, t)?, t)?;
        let mut hidden = indexing::take_on(
            &self.norm_pre.forward_on(&embedded, t)?,
            &index_array(&layout.order)?,
            0,
            t,
        )?;
        // The residual stream stays in fp32: rounding it in every block costs
        // most of the precision and saves no time.
        let (cos, sin) = self.rotary_angles(&layout.order, cols)?;
        for block in &self.blocks {
            let attended = self.attend(
                block,
                &block
                    .norm1
                    .forward_on(&hidden, t)?
                    .astype_on(self.dtype, t)?,
                &layout,
                (&cos, &sin),
                t,
            )?;
            hidden = hidden.try_add_on(&attended, t)?;
            let normed = block
                .norm2
                .forward_on(&hidden, t)?
                .astype_on(self.dtype, t)?;
            let inner = block.fc1.forward_on(&normed, t)?;
            hidden = hidden.try_add_on(&block.fc2.forward_on(&gelu(&inner, t)?, t)?, t)?;
        }
        // Each merged token interleaves its patches channel by channel.
        let area = c.merge_size * c.merge_size;
        let merged = indexing::take_on(
            &self.norm_post.forward_on(&hidden, t)?,
            &index_array(&layout.merge)?,
            0,
            t,
        )?
        .reshape_on((n / area, area, c.hidden_size), t)?
        .transpose_axes_on([0, 2, 1], t)?
        .reshape_on((n / area, c.hidden_size * area), t)?;
        let adapted = gelu(&self.adapter1.forward_on(&merged, t)?, t)?;
        let adapted = gelu(&self.adapter2.forward_on(&adapted, t)?, t)?;
        Ok(mlx::fast::rms_norm_on(
            &self.projection.forward_on(&adapted, t)?,
            None,
            self.output_eps,
            t,
        )?)
    }

    fn attend(
        &self,
        block: &Block,
        x: &Array,
        layout: &Layout,
        (cos, sin): (&Array, &Array),
        t: StreamOrDevice,
    ) -> Result<Array> {
        let n = x.shape_at(0);
        let heads = self.config.num_attention_heads;
        let d = self.config.hidden_size / heads;
        let split = |x: Array| -> Result<Array> { Ok(x.reshape_on((n, heads, d), t)?) };
        let rotate = |x: Array| -> Result<Array> {
            let y = x.astype_on(Dtype::Float32, t)?;
            let (low, high) = (slice(&y, 2, 0, d / 2, t)?, slice(&y, 2, d / 2, d, t)?);
            let first = low
                .try_mul_on(cos, t)?
                .try_sub_on(&high.try_mul_on(sin, t)?, t)?;
            let second = high
                .try_mul_on(cos, t)?
                .try_add_on(&low.try_mul_on(sin, t)?, t)?;
            Ok(cat(&[&first, &second], 2, t)?.astype_on(x.dtype(), t)?)
        };
        let q = rotate(split(block.q.forward_on(x, t)?)?)?;
        let k = rotate(split(block.k.forward_on(x, t)?)?)?;
        let v = split(block.v.forward_on(x, t)?)?;
        let whole = [WindowGroup {
            windows: 1,
            patches: n,
        }];
        let groups = if block.windowed {
            &layout.groups[..]
        } else {
            &whole
        };
        let mut start = 0;
        let mut outputs = Vec::with_capacity(groups.len());
        for group in groups {
            let end = start + group.windows * group.patches;
            let batch = |x: &Array| -> Result<Array> {
                Ok(slice(x, 0, start, end, t)?
                    .reshape_on((group.windows, group.patches, heads, d), t)?
                    .transpose_axes_on([0, 2, 1, 3], t)?)
            };
            let output = mlx::fast::scaled_dot_product_attention_on(
                &batch(&q)?,
                &batch(&k)?,
                &batch(&v)?,
                (d as f32).powf(-0.5),
                "",
                None,
                None,
                t,
            )?;
            outputs.push(
                output
                    .transpose_axes_on([0, 2, 1, 3], t)?
                    .reshape_on((end - start, heads * d), t)?,
            );
            start = end;
        }
        block
            .o
            .forward_on(&cat(&outputs.iter().collect::<Vec<_>>(), 0, t)?, t)
    }
}
