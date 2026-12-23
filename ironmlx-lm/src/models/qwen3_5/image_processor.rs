//! Pure-Rust port of HF `Qwen2VLImageProcessorFast`. See spec §4.1.
//!
//! Pipeline: decode → smart_resize → normalize → patchify.

use anyhow::{anyhow, Result};
use mlx::ops::shape::{broadcast_to, expand_dims, transpose_axes};
use mlx::Array;

const FACTOR: i32 = 32; // patch_size * spatial_merge_size = 16 * 2

/// Most pixels an image is resized to by default, whatever larger size its
/// model allows: 4096 merged image tokens (`FACTOR`² pixels each). A model's
/// own limit (Qwen3.x: 16,777,216) is what it can take, not what serving one
/// image should cost; servers override this with `--max-image-pixels`.
pub const DEFAULT_MAX_IMAGE_PIXELS: i32 = 4_194_304;

/// Pixel range an image is resized into, `[min_pixels, max_pixels]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelBounds {
    pub min_pixels: i32,
    pub max_pixels: i32,
}

impl PixelBounds {
    /// HF `Qwen2VLImageProcessor`'s range for a configuration that sets none.
    pub const PROCESSOR_DEFAULT: Self = Self {
        min_pixels: 56 * 56,
        max_pixels: 28 * 28 * 1280,
    };

    /// The range a checkpoint's `preprocessor_config.json` gives, resolved as
    /// HF `Qwen2VLImageProcessor` does: `size.shortest_edge` /
    /// `size.longest_edge` are the minimum and maximum pixel counts, top-level
    /// `min_pixels` / `max_pixels` override them, and the processor defaults
    /// fill what neither sets. The patch geometry and normalization must be
    /// the ones this processor implements.
    pub fn from_preprocessor_config(config: &serde_json::Value) -> Result<Self> {
        let int = |value: &serde_json::Value, name: &str| -> Result<Option<i32>> {
            match value {
                serde_json::Value::Null => Ok(None),
                value => value
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .map(Some)
                    .ok_or_else(|| {
                        anyhow!("preprocessor config: {name} must be a positive integer")
                    }),
            }
        };
        for (name, expected) in [
            ("patch_size", PATCH),
            ("temporal_patch_size", TEMPORAL_PATCH),
            ("merge_size", MERGE_SIZE),
        ] {
            if let Some(value) = int(&config[name], name)? {
                if value != expected {
                    return Err(anyhow!(
                        "preprocessor config: {name} {value} is not supported (expected {expected})"
                    ));
                }
            }
        }
        for (name, expected) in [("image_mean", IMAGE_MEAN), ("image_std", IMAGE_STD)] {
            if let Some(values) = config[name].as_array() {
                let matches = values.len() == 3
                    && values
                        .iter()
                        .zip(expected)
                        .all(|(v, e)| v.as_f64().is_some_and(|v| (v - f64::from(e)).abs() < 1e-6));
                if !matches {
                    return Err(anyhow!("preprocessor config: {name} {values:?} is not supported (expected {expected:?})"));
                }
            }
        }
        let size = &config["size"];
        let (shortest, longest) = if size.is_null() {
            (
                Some(Self::PROCESSOR_DEFAULT.min_pixels),
                Some(Self::PROCESSOR_DEFAULT.max_pixels),
            )
        } else {
            (
                int(&size["shortest_edge"], "size.shortest_edge")?,
                int(&size["longest_edge"], "size.longest_edge")?,
            )
        };
        let min_pixels = int(&config["min_pixels"], "min_pixels")?.or(shortest);
        let max_pixels = int(&config["max_pixels"], "max_pixels")?.or(longest);
        let (Some(min_pixels), Some(max_pixels)) = (min_pixels, max_pixels) else {
            return Err(anyhow!(
                "preprocessor config: size must contain shortest_edge and longest_edge"
            ));
        };
        let bounds = Self {
            min_pixels,
            max_pixels,
        };
        if bounds.min_pixels > bounds.max_pixels {
            return Err(anyhow!(
                "preprocessor config: min pixels {} exceed max pixels {}",
                bounds.min_pixels,
                bounds.max_pixels
            ));
        }
        Ok(bounds)
    }

    /// The range of the checkpoint in `model_dir`; the processor defaults when
    /// it has no `preprocessor_config.json`.
    pub fn from_model_dir(model_dir: &std::path::Path) -> Result<Self> {
        let path = model_dir.join("preprocessor_config.json");
        match std::fs::read(&path) {
            Ok(bytes) => {
                let config: serde_json::Value = serde_json::from_slice(&bytes)
                    .map_err(|e| anyhow!("{}: {e}", path.display()))?;
                Self::from_preprocessor_config(&config)
                    .map_err(|e| anyhow!("{}: {e}", path.display()))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self::PROCESSOR_DEFAULT)
            }
            Err(error) => Err(anyhow!("{}: {error}", path.display())),
        }
    }

    /// The range a server resizes images of the checkpoint in `model_dir`
    /// into: its processor range capped at `max_image_pixels`.
    pub fn for_model(model_dir: &std::path::Path, max_image_pixels: Option<i32>) -> Result<Self> {
        Self::from_model_dir(model_dir)?.capped(max_image_pixels)
    }

    /// The range with its maximum lowered to `max_image_pixels` (by default
    /// [`DEFAULT_MAX_IMAGE_PIXELS`]); a cap below the minimum is rejected.
    pub fn capped(self, max_image_pixels: Option<i32>) -> Result<Self> {
        let cap = max_image_pixels.unwrap_or(DEFAULT_MAX_IMAGE_PIXELS);
        if cap < self.min_pixels {
            return Err(anyhow!(
                "max image pixels {cap} is below the model's minimum of {}",
                self.min_pixels
            ));
        }
        Ok(Self {
            max_pixels: self.max_pixels.min(cap),
            ..self
        })
    }
}

/// Resize with aspect-ratio preservation, patch alignment and a total pixel
/// count within `bounds` (HF `smart_resize`, Python's round-half-to-even
/// included).
///
/// Returns `Err` if absolute aspect ratio > 200.
pub fn smart_resize(height: i32, width: i32, bounds: PixelBounds) -> Result<(i32, i32)> {
    let PixelBounds {
        min_pixels,
        max_pixels,
    } = bounds;
    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    if max_dim / min_dim > 200.0 {
        return Err(anyhow!(
            "absolute aspect ratio must be smaller than 200 (got {}x{})",
            height,
            width
        ));
    }
    let f = FACTOR as f64;
    let mut h_bar = ((height as f64 / f).round_ties_even() * f) as i32;
    let mut w_bar = ((width as f64 / f).round_ties_even() * f) as i32;
    if h_bar as i64 * w_bar as i64 > max_pixels as i64 {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = (((height as f64 / beta) / f).floor() * f).max(f) as i32;
        w_bar = (((width as f64 / beta) / f).floor() * f).max(f) as i32;
    } else if (h_bar as i64 * w_bar as i64) < min_pixels as i64 {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = (((height as f64 * beta) / f).ceil() * f) as i32;
        w_bar = (((width as f64 * beta) / f).ceil() * f) as i32;
    }
    // Upscaling to the minimum can overshoot a cap close to it after
    // alignment; the cap wins over the soft minimum.
    while h_bar as i64 * w_bar as i64 > max_pixels as i64 && (h_bar > FACTOR || w_bar > FACTOR) {
        if h_bar >= w_bar && h_bar > FACTOR {
            h_bar -= FACTOR;
        } else {
            w_bar -= FACTOR;
        }
    }
    Ok((h_bar, w_bar))
}

const IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// `(px/255 - mean) / std` for a single RGB pixel.
pub fn normalize_pixel(rgb: [u8; 3]) -> [f32; 3] {
    [
        (rgb[0] as f32 / 255.0 - IMAGE_MEAN[0]) / IMAGE_STD[0],
        (rgb[1] as f32 / 255.0 - IMAGE_MEAN[1]) / IMAGE_STD[1],
        (rgb[2] as f32 / 255.0 - IMAGE_MEAN[2]) / IMAGE_STD[2],
    ]
}

const PATCH: i32 = 16;
const TEMPORAL_PATCH: i32 = 2;
const MERGE_SIZE: i32 = 2;

/// Reshape `[3, H, W]` f32 raw pixels into Qwen3.5 vision patches.
///
/// Patches are ordered as `(grid_h/ms, grid_w/ms, ms, ms)` merge tiles,
/// NOT simple row-major `(grid_h, grid_w)`.
///
/// Output shape: `[grid_h * grid_w, TEMPORAL_PATCH (=2), 3, PATCH (=16), PATCH]`,
/// where the temporal axis duplicates the single image frame to match
/// `temporal_patch_size=2`.
///
/// Returns `(pixel_values_array, grid_h, grid_w)`. Errors when `h`/`w` are not
/// multiples of `PATCH * MERGE_SIZE` or when `raw.len()` doesn't match
/// `3 * h * w` — invariants the production caller (`preprocess` → after
/// `smart_resize`) always satisfies, but enforced as errors here so a future
/// caller that feeds a hand-built buffer can't silently corrupt outputs.
pub fn patchify(raw: &[f32], h: i32, w: i32) -> Result<(Array, i32, i32)> {
    if raw.len() != (3 * h * w) as usize {
        return Err(anyhow!(
            "patchify: raw.len() {} != 3*{}*{} = {}",
            raw.len(),
            h,
            w,
            3 * h * w
        ));
    }
    if h % PATCH != 0 || w % PATCH != 0 {
        return Err(anyhow!(
            "patchify: h={} w={} must be multiples of PATCH={}",
            h,
            w,
            PATCH
        ));
    }
    let grid_h = h / PATCH;
    let grid_w = w / PATCH;
    if grid_h % MERGE_SIZE != 0 || grid_w % MERGE_SIZE != 0 {
        return Err(anyhow!(
            "patchify: grid {}x{} must be divisible by MERGE_SIZE={}",
            grid_h,
            grid_w,
            MERGE_SIZE
        ));
    }
    let mgh = grid_h / MERGE_SIZE; // merge-tile rows
    let mgw = grid_w / MERGE_SIZE; // merge-tile cols
    let ms = MERGE_SIZE;
    // [3, H, W]
    //   → reshape [3, mgh, ms, PATCH, mgw, ms, PATCH]
    //   → permute (1, 4, 2, 5, 0, 3, 6) → [mgh, mgw, ms, ms, 3, PATCH, PATCH]
    //   → reshape → [grid_h * grid_w, 3, PATCH, PATCH]
    let arr: Array = (raw, &[3, h, w][..])
        .try_into()
        .map_err(|e| anyhow!("patchify: array construction: {e}"))?;
    let arr = arr.reshape(&[3, mgh, ms, PATCH, mgw, ms, PATCH][..])?;
    let arr = transpose_axes(&arr, &[1_i32, 4, 2, 5, 0, 3, 6][..])?;
    let arr = arr.reshape(&[grid_h * grid_w, 3, PATCH, PATCH][..])?;
    // expand temporal: [N, 3, P, P] → [N, 1, 3, P, P] → broadcast to [N, 2, 3, P, P]
    let arr = expand_dims(&arr, &[1_i32][..])?;
    let arr = broadcast_to(
        &arr,
        &[grid_h * grid_w, TEMPORAL_PATCH, 3, PATCH, PATCH][..],
    )?;
    Ok((arr, grid_h, grid_w))
}

/// Pipeline: decode → smart_resize into `bounds` → PIL BICUBIC resize (the
/// resampling of `Qwen2VLImageProcessor` and of mlx-vlm, which resizes with
/// PIL) → normalize → patchify. Returns `(pixel_values, grid_h, grid_w)`.
pub fn preprocess(img_bytes: &[u8], bounds: PixelBounds) -> Result<(Array, i32, i32)> {
    preprocess_impl(img_bytes, bounds, false)
}

/// MLX-VLM's NumPy processor rescales float32 pixels by a rounded reciprocal.
/// Keep this explicit for Flash rather than changing existing families' pixels.
pub fn preprocess_numpy_rescale(
    img_bytes: &[u8],
    bounds: PixelBounds,
) -> Result<(Array, i32, i32)> {
    preprocess_impl(img_bytes, bounds, true)
}

fn preprocess_impl(
    img_bytes: &[u8],
    bounds: PixelBounds,
    numpy_rescale: bool,
) -> Result<(Array, i32, i32)> {
    // 1. decode
    let img = crate::core::image_input::load_from_memory_bounded(img_bytes)
        .map_err(|e| anyhow!("decode image: {e}"))?
        .to_rgb8();
    let (orig_w, orig_h) = (img.width() as i32, img.height() as i32);

    // 2. smart resize target size
    let (h2, w2) = smart_resize(orig_h, orig_w, bounds)?;

    // 3. Resize (a no-op when the size already fits) and 4. normalize:
    //    [(H, W, 3) u8] → [(3, H, W) f32], (px/255 - 0.5)/0.5
    let resized = crate::core::image_resample::resize_rgb(img.as_raw(), orig_w, orig_h, w2, h2);
    let plane = (h2 * w2) as usize;
    let mut chw = vec![0.0_f32; 3 * plane];
    for (i, p) in resized.as_chunks::<3>().0.iter().enumerate() {
        let n = if numpy_rescale {
            std::array::from_fn(|channel| {
                (p[channel] as f32 * (1.0_f32 / 255.0) - IMAGE_MEAN[channel]) / IMAGE_STD[channel]
            })
        } else {
            normalize_pixel([p[0], p[1], p[2]])
        };
        chw[i] = n[0];
        chw[plane + i] = n[1];
        chw[2 * plane + i] = n[2];
    }

    // 5. patchify
    let (pixel_values, gh, gw) = patchify(&chw, h2, w2)?;
    Ok((pixel_values, gh, gw))
}

/// How pixels are rescaled before normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rescale {
    /// [`preprocess`]: the HF fast processor's arithmetic.
    Float,
    /// [`preprocess_numpy_rescale`]: the pinned MLX-VLM NumPy arithmetic.
    NumpyReference,
}

/// Image input of a checkpoint with this processor. The owning model chooses
/// the rescaling arithmetic and whether its chat template takes structured
/// image parts.
pub struct QwenImageInput {
    pub spatial_merge_size: i32,
    /// Pixel range images are resized into: the checkpoint's processor
    /// range with the serving cap applied.
    pub pixel_bounds: PixelBounds,
    pub rescale: Rescale,
    pub native_image_parts: bool,
}

impl QwenImageInput {
    /// The checkpoint's image input, or text-only when it has no
    /// `vision_config`. `max_image_pixels` caps the processor's range
    /// (`None`: [`DEFAULT_MAX_IMAGE_PIXELS`]).
    pub fn config_from_loader(
        loader: &crate::core::Loader,
        max_image_pixels: Option<i32>,
        rescale: Rescale,
        native_image_parts: bool,
    ) -> Result<crate::core::vision_input::VisionInputConfig> {
        use crate::core::vision_input::VisionInputConfig;
        let Some(value) = loader
            .config_raw_value()
            .get("vision_config")
            .filter(|value| !value.is_null())
        else {
            return Ok(VisionInputConfig::TextOnly);
        };
        let config: super::VisionConfig = serde_json::from_value(value.clone())?;
        let pixel_bounds = PixelBounds::for_model(loader.model_dir(), max_image_pixels)?;
        Ok(VisionInputConfig::image(Self {
            spatial_merge_size: config.spatial_merge_size,
            pixel_bounds,
            rescale,
            native_image_parts,
        }))
    }
}

impl crate::core::vision_input::ImageInputProcessor for QwenImageInput {
    fn spatial_merge_size(&self) -> i32 {
        self.spatial_merge_size
    }

    fn image_token_id(&self, tokenizer: &crate::core::tokenizer::Tokenizer) -> i32 {
        tokenizer
            .token_to_id("<|image_pad|>")
            .map(|id| id as i32)
            .unwrap_or(crate::core::model_input::IMAGE_TOKEN_ID)
    }

    fn preprocess(&self, bytes: &[u8]) -> Result<crate::core::vision_input::PreprocessedImage> {
        let (pixel_values, gh, gw) = match self.rescale {
            Rescale::Float => preprocess(bytes, self.pixel_bounds)?,
            Rescale::NumpyReference => preprocess_numpy_rescale(bytes, self.pixel_bounds)?,
        };
        let merge = self.spatial_merge_size;
        let tokens = ((gh / merge) * (gw / merge)) as usize;
        Ok(crate::core::vision_input::PreprocessedImage {
            pixel_values: vec![pixel_values],
            grid_thw: vec![(1, gh, gw)],
            placeholder: crate::core::vision_input::wrapped_placeholder(
                "<|vision_start|>",
                "<|image_pad|>",
                tokens,
                "<|vision_end|>",
            ),
        })
    }

    fn max_image_pixels(&self) -> Option<u64> {
        u64::try_from(self.pixel_bounds.max_pixels).ok()
    }

    fn native_image_parts(&self) -> bool {
        self.native_image_parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_centers_to_minus1_to_1() {
        // Pure black [0,0,0] → -1; pure white [255,255,255] → 1
        let black = [0u8, 0, 0];
        let white = [255u8, 255, 255];
        let nb = normalize_pixel(black);
        let nw = normalize_pixel(white);
        assert!((nb[0] - (-1.0)).abs() < 1e-5);
        assert!((nw[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn mlxvlm_c_major_reshape_to_ironmlx_layout() {
        // The mlx-vlm processor packs pixel_values into [N, 1536] where the
        // 1536 inner dim is C-major (C, T, H, W) row-major flatten — see
        // /Volumes/Dev/mlx-vlm/mlx_vlm/models/qwen3_vl/vision.py:114-120
        // ("reshape(-1, C, T, H, W).moveaxis(1, 4)"). To consume that input
        // through ironmlx's VisionTower (which expects [N, T, C, H, W]), the
        // test driver must reshape [N, 1536] → [N, 3, 2, 16, 16] (C-major)
        // and transpose [0, 2, 1, 3, 4]. This test pins that contract.
        //
        // P6.2 regression marker: this is the byte-layout reshape that was
        // mis-coded in vision_dump.rs (P6.1 Task 4).
        let flat: Vec<f32> = (0..1536).map(|i| i as f32).collect();
        let pv: mlx::Array = (flat.as_slice(), &[1_i32, 1536][..]).try_into().unwrap();
        let pv_5d = pv.reshape(&[1_i32, 3, 2, 16, 16][..]).unwrap();
        let pv_out = mlx::ops::shape::transpose_axes(&pv_5d, &[0_i32, 2, 1, 3, 4][..]).unwrap();
        assert_eq!(pv_out.shape().as_slice(), &[1, 2, 3, 16, 16]);

        let v: Vec<f32> = pv_out.to_vec().unwrap();
        // pv_out[0, t, c, h, w] flat index in [2, 3, 16, 16] layout:
        let dst =
            |t: usize, c: usize, h: usize, w: usize| -> usize { ((t * 3 + c) * 16 + h) * 16 + w };
        // pv_in C-major formula: source byte at (c, t, h, w) is c*2*16*16 + t*16*16 + h*16 + w
        let src = |c: usize, t: usize, h: usize, w: usize| -> f32 {
            (c * 2 * 16 * 16 + t * 16 * 16 + h * 16 + w) as f32
        };
        // Spot-check several positions
        assert_eq!(v[dst(0, 0, 0, 0)], src(0, 0, 0, 0)); // byte 0
        assert_eq!(v[dst(0, 0, 0, 1)], src(0, 0, 0, 1)); // byte 1
        assert_eq!(v[dst(1, 0, 0, 0)], src(0, 1, 0, 0)); // (t=1) byte 256
        assert_eq!(v[dst(0, 1, 0, 0)], src(1, 0, 0, 0)); // (c=1) byte 512
        assert_eq!(v[dst(1, 2, 15, 15)], src(2, 1, 15, 15)); // last byte 1535
    }

    #[test]
    fn patchify_shape_correct() {
        // Synthetic [3, 32, 32] → grid 2×2 patches of 16×16, temporal=2
        // Output shape: [grid_h*grid_w=4, 2 (temporal), 3 (channels), 16, 16]
        let raw_pixels = vec![0.0_f32; 3 * 32 * 32];
        let (out, grid_h, grid_w) = patchify(&raw_pixels, 32, 32).expect("patchify");
        assert_eq!(out.shape().as_slice(), &[4, 2, 3, 16, 16]);
        assert_eq!((grid_h, grid_w), (2, 2));
    }

    #[test]
    fn patchify_rejects_mismatched_buffer() {
        // raw.len() != 3*h*w → Err
        let raw_pixels = vec![0.0_f32; 100];
        let r = patchify(&raw_pixels, 32, 32);
        assert!(r.is_err());
    }

    /// Qwen3.x checkpoints' range, capped at the default limit.
    fn qwen3_bounds() -> PixelBounds {
        PixelBounds {
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        }
        .capped(None)
        .expect("cap")
    }

    #[test]
    fn smart_resize_typical_image() {
        // 768×1024 输入 → 应该 round 到 32 倍数，没超 max
        let (h, w) = smart_resize(768, 1024, qwen3_bounds()).expect("smart_resize");
        assert_eq!((h, w), (768, 1024));
    }

    #[test]
    fn smart_resize_too_large_downscaled() {
        // 8000×6000 = 48M px > the default cap; 应缩小
        let (h, w) = smart_resize(8000, 6000, qwen3_bounds()).expect("smart_resize");
        assert!(h * w <= DEFAULT_MAX_IMAGE_PIXELS);
        assert_eq!((h % 32, w % 32), (0, 0));
    }

    #[test]
    fn smart_resize_too_small_upscaled() {
        // 32×32 = 1024 px < the Qwen3.x minimum of 65536; 应放大
        let (h, w) = smart_resize(32, 32, qwen3_bounds()).expect("smart_resize");
        assert_eq!((h, w), (256, 256));
    }

    #[test]
    fn smart_resize_rounds_half_to_even_like_python() {
        // 80 / 32 = 2.5 rounds to 2 (Python's round), not 3.
        let bounds = PixelBounds {
            min_pixels: 1,
            max_pixels: i32::MAX,
        };
        assert_eq!(smart_resize(80, 112, bounds).unwrap(), (64, 128));
    }

    #[test]
    fn smart_resize_extreme_aspect_ratio_rejected() {
        // 长宽比 > 200 → Err (no panic — hostile request safety)
        let r = smart_resize(1, 250, qwen3_bounds());
        assert!(r.is_err(), "expected Err on extreme aspect ratio");
    }

    #[test]
    fn pixel_bounds_follow_the_processor_configuration() {
        let parse = |json: &str| {
            PixelBounds::from_preprocessor_config(&serde_json::from_str(json).unwrap())
        };
        let qwen3 = r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#;
        assert_eq!(
            parse(qwen3).unwrap(),
            PixelBounds {
                min_pixels: 65_536,
                max_pixels: 16_777_216
            }
        );
        // Top-level min/max pixels override size; no size means the defaults.
        assert_eq!(
            parse(r#"{"size": {"longest_edge": 9000000, "shortest_edge": 65536}, "max_pixels": 2000000}"#)
                .unwrap()
                .max_pixels,
            2_000_000
        );
        assert_eq!(parse("{}").unwrap(), PixelBounds::PROCESSOR_DEFAULT);
        // A partial size, a geometry or normalization this processor does not
        // implement, and an empty range are rejected.
        assert!(parse(r#"{"size": {"shortest_edge": 65536}}"#).is_err());
        assert!(parse(r#"{"patch_size": 14}"#).is_err());
        assert!(parse(r#"{"image_mean": [0.48, 0.46, 0.41]}"#).is_err());
        assert!(parse(r#"{"min_pixels": 5000000, "max_pixels": 1000000}"#).is_err());
    }

    #[test]
    fn pixel_bounds_cap_lowers_only_the_maximum() {
        let model = PixelBounds {
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        };
        assert_eq!(
            model.capped(None).unwrap().max_pixels,
            DEFAULT_MAX_IMAGE_PIXELS
        );
        assert_eq!(model.capped(Some(1_000_000)).unwrap().max_pixels, 1_000_000);
        // A cap above the model's own limit does not raise it.
        assert_eq!(
            PixelBounds::PROCESSOR_DEFAULT
                .capped(Some(8_000_000))
                .unwrap(),
            PixelBounds::PROCESSOR_DEFAULT
        );
        assert!(model.capped(Some(10_000)).is_err());
    }

    #[test]
    fn preprocess_coco_sample_matches_hf() {
        use std::path::Path;
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ironmlx/tests/fixtures/qwen35_vl/coco_sample.jpg"
        ));
        let bytes = std::fs::read(path).expect("read coco sample");
        let (pixel_values, grid_h, grid_w) =
            preprocess(&bytes, qwen3_bounds()).expect("preprocess");
        assert!(grid_h * grid_w >= 4); // at least 4 patches

        // Check normalized values match HF
        let hf_path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ironmlx/tests/fixtures/qwen35_vl/coco_sample_normalized.bin"
        ));
        let hf_bytes = std::fs::read(hf_path).expect("read hf normalized");
        let hf_floats: Vec<f32> = hf_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // pixel_values has shape [N=grid_h*grid_w, 2 (T), 3, 16, 16]
        // We're checking only first temporal frame (T=0; T=1 is identical via broadcast)
        use mlx::ops;
        let sliced = ops::slice(
            &pixel_values,
            &[0_i32, 0, 0, 0, 0][..],
            &[grid_h * grid_w, 1, 3, 16, 16][..],
        )
        .expect("slice");
        // sliced shape: [N, 1, 3, 16, 16]
        // Reorder to match HF normalized layout: [3, h2, w2] = [3, grid_h*16, grid_w*16]
        // Our pixel_values has been patched (each patch in row-major flatten);
        // To compare with HF's [3, h2, w2] image, we need to "depatchify" — invert the
        // patchify operation: [N=grid_h*grid_w, 1, 3, 16, 16]
        //   → squeeze T dim → [grid_h*grid_w, 3, 16, 16]
        //   → reshape → [grid_h, grid_w, 3, 16, 16]
        //   → permute (2, 0, 3, 1, 4) → [3, grid_h, 16, grid_w, 16]
        //   → reshape → [3, grid_h*16, grid_w*16]
        let arr = ops::squeeze(&sliced, &[1_i32][..]).expect("squeeze");
        // Patches are in merge-size order: [N=mgh*mgw*ms*ms, C, ps, ps]
        // where N is ordered as (mgh, mgw, ms, ms) NOT (grid_h, grid_w).
        // Depatchify: reverse the merge-size interleaving.
        let ms = MERGE_SIZE;
        let mgh = grid_h / ms;
        let mgw = grid_w / ms;
        let arr = arr
            .reshape(&[mgh, mgw, ms, ms, 3_i32, 16, 16][..])
            .expect("reshape to merge grid");
        // permute (4, 0, 2, 5, 1, 3, 6) -> [C, mgh, ms, ps, mgw, ms, ps]
        let arr = ops::shape::transpose_axes(&arr, [4_i32, 0, 2, 5, 1, 3, 6]).expect("permute");
        let arr = arr
            .reshape(&[3_i32, grid_h * 16, grid_w * 16][..])
            .expect("reshape back to image");

        let our_floats: Vec<f32> = arr.to_vec().expect("vec");

        assert_eq!(
            our_floats.len(),
            hf_floats.len(),
            "length mismatch: ours={} hf={}",
            our_floats.len(),
            hf_floats.len()
        );
        let max_diff = our_floats
            .iter()
            .zip(&hf_floats)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "max_diff = {} (an unresized image is normalized exactly)",
            max_diff
        );
    }

    /// HF transformers' own `smart_resize` (factor 32) over the Qwen3.x
    /// range, that range capped at the default limit and the processor
    /// defaults: edge cases and random sizes.
    #[test]
    fn smart_resize_matches_hf() {
        let golden =
            include_str!("../../../../ironmlx/tests/fixtures/qwen35_vl/smart_resize_golden.txt");
        for line in golden.lines() {
            let parts: Vec<i32> = line.split(',').map(|s| s.parse().unwrap()).collect();
            let [h, w, min_pixels, max_pixels, py_h, py_w] = parts[..] else {
                panic!("malformed golden line {line:?}");
            };
            let bounds = PixelBounds {
                min_pixels,
                max_pixels,
            };
            let (rs_h, rs_w) = smart_resize(h, w, bounds).expect("smart_resize");
            assert_eq!(
                (rs_h, rs_w),
                (py_h, py_w),
                "mismatch on {h}x{w} in {bounds:?}: rust=({rs_h},{rs_w}) py=({py_h},{py_w})"
            );
        }
    }
}
