//! Gemma4 image preprocessing.
//!
//! Tower-based Gemma4 consumes regular channel-first pixels `[B, 3, H, W]`;
//! patchify happens inside `vision_tower.patch_embedder`. Gemma4 Unified is
//! encoder-free and consumes padded merged image patch rows directly.

use anyhow::{anyhow, Result};
use mlx::Array;
use std::time::Instant;

use super::config::Gemma4VisionConfig;
use crate::core::image_resample::resize_rgb;

#[derive(Debug)]
pub struct ProcessedImage {
    pub pixel_values: Array,
    pub grid_h: i32,
    pub grid_w: i32,
    pub soft_tokens: usize,
}

pub fn resize_target(height: i32, width: i32, cfg: &Gemma4VisionConfig) -> Result<(i32, i32)> {
    if height <= 0 || width <= 0 {
        return Err(anyhow!(
            "Gemma4 image resize: height and width must be positive, got {height}x{width}"
        ));
    }
    let max_patches = cfg.max_patches();
    let target_px = max_patches * cfg.patch_size * cfg.patch_size;
    let factor = (target_px as f64 / (height as f64 * width as f64)).sqrt();
    let side_mult = cfg.pooling_kernel_size * cfg.patch_size;

    let mut target_h = ((factor * height as f64 / side_mult as f64).floor() as i32) * side_mult;
    let mut target_w = ((factor * width as f64 / side_mult as f64).floor() as i32) * side_mult;

    if target_h == 0 && target_w == 0 {
        return Err(anyhow!("Gemma4 image resize would produce 0x0 output"));
    }

    let max_side = (max_patches / (cfg.pooling_kernel_size * cfg.pooling_kernel_size)) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = (((width as f64 / height as f64).floor() as i32) * side_mult)
            .max(side_mult)
            .min(max_side);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = (((height as f64 / width as f64).floor() as i32) * side_mult)
            .max(side_mult)
            .min(max_side);
    }

    Ok((target_h, target_w))
}

pub fn preprocess(img_bytes: &[u8], cfg: &Gemma4VisionConfig) -> Result<ProcessedImage> {
    let profile = std::env::var_os("IRONMLX_GEMMA4_VL_PROFILE").is_some();
    let total_t0 = Instant::now();
    let t0 = Instant::now();
    let img = crate::core::image_input::load_from_memory_bounded(img_bytes)
        .map_err(|e| anyhow!("decode image: {e}"))?
        .to_rgb8();
    if profile {
        tracing::info!(
            "[gemma4-vl-profile] image_decode_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    let (orig_w, orig_h) = (img.width() as i32, img.height() as i32);
    let (h2, w2) = resize_target(orig_h, orig_w, cfg)?;

    let t0 = Instant::now();
    let resized = resize_rgb(img.as_raw(), orig_w, orig_h, w2, h2);
    let plane = (h2 * w2) as usize;
    let mut chw = vec![0.0_f32; 3 * plane];
    for i in 0..plane {
        let sp = i * 3;
        chw[i] = resized[sp] as f32 / 255.0;
        chw[plane + i] = resized[sp + 1] as f32 / 255.0;
        chw[2 * plane + i] = resized[sp + 2] as f32 / 255.0;
    }
    if profile {
        tracing::info!(
            "[gemma4-vl-profile] image_resize_chw_ms={:.3} orig={}x{} resized={}x{}",
            t0.elapsed().as_secs_f64() * 1000.0,
            orig_h,
            orig_w,
            h2,
            w2
        );
    }

    let grid_h = h2 / cfg.patch_size;
    let grid_w = w2 / cfg.patch_size;
    if grid_h % cfg.pooling_kernel_size != 0 || grid_w % cfg.pooling_kernel_size != 0 {
        return Err(anyhow!(
            "Gemma4 image preprocess: resized patch grid {grid_h}x{grid_w} is not divisible by pooling kernel {}",
            cfg.pooling_kernel_size
        ));
    }
    let soft_tokens =
        (grid_h * grid_w / (cfg.pooling_kernel_size * cfg.pooling_kernel_size)) as usize;
    if soft_tokens > cfg.default_output_length as usize {
        return Err(anyhow!(
            "Gemma4 image preprocess: soft token count {soft_tokens} exceeds max {}",
            cfg.default_output_length
        ));
    }

    let t0 = Instant::now();
    let pixel_values: Array = if cfg.is_unified() {
        unified_pixel_values(&chw, h2, w2, cfg)?
    } else {
        (chw.as_slice(), &[1_i32, 3, h2, w2][..])
            .try_into()
            .map_err(|e| anyhow!("Gemma4 image pixel_values array construction: {e}"))?
    };
    if profile {
        tracing::info!(
            "[gemma4-vl-profile] image_array_ms={:.3} image_preprocess_total_ms={:.3} soft_tokens={}",
            t0.elapsed().as_secs_f64() * 1000.0,
            total_t0.elapsed().as_secs_f64() * 1000.0,
            soft_tokens
        );
    }
    Ok(ProcessedImage {
        pixel_values,
        grid_h,
        grid_w,
        soft_tokens,
    })
}

fn unified_pixel_values(
    chw: &[f32],
    height: i32,
    width: i32,
    cfg: &Gemma4VisionConfig,
) -> Result<Array> {
    let p = cfg.patch_size;
    let k = cfg.pooling_kernel_size;
    let model_patch = cfg.model_patch_size();
    let patch_dim = model_patch
        .checked_mul(model_patch)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| anyhow!("Gemma4 unified image patch dimension overflow"))?;
    let grid_h = height / p;
    let grid_w = width / p;
    let soft_h = grid_h / k;
    let soft_w = grid_w / k;
    let soft_tokens = soft_h * soft_w;
    let max_soft_tokens = cfg.default_output_length;
    if soft_tokens <= 0 || soft_tokens > max_soft_tokens {
        return Err(anyhow!(
            "Gemma4 unified image preprocess: soft token count {soft_tokens} out of range 1..={max_soft_tokens}"
        ));
    }

    let total = max_soft_tokens
        .checked_mul(patch_dim)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| anyhow!("Gemma4 unified image padded tensor size overflow"))?;
    let mut merged = vec![0.0_f32; total];
    let plane = usize::try_from(height * width)
        .map_err(|_| anyhow!("Gemma4 unified image plane size overflow"))?;
    let width_usize =
        usize::try_from(width).map_err(|_| anyhow!("Gemma4 unified image width overflow"))?;
    let p_usize =
        usize::try_from(p).map_err(|_| anyhow!("Gemma4 unified image patch_size overflow"))?;
    let k_usize = usize::try_from(k)
        .map_err(|_| anyhow!("Gemma4 unified image pooling_kernel_size overflow"))?;
    let soft_h_usize =
        usize::try_from(soft_h).map_err(|_| anyhow!("Gemma4 unified soft_h overflow"))?;
    let soft_w_usize =
        usize::try_from(soft_w).map_err(|_| anyhow!("Gemma4 unified soft_w overflow"))?;
    let patch_dim_usize =
        usize::try_from(patch_dim).map_err(|_| anyhow!("Gemma4 unified patch_dim overflow"))?;

    for by in 0..soft_h_usize {
        for bx in 0..soft_w_usize {
            let token = by * soft_w_usize + bx;
            let base = token * patch_dim_usize;
            let mut out = base;
            for ky in 0..k_usize {
                for py in 0..p_usize {
                    let y = (by * k_usize + ky) * p_usize + py;
                    for kx in 0..k_usize {
                        for px in 0..p_usize {
                            let x = (bx * k_usize + kx) * p_usize + px;
                            let spatial = y * width_usize + x;
                            for c in 0..3_usize {
                                merged[out] = chw[c * plane + spatial];
                                out += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    (merged.as_slice(), &[1_i32, max_soft_tokens, patch_dim][..])
        .try_into()
        .map_err(|e| anyhow!("Gemma4 unified image pixel_values array construction: {e}"))
}

/// Image input of a Gemma4-family checkpoint: this processor, with
/// `<|image>` + soft tokens + `<image|>` placeholders.
pub struct Gemma4ImageInput {
    pub vision_config: Gemma4VisionConfig,
    /// The checkpoint's `image_token_id`, used when the tokenizer lacks
    /// `<|image|>`.
    pub image_token_id: Option<i32>,
}

impl crate::core::vision_input::ImageInputProcessor for Gemma4ImageInput {
    fn spatial_merge_size(&self) -> i32 {
        self.vision_config.pooling_kernel_size
    }

    fn image_token_id(&self, tokenizer: &crate::core::tokenizer::Tokenizer) -> i32 {
        tokenizer
            .token_to_id("<|image|>")
            .map(|id| id as i32)
            .or(self.image_token_id)
            .unwrap_or(258_880)
    }

    fn preprocess(&self, bytes: &[u8]) -> Result<crate::core::vision_input::PreprocessedImage> {
        let processed = preprocess(bytes, &self.vision_config)?;
        Ok(crate::core::vision_input::PreprocessedImage {
            pixel_values: vec![processed.pixel_values],
            grid_thw: vec![(1, processed.grid_h, processed.grid_w)],
            placeholder: crate::core::vision_input::wrapped_placeholder(
                "<|image>",
                "<|image|>",
                processed.soft_tokens,
                "<image|>",
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Gemma4VisionConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "gemma4_vision",
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "patch_size": 16,
            "default_output_length": 280,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240
        }))
        .unwrap()
    }

    fn unified_cfg() -> Gemma4VisionConfig {
        unified_cfg_with_soft_tokens(280)
    }

    fn unified_cfg_with_soft_tokens(num_soft_tokens: i32) -> Gemma4VisionConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "gemma4_unified_vision",
            "hidden_size": 3840,
            "intermediate_size": 1,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 1,
            "mm_embed_dim": 3840,
            "mm_posemb_size": 1120,
            "model_patch_size": 48,
            "num_soft_tokens": num_soft_tokens,
            "output_proj_dims": 3840,
            "patch_size": 16,
            "pooling_kernel_size": 3
        }))
        .unwrap()
    }

    fn png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut img = image::RgbImage::new(width, height);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            *pixel = image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
        }
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        bytes
    }

    #[test]
    fn resize_target_is_patch_pool_aligned() {
        let cfg = cfg();
        let (h, w) = resize_target(224, 224, &cfg).expect("resize");
        let side_mult = cfg.patch_size * cfg.pooling_kernel_size;
        assert_eq!(h % side_mult, 0);
        assert_eq!(w % side_mult, 0);
        let soft = (h / cfg.patch_size) * (w / cfg.patch_size)
            / (cfg.pooling_kernel_size * cfg.pooling_kernel_size);
        assert!(soft <= cfg.default_output_length);
    }

    #[test]
    fn unified_preprocess_returns_padded_merged_patch_rows() {
        let cfg = unified_cfg();
        let image = png_bytes(96, 48);
        let processed = preprocess(&image, &cfg).expect("preprocess unified image");

        assert_eq!(processed.pixel_values.dtype(), mlx::Dtype::Float32);
        assert_eq!(
            processed.pixel_values.shape().as_slice(),
            &[1, cfg.default_output_length, 48 * 48 * 3]
        );
        assert!(processed.soft_tokens > 0);
        assert!(processed.soft_tokens <= cfg.default_output_length as usize);
        assert_eq!(processed.grid_h % cfg.pooling_kernel_size, 0);
        assert_eq!(processed.grid_w % cfg.pooling_kernel_size, 0);
    }

    #[test]
    fn unified_preprocess_matches_model_patch_order_without_resize() {
        let cfg = unified_cfg_with_soft_tokens(2);
        let image = png_bytes(96, 48);
        let processed = preprocess(&image, &cfg).expect("preprocess unified image");

        assert_eq!(processed.soft_tokens, 2);
        assert_eq!((processed.grid_h, processed.grid_w), (3, 6));
        assert_eq!(
            processed.pixel_values.shape().as_slice(),
            &[1, 2, 48 * 48 * 3]
        );

        let values: Vec<f32> = processed.pixel_values.to_vec().unwrap();
        let patch_dim = (48 * 48 * 3) as usize;
        let close = |actual: f32, expected_u8: u8| {
            let expected = expected_u8 as f32 / 255.0;
            assert!(
                (actual - expected).abs() < 1e-6,
                "actual={actual} expected={expected}"
            );
        };

        close(values[0], 0);
        close(values[1], 0);
        close(values[2], 0);
        close(values[3], 1);
        close(values[4], 0);
        close(values[5], 1);
        close(values[48], 16);
        close(values[49], 0);
        close(values[50], 16);
        close(values[2304], 0);
        close(values[2305], 16);
        close(values[2306], 16);
        close(values[patch_dim], 48);
        close(values[patch_dim + 1], 0);
        close(values[patch_dim + 2], 48);
    }
}
