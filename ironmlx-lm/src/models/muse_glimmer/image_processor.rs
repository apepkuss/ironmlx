//! Muse Glimmer image preprocessing: a resize that keeps the aspect ratio on
//! the merged patch grid, then flattened patches in raster order.
use super::config::VisionConfig;
use crate::core::image_resample::resize_rgb_lanczos;
use crate::core::vision_input::{wrapped_placeholder, ImageInputProcessor, PreprocessedImage};
use anyhow::{ensure, Result};

pub const IMAGE_TOKEN: &str = "<|patch|>";
pub const IMAGE_START: &str = "<|image_start|>";
pub const IMAGE_END: &str = "<|image_end|>";

/// Most merged image tokens the released processor gives one image.
pub const MAX_IMAGE_TOKENS: i32 = 4096;

pub struct MuseGlimmerImageInput {
    patch_size: i32,
    merge_size: i32,
    max_tokens: i32,
    image_token_id: i32,
}

impl MuseGlimmerImageInput {
    pub fn new(
        vision: &VisionConfig,
        image_token_id: i32,
        max_image_pixels: Option<i32>,
    ) -> Result<Self> {
        let block = vision.patch_size * vision.merge_size;
        let max_tokens = max_image_pixels.map_or(MAX_IMAGE_TOKENS, |pixels| {
            (pixels / (block * block)).min(MAX_IMAGE_TOKENS)
        });
        ensure!(
            max_tokens > 0,
            "max image pixels is below one Muse Glimmer image token ({})",
            block * block
        );
        Ok(Self {
            patch_size: vision.patch_size,
            merge_size: vision.merge_size,
            max_tokens,
            image_token_id,
        })
    }
}

/// CPython's hash of a pair of small non-negative integers.
fn pair_hash(pair: (i64, i64)) -> u64 {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    let mut acc = PRIME_5;
    for lane in [pair.0 as u64, pair.1 as u64] {
        acc = acc
            .wrapping_add(lane.wrapping_mul(PRIME_2))
            .rotate_left(31)
            .wrapping_mul(PRIME_1);
    }
    acc.wrapping_add(2 ^ (PRIME_5 ^ 3_527_539))
}

/// The distinct `pairs` in the order CPython iterates a set built from them.
/// The reference picks the first best grid of such a set, and equally good
/// grids are common: every square image has two.
fn set_order(pairs: [(i64, i64); 4]) -> impl Iterator<Item = (i64, i64)> {
    let mut slots = [None; 8];
    for pair in pairs {
        let hash = pair_hash(pair);
        let mut perturb = hash;
        let mut slot = hash as usize & 7;
        while slots[slot].is_some_and(|held| held != pair) {
            perturb >>= 5;
            slot = slot.wrapping_mul(5).wrapping_add(1 + perturb as usize) & 7;
        }
        slots[slot] = Some(pair);
    }
    slots.into_iter().flatten()
}

/// Rows and columns of merged image tokens for a `height`x`width` image: the
/// whole-token grid closest to its aspect ratio with at most `max_tokens`.
fn token_grid(height: i32, width: i32, block: i32, max_tokens: i32) -> (i32, i32) {
    let limit = f64::from(max_tokens);
    let mut rows = f64::from(height) / f64::from(block);
    let mut cols = f64::from(width) / f64::from(block);
    let ratio = cols / rows;
    if rows * cols > limit {
        rows = (limit / ratio).powf(0.5);
        cols = rows * ratio;
    }
    let (r0, r1) = (rows.floor() as i64, rows.ceil() as i64);
    let (c0, c1) = (cols.floor() as i64, cols.ceil() as i64);
    let aspect = f64::from(height) / f64::from(width);
    let mut best: Option<(f64, (i64, i64))> = None;
    for (r, c) in set_order([(r0, c0), (r0, c1), (r1, c0), (r1, c1)]) {
        if r < 1 || c < 1 || r * c > i64::from(max_tokens) {
            continue;
        }
        let distance = (r as f64 / c as f64 - aspect).abs();
        if best.is_none_or(|(held, _)| distance < held) {
            best = Some((distance, (r, c)));
        }
    }
    let (r, c) = best.map_or_else(
        || {
            (
                (rows.round_ties_even() as i64).max(1),
                (cols.round_ties_even() as i64).max(1),
            )
        },
        |(_, grid)| grid,
    );
    (r as i32, c as i32)
}

impl ImageInputProcessor for MuseGlimmerImageInput {
    fn spatial_merge_size(&self) -> i32 {
        self.merge_size
    }

    fn image_token_id(&self, _tokenizer: &crate::core::tokenizer::Tokenizer) -> i32 {
        self.image_token_id
    }

    /// `pixel_values` is `[rows * cols, 3 * patch * patch]`: one still frame
    /// of each patch, which the vision tower repeats along time.
    fn preprocess(&self, bytes: &[u8]) -> Result<PreprocessedImage> {
        let image = image::load_from_memory(bytes)?.to_rgb8();
        let (w, h) = (
            i32::try_from(image.width())?,
            i32::try_from(image.height())?,
        );
        ensure!(w > 0 && h > 0, "Muse Glimmer image has no pixels");
        let block = self.patch_size * self.merge_size;
        let (rows, cols) = token_grid(h, w, block, self.max_tokens);
        let (height, width) = (rows * block, cols * block);
        let resized = resize_rgb_lanczos(image.as_raw(), w, h, width, height);
        let p = self.patch_size as usize;
        let (gh, gw) = (height as usize / p, width as usize / p);
        let mut patches = Vec::with_capacity(resized.len());
        for row in 0..gh {
            for col in 0..gw {
                for channel in 0..3 {
                    for y in 0..p {
                        let start = ((row * p + y) * width as usize + col * p) * 3 + channel;
                        patches.extend(
                            resized[start..]
                                .iter()
                                .step_by(3)
                                .take(p)
                                .map(|value| f32::from(*value) / 127.5 - 1.0),
                        );
                    }
                }
            }
        }
        let shape = [(gh * gw) as i32, (3 * p * p) as i32];
        Ok(PreprocessedImage {
            pixel_values: vec![(patches.as_slice(), &shape[..]).try_into()?],
            grid_thw: vec![(1, gh as i32, gw as i32)],
            placeholder: wrapped_placeholder(
                IMAGE_START,
                IMAGE_TOKEN,
                (rows * cols) as usize,
                IMAGE_END,
            ),
        })
    }

    fn max_image_pixels(&self) -> Option<u64> {
        let block = (self.patch_size * self.merge_size) as u64;
        Some(self.max_tokens as u64 * block * block)
    }

    fn native_image_parts(&self) -> bool {
        true
    }
}
