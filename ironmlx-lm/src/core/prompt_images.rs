//! Image preprocessing and prompt placeholders for native callers. The
//! model's [`ImageInputProcessor`](crate::core::vision_input::ImageInputProcessor)
//! owns everything model-specific.
use crate::core::model_input::IMAGE_TOKEN_ID;
use crate::core::vision_input::VisionInputConfig;
use crate::{Result, Tokenizer};
use anyhow::{anyhow, Context};
use mlx::Array;

/// Decoded input source bytes and a caller-supplied diagnostic label.
pub struct NamedImage {
    pub label: String,
    pub bytes: Vec<u8>,
}

pub struct PreparedImages {
    pub pixel_values: Option<Vec<Array>>,
    pub image_grid_thw: Option<Vec<(i32, i32, i32)>>,
    pub placeholders: Vec<String>,
    pub image_spatial_merge_size: i32,
    pub image_token_id: i32,
}

pub fn inject_image_placeholders(prompt: &str, placeholders: &[String]) -> Result<String> {
    if placeholders.is_empty() {
        return Ok(prompt.to_owned());
    }

    let marker = "<image>";
    let marker_count = prompt.match_indices(marker).count();
    if marker_count == 0 {
        let mut out = String::new();
        for placeholder in placeholders {
            out.push_str(placeholder);
        }
        out.push_str(prompt);
        return Ok(out);
    }

    if marker_count != placeholders.len() {
        return Err(anyhow!(
            "prompt contains {marker_count} <image> markers but {} --image arguments were provided",
            placeholders.len()
        ));
    }

    let mut out =
        String::with_capacity(prompt.len() + placeholders.iter().map(String::len).sum::<usize>());
    let mut rest = prompt;
    for placeholder in placeholders {
        let Some(idx) = rest.find(marker) else {
            break;
        };
        out.push_str(&rest[..idx]);
        out.push_str(placeholder);
        rest = &rest[idx + marker.len()..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Preprocesses `images` with the model's image input. `vision_input` is
/// only built when there is at least one image.
pub fn prepare_images(
    images: impl ExactSizeIterator<Item = Result<NamedImage>>,
    vision_input: impl FnOnce() -> Result<VisionInputConfig>,
    tokenizer: &Tokenizer,
    default_spatial_merge_size: i32,
) -> Result<PreparedImages> {
    if images.len() == 0 {
        return Ok(PreparedImages {
            pixel_values: None,
            image_grid_thw: None,
            placeholders: Vec::new(),
            image_spatial_merge_size: default_spatial_merge_size,
            image_token_id: tokenizer
                .token_to_id("<|image_pad|>")
                .map(|id| id as i32)
                .unwrap_or(IMAGE_TOKEN_ID),
        });
    }

    let vision_input = vision_input()?;
    vision_input.validate_image_input()?;
    let VisionInputConfig::Image(processor) = &vision_input else {
        unreachable!("image input validated above");
    };
    let mut all_pixel_values = Vec::with_capacity(images.len());
    let mut grids = Vec::with_capacity(images.len());
    let mut placeholders = Vec::with_capacity(images.len());
    for image in images {
        let NamedImage { label, bytes } = image?;
        let processed = processor
            .preprocess(&bytes)
            .with_context(|| format!("preprocessing {label}"))?;
        all_pixel_values.extend(processed.pixel_values);
        grids.extend(processed.grid_thw);
        placeholders.push(processed.placeholder);
    }

    Ok(PreparedImages {
        pixel_values: Some(all_pixel_values),
        image_grid_thw: Some(grids),
        placeholders,
        image_spatial_merge_size: processor.spatial_merge_size(),
        image_token_id: processor.image_token_id(tokenizer),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minicpmv46_placeholder_wraps_correct_tokens() {
        // Verify the canonical fn builds the correct <image>...<|image_pad|>...</image> string.
        let s = crate::models::minicpmv4_6::image_placeholder_string(3);
        assert_eq!(s, "<image><|image_pad|><|image_pad|><|image_pad|></image>");
    }

    #[test]
    fn inject_image_placeholders_replaces_markers_in_order() {
        let out = inject_image_placeholders(
            "A <image> then B <image>",
            &["[img0]".to_owned(), "[img1]".to_owned()],
        )
        .unwrap();
        assert_eq!(out, "A [img0] then B [img1]");
    }

    #[test]
    fn inject_image_placeholders_prepends_when_prompt_has_no_markers() {
        let out = inject_image_placeholders(
            "Describe this.",
            &["[img0]".to_owned(), "[img1]".to_owned()],
        )
        .unwrap();
        assert_eq!(out, "[img0][img1]Describe this.");
    }

    #[test]
    fn inject_image_placeholders_rejects_marker_count_mismatch() {
        let err =
            inject_image_placeholders("A <image>", &["[img0]".to_owned(), "[img1]".to_owned()])
                .expect_err("marker mismatch");
        assert!(err.to_string().contains("markers"));
    }

    /// Verify the slice→token-count + placeholder wiring without a real model or
    /// image decode. Synthetic slice list: source grid (28,36), two refine patches
    /// (40,28) each — matching a 640×480 coco-sample-like image with best_grid (2,1).
    ///
    /// source_tokens = (28/4)*(36/4) = 7*9 = 63
    /// slice_tokens  = (40/4)*(28/4) = 10*7 = 70
    /// grid (2,1) → 1 row × 2 cols → 2 <slice> blocks, 0 inter-row newlines
    #[test]
    fn minicpmv46_multislice_token_count_and_placeholder_wiring() {
        let spatial_merge_size = 4_i32;
        let best_grid = (2, 1);

        // Synthetic per-slice (gh, gw) pairs: [source, patch0, patch1].
        let slice_grids: Vec<(i32, i32)> = vec![(28, 36), (40, 28), (40, 28)];

        // Source tokens: slice[0].
        let (src_gh, src_gw) = slice_grids[0];
        let source_tokens =
            ((src_gh / spatial_merge_size) * (src_gw / spatial_merge_size)) as usize;
        assert_eq!(source_tokens, 63, "source_tokens = (28/4)*(36/4) = 63");

        // Slice tokens: slice[1] (first patch; all patches have the same grid).
        let slice_tokens = if slice_grids.len() > 1 {
            let (sl_gh, sl_gw) = slice_grids[1];
            ((sl_gh / spatial_merge_size) * (sl_gw / spatial_merge_size)) as usize
        } else {
            0
        };
        assert_eq!(slice_tokens, 70, "slice_tokens = (40/4)*(28/4) = 70");

        // Build the placeholder using the canonical function.
        let grid = best_grid;
        let placeholder = crate::models::minicpmv4_6::sliced_image_placeholder_string(
            source_tokens,
            slice_tokens,
            grid,
        );

        // Structural checks: 1 <image>, 2 <slice>, no inter-row newlines.
        assert_eq!(
            placeholder.matches("<image>").count(),
            1,
            "exactly one <image> block"
        );
        assert_eq!(
            placeholder.matches("</image>").count(),
            1,
            "exactly one </image>"
        );
        assert_eq!(
            placeholder.matches("<slice>").count(),
            2,
            "grid (2,1) → 2 <slice> blocks"
        );
        assert_eq!(
            placeholder.matches("</slice>").count(),
            2,
            "grid (2,1) → 2 </slice>"
        );
        assert_eq!(
            placeholder.matches('\n').count(),
            0,
            "single row → 0 inter-row newlines"
        );

        // Token counts embedded in placeholder.
        let pad_count = placeholder.matches("<|image_pad|>").count();
        assert_eq!(
            pad_count,
            source_tokens + 2 * slice_tokens,
            "total pads = 63 + 2*70 = 203"
        );
    }
}
