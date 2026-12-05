//! HTTP image payload decoding, request budgets and status mapping.

use axum::http::StatusCode;
use base64::Engine;
use image::ImageFormat;
use ironmlx_lm::core::image_input::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportedImageMediaType {
    Jpeg,
    Png,
    Webp,
}

impl SupportedImageMediaType {
    pub fn parse(value: &str) -> Result<Self, ImageInputError> {
        match value {
            "image/jpeg" => Ok(Self::Jpeg),
            "image/png" => Ok(Self::Png),
            "image/webp" => Ok(Self::Webp),
            _ => Err(ImageInputError::MediaTypeUnsupported),
        }
    }

    fn format(self) -> ImageFormat {
        match self {
            Self::Jpeg => ImageFormat::Jpeg,
            Self::Png => ImageFormat::Png,
            Self::Webp => ImageFormat::WebP,
        }
    }
}

pub fn image_error_status(error: ImageInputError) -> StatusCode {
    match error {
        ImageInputError::EncodedTooLarge
        | ImageInputError::DecodedTooLarge
        | ImageInputError::TotalDecodedTooLarge
        | ImageInputError::ImageCountExceeded
        | ImageInputError::DimensionsExceeded
        | ImageInputError::PixelBudgetExceeded
        | ImageInputError::TotalPixelBudgetExceeded
        | ImageInputError::TextTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
        _ => StatusCode::BAD_REQUEST,
    }
}

/// A request carries more images than [`MAX_IMAGE_COUNT`]; counted before
/// any image is decoded so the error can say how many it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageCountExceeded {
    pub count: usize,
}

impl ImageCountExceeded {
    pub fn check(count: usize) -> Result<(), Self> {
        if count > MAX_IMAGE_COUNT {
            Err(Self { count })
        } else {
            Ok(())
        }
    }

    pub fn message(self) -> String {
        format!(
            "A request may contain at most {MAX_IMAGE_COUNT} images, including images in \
             earlier messages; this request has {}.",
            self.count
        )
    }
}

impl std::fmt::Display for ImageCountExceeded {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(ImageInputError::ImageCountExceeded.code())
    }
}

impl std::error::Error for ImageCountExceeded {}

#[derive(Default)]
pub struct ImageRequestBudget {
    image_count: usize,
    total_image_bytes: usize,
    total_pixels: u64,
    total_text_bytes: usize,
}

impl ImageRequestBudget {
    pub fn add_text(&mut self, text: &str) -> Result<(), ImageInputError> {
        self.total_text_bytes = self
            .total_text_bytes
            .checked_add(text.len())
            .ok_or(ImageInputError::TextTooLarge)?;
        if self.total_text_bytes > MAX_TEXT_BYTES {
            return Err(ImageInputError::TextTooLarge);
        }
        Ok(())
    }

    pub fn decode_data_url(&mut self, url: &str) -> Result<Vec<u8>, ImageInputError> {
        if url.starts_with("http://") || url.starts_with("https://") {
            return Err(ImageInputError::RemoteUrlForbidden);
        }
        let rest = url
            .strip_prefix("data:")
            .ok_or(ImageInputError::DataUrlInvalid)?;
        let (metadata, data) = rest
            .split_once(',')
            .ok_or(ImageInputError::DataUrlInvalid)?;
        let media_type = metadata
            .strip_suffix(";base64")
            .ok_or(ImageInputError::DataUrlInvalid)?;
        self.decode_base64(media_type, data)
    }

    pub fn decode_base64(
        &mut self,
        media_type: &str,
        data: &str,
    ) -> Result<Vec<u8>, ImageInputError> {
        let media_type = SupportedImageMediaType::parse(media_type)?;
        if data.len() > MAX_IMAGE_BASE64_BYTES {
            return Err(ImageInputError::EncodedTooLarge);
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| ImageInputError::DataUrlInvalid)?;
        self.add_image_bytes(bytes, Some(media_type))
    }

    pub fn add_upload(
        &mut self,
        media_type: Option<&str>,
        bytes: Vec<u8>,
    ) -> Result<Vec<u8>, ImageInputError> {
        let media_type = media_type.map(SupportedImageMediaType::parse).transpose()?;
        self.add_image_bytes(bytes, media_type)
    }

    fn add_image_bytes(
        &mut self,
        bytes: Vec<u8>,
        declared_media_type: Option<SupportedImageMediaType>,
    ) -> Result<Vec<u8>, ImageInputError> {
        self.image_count = self
            .image_count
            .checked_add(1)
            .ok_or(ImageInputError::ImageCountExceeded)?;
        if self.image_count > MAX_IMAGE_COUNT {
            return Err(ImageInputError::ImageCountExceeded);
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(ImageInputError::DecodedTooLarge);
        }
        let (width, height, actual_format) = inspect_image(&bytes)?;
        if let Some(media_type) = declared_media_type {
            if actual_format != media_type.format() {
                return Err(ImageInputError::MediaTypeUnsupported);
            }
        }
        if width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
            return Err(ImageInputError::DimensionsExceeded);
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ImageInputError::PixelBudgetExceeded)?;
        if pixels > MAX_IMAGE_PIXELS {
            return Err(ImageInputError::PixelBudgetExceeded);
        }
        self.total_image_bytes = self
            .total_image_bytes
            .checked_add(bytes.len())
            .ok_or(ImageInputError::TotalDecodedTooLarge)?;
        if self.total_image_bytes > MAX_TOTAL_IMAGE_BYTES {
            return Err(ImageInputError::TotalDecodedTooLarge);
        }
        self.total_pixels = self
            .total_pixels
            .checked_add(pixels)
            .ok_or(ImageInputError::TotalPixelBudgetExceeded)?;
        if self.total_pixels > MAX_TOTAL_IMAGE_PIXELS {
            return Err(ImageInputError::TotalPixelBudgetExceeded);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;
    use std::io::Cursor;

    #[test]
    fn remote_urls_are_rejected_with_stable_code() {
        let error = ImageRequestBudget::default()
            .decode_data_url("https://example.com/image.png")
            .unwrap_err();
        assert_eq!(error.code(), "image_remote_url_forbidden");
    }

    #[test]
    fn encoded_size_is_checked_before_decode() {
        let oversized = "A".repeat(MAX_IMAGE_BASE64_BYTES + 1);
        let error = ImageRequestBudget::default()
            .decode_data_url(&format!("data:image/png;base64,{oversized}"))
            .unwrap_err();
        assert_eq!(error, ImageInputError::EncodedTooLarge);
    }

    #[test]
    fn unsupported_media_type_is_rejected() {
        let error = ImageRequestBudget::default()
            .decode_data_url("data:image/svg+xml;base64,PHN2Zz4=")
            .unwrap_err();
        assert_eq!(error, ImageInputError::MediaTypeUnsupported);
    }

    #[test]
    fn oversized_dimensions_are_rejected_from_metadata() {
        let image = DynamicImage::new_rgba8(MAX_IMAGE_SIDE + 1, 1);
        let mut png = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let encoded = base64::engine::general_purpose::STANDARD.encode(png);
        let error = ImageRequestBudget::default()
            .decode_data_url(&format!("data:image/png;base64,{encoded}"))
            .unwrap_err();
        assert_eq!(error, ImageInputError::DimensionsExceeded);
    }

    #[test]
    fn image_count_and_text_budgets_are_enforced() {
        const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let mut budget = ImageRequestBudget::default();
        for _ in 0..MAX_IMAGE_COUNT {
            budget
                .decode_data_url(&format!("data:image/png;base64,{PNG}"))
                .unwrap();
        }
        assert_eq!(
            budget
                .decode_data_url(&format!("data:image/png;base64,{PNG}"))
                .unwrap_err(),
            ImageInputError::ImageCountExceeded
        );

        let mut budget = ImageRequestBudget::default();
        assert_eq!(
            budget
                .add_text(&"x".repeat(MAX_TEXT_BYTES + 1))
                .unwrap_err(),
            ImageInputError::TextTooLarge
        );
    }

    #[test]
    fn multipart_upload_validates_declared_type_against_image_bytes() {
        let image = DynamicImage::new_rgba8(2, 2);
        let mut png = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        assert!(ImageRequestBudget::default()
            .add_upload(Some("image/png"), png.clone())
            .is_ok());
        assert_eq!(
            ImageRequestBudget::default()
                .add_upload(Some("image/jpeg"), png)
                .unwrap_err(),
            ImageInputError::MediaTypeUnsupported
        );
    }
}
