use std::path::Path;
use thiserror::Error;

/// Errors returned when saving rendered images to disk.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error(
        "buffer size mismatch: expected {expected} bytes for {width}x{height} RGBA, got {actual}"
    )]
    BufferSizeMismatch {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Saves an RGBA8 image buffer to disk (PNG or JPEG based on file extension; defaults to PNG).
pub fn save_rgba_image(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), ExportError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        return Err(ExportError::BufferSizeMismatch {
            width,
            height,
            expected,
            actual: rgba.len(),
        });
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec()).ok_or(
        ExportError::BufferSizeMismatch {
            width,
            height,
            expected,
            actual: rgba.len(),
        },
    )?;

    if ext == "jpg" || ext == "jpeg" {
        let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
        rgb.save_with_format(path, image::ImageFormat::Jpeg)?;
    } else {
        img.save_with_format(path, image::ImageFormat::Png)?;
    }
    Ok(())
}
