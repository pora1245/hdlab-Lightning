//! Bounded single-frame PNG/JPEG decoding for the mock 32x32 RGB tile recipe.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits};
use std::io::Cursor;

#[derive(Clone, Copy)]
pub struct Bounds {
    pub max_pixels: u64,
    pub max_tiles: u64,
    pub max_encoded: usize,
}
impl Default for Bounds {
    fn default() -> Self {
        Self {
            max_pixels: 4194304,
            max_tiles: 4096,
            max_encoded: 6 << 20,
        }
    }
}
pub struct Tiles {
    pub grid: [u32; 2],
    pub rgb_bf16: Vec<u16>,
}
fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
pub fn preprocess(urls: &[String], bounds: Bounds) -> Result<Vec<Tiles>> {
    ensure!(urls.len() <= 16 && (urls.is_empty() || cfg!(feature = "capability-vision")));
    let mut remaining = bounds;
    let mut pending = Vec::new();
    for url in urls {
        let (mime, payload) = url.split_once(',').context("expected inline image")?;
        let format = match mime {
            "data:image/png;base64" => ImageFormat::Png,
            "data:image/jpeg;base64" => ImageFormat::Jpeg,
            _ => anyhow::bail!("only base64 PNG and JPEG are enabled"),
        };
        remaining.max_encoded = remaining
            .max_encoded
            .checked_sub(payload.len())
            .context("encoded image limit")?;
        let bytes = STANDARD.decode(payload)?;
        ensure!(image::guess_format(&bytes)? == format);
        let mut limits = Limits::default();
        limits.max_image_height = Some(8192);
        limits.max_image_width = Some(8192);
        limits.max_alloc = Some(bounds.max_pixels.checked_mul(16).context("decoder bound")?);
        let mut reader = ImageReader::with_format(Cursor::new(&bytes), format);
        reader.limits(limits.clone());
        let (width, height) = reader.into_dimensions()?;
        ensure!(width > 0 && height > 0 && width <= 8192 && height <= 8192);
        let pixels = u64::from(width) * u64::from(height);
        let grid = [height.div_ceil(32), width.div_ceil(32)];
        let count = u64::from(grid[0]) * u64::from(grid[1]);
        remaining.max_pixels = remaining
            .max_pixels
            .checked_sub(pixels)
            .context("pixel limit")?;
        remaining.max_tiles = remaining
            .max_tiles
            .checked_sub(count)
            .context("tile limit")?;
        if format == ImageFormat::Png {
            let decoder =
                image::codecs::png::PngDecoder::with_limits(Cursor::new(&bytes), limits.clone())?;
            ensure!(!decoder.is_apng()?, "animated image");
        }
        pending.push((bytes, format, limits, width, height, grid, count));
    }
    // Check the aggregate before allocating decoded pixels for any image.
    let mut result = Vec::new();
    for (bytes, format, limits, width, height, grid, count) in pending {
        let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
        reader.limits(limits);
        let pixels = reader.decode()?.into_rgb8();
        ensure!(pixels.dimensions() == (width, height));
        let mut rgb_bf16 = Vec::with_capacity(
            usize::try_from(count)?
                .checked_mul(32 * 32 * 3)
                .context("tile overflow")?,
        );
        for row in 0..grid[0] {
            for col in 0..grid[1] {
                for y in 0..32 {
                    for x in 0..32 {
                        let (px, py) = (col * 32 + x, row * 32 + y);
                        let rgb = if px < width && py < height {
                            pixels.get_pixel(px, py).0
                        } else {
                            [0; 3]
                        };
                        rgb_bf16.extend(rgb.map(|v| bf16(f32::from(v) / 255.)));
                    }
                }
            }
        }
        result.push(Tiles { grid, rgb_bf16 });
    }
    Ok(result)
}
