//! Bounded first-frame raster decoding for Qwen, Glimmer and the mock RGB tile recipe.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::metadata::Orientation;
use image::{ImageDecoder, ImageFormat, ImageReader, Limits};
use std::io::{self, BufRead, Cursor, Read, Seek};

#[derive(Clone, Copy)]
pub struct Bounds {
    pub max_pixels: u64,
    pub max_tiles: u64,
    pub max_encoded: usize,
}
impl Default for Bounds {
    fn default() -> Self {
        Self {
            max_pixels: 16_777_216,
            max_tiles: 4096,
            max_encoded: 16 << 20,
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
    decode(urls, bounds, Recipe::Mock)
}
#[derive(PartialEq, Copy, Clone)]
enum Recipe {
    Mock,
    Glimmer,
    Qwen,
}
// Qwen smart_resize in merged 32-pixel grid units.
fn qwen_smart_resize(height: u32, width: u32, cap: u64) -> Result<[u32; 2]> {
    ensure!(cap > 0, "vision disabled or image limit exceeded");
    let max_pixels = cap * 1024;
    let min_pixels = 65_536u64.min(max_pixels);
    let dims = [f64::from(height), f64::from(width)];
    let pixels = dims[0] * dims[1];
    let mut grid = dims.map(|n| ((n / 32.).round_ties_even() as u32).max(1));
    let rounded = u64::from(grid[0]) * u64::from(grid[1]) * 1024;
    if rounded > max_pixels {
        let beta = (pixels / max_pixels as f64).sqrt();
        grid = dims.map(|n| ((n / beta / 32.).floor() as u32).max(1));
    } else if rounded < min_pixels {
        let beta = (min_pixels as f64 / pixels).sqrt();
        grid = dims.map(|n| (n * beta / 32.).ceil() as u32);
    }
    // Ceil or a one-tile minimum can exceed the remaining budget.
    // Trim the axis scaled up more, preserving the other where possible.
    if u64::from(grid[0]) * u64::from(grid[1]) > cap {
        let trim = usize::from(grid[1] * height > grid[0] * width);
        grid[1 - trim] = grid[1 - trim].min(cap as u32);
        grid[trim] = (cap / u64::from(grid[1 - trim])) as u32;
    }
    Ok(grid)
}

fn mime_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn parse_data_url(url: &str) -> Result<(Option<ImageFormat>, &str)> {
    const INVALID: &str = "expected an inline data:[image/type];base64 URL";
    let (header, payload) = url.split_once(',').context(INVALID)?;
    ensure!(
        header.len() <= 1024
            && header
                .bytes()
                .all(|b| b.is_ascii_graphic() || matches!(b, b' ' | b'\t')),
        INVALID
    );
    let (scheme, rest) = header.trim().split_at_checked(5).context(INVALID)?;
    ensure!(scheme.eq_ignore_ascii_case("data:"), INVALID);
    let mut parts = rest.split(';').map(str::trim);
    let mime = parts.next().context(INVALID)?.to_ascii_lowercase();
    ensure!(
        parts
            .next_back()
            .is_some_and(|s| s.eq_ignore_ascii_case("base64")),
        INVALID
    );
    for param in parts {
        let (key, value) = param.split_once('=').context(INVALID)?;
        let value = value.trim();
        let quoted = value
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .is_some_and(|v| !v.contains(['"', '\\']));
        ensure!(
            mime_token(key.trim()) && (mime_token(value) || quoted),
            INVALID
        );
    }
    let hint = match mime.as_str() {
        "image/svg+xml" => anyhow::bail!("SVG is a vector format. Supply a raster image instead"),
        "image/tga" | "image/x-tga" | "image/x-targa" => Some(ImageFormat::Tga),
        "" | "application/octet-stream" => None,
        other if other.strip_prefix("image/").is_some_and(mime_token) => None,
        _ => anyhow::bail!(INVALID),
    };
    Ok((hint, payload))
}

fn raster_format(bytes: &[u8], hint: Option<ImageFormat>) -> Result<ImageFormat> {
    match image::guess_format(bytes) {
        // image 0.25.10 reports reading_enabled() == false for DDS despite its decoder.
        Ok(format) if format == ImageFormat::Dds || format.reading_enabled() => Ok(format),
        Err(_) if hint == Some(ImageFormat::Tga) => Ok(ImageFormat::Tga),
        _ => anyhow::bail!(
            "unsupported raster image. Expected PNG, JPEG, WebP, GIF, BMP, ICO, TIFF, PNM, QOI, HDR, OpenEXR, farbfeld, DDS or TGA (declare image/tga)"
        ),
    }
}

// Walk block boundaries without decompressing LZW data. The logical screen
// dimensions alone do not bound the buffer needed for an individual frame.
fn check_gif(b: &[u8], (sw, sh): (u32, u32)) -> Result<()> {
    fn table(flags: u8) -> usize {
        if flags & 0x80 != 0 {
            3usize << ((flags & 7) + 1)
        } else {
            0
        }
    }

    let (header, rest) = b.split_first_chunk::<13>().context("short GIF")?;
    let mut blocks = rest.get(table(header[10])..).context("short GIF")?;
    let mut has_frame = false;
    loop {
        match blocks.first() {
            Some(0x21) => blocks = blocks.get(2..).context("short GIF")?,
            Some(0x2c) => {
                has_frame = true;
                let d = blocks.get(1..10).context("short GIF")?;
                let field = |i: usize| u32::from(u16::from_le_bytes([d[i], d[i + 1]]));
                let (left, top, fw, fh) = (field(0), field(2), field(4), field(6));
                ensure!(
                    fw > 0 && fh > 0 && left + fw <= sw && top + fh <= sh,
                    "GIF frame outside canvas"
                );
                // Skip the descriptor, local table and LZW minimum code size.
                blocks = blocks.get(11 + table(d[8])..).context("short GIF")?;
            }
            _ => break,
        }
        // Both extensions and image data end with a zero-length sub-block.
        loop {
            let (&len, rest) = blocks.split_first().context("short GIF")?;
            blocks = rest.get(usize::from(len)..).context("short GIF")?;
            if len == 0 {
                break;
            }
        }
    }
    ensure!(has_frame, "empty GIF");
    Ok(())
}

// IcoDecoder opens embedded PNGs without limits. Select the same entry before
// constructing either reader, including its preference for the last entry on ties.
fn ico_entry(bytes: &[u8]) -> Result<(std::ops::Range<usize>, (u32, u32))> {
    let (header, rest) = bytes.split_first_chunk::<6>().context("short ICO")?;
    let count = u16::from_le_bytes([header[4], header[5]]) as usize;
    ensure!(
        header[..4] == [0, 0, 1, 0] && count > 0,
        "invalid ICO directory"
    );
    let directory = rest.get(..16 * count).context("short ICO directory")?;
    let mut entries = directory.chunks_exact(16);
    let last = entries.next_back().context("empty ICO")?;
    let mut best = None;
    for entry in std::iter::once(last).chain(entries) {
        let dimension = |n: u8| if n == 0 { 256 } else { u32::from(n) };
        let dims = (dimension(entry[0]), dimension(entry[1]));
        let depth = u16::from_le_bytes([entry[6], entry[7]]);
        ensure!(
            u16::from_le_bytes([entry[4], entry[5]]) <= 256 && depth <= 256,
            "invalid ICO entry"
        );
        let len = u32::from_le_bytes(entry[8..12].try_into()?) as usize;
        let start = u32::from_le_bytes(entry[12..16].try_into()?) as usize;
        let end = start.checked_add(len).context("ICO entry overflow")?;
        ensure!(
            len >= 8 && start >= 6 + directory.len() && end <= bytes.len(),
            "invalid ICO entry bounds"
        );
        let score = (depth, dims.0 * dims.1);
        if best.as_ref().is_none_or(|(old, _, _)| score > *old) {
            best = Some((score, start..end, dims));
        }
    }
    let (_, range, dims) = best.context("empty ICO")?;
    Ok((range, dims))
}

// Seeks to shared TIFF strips or tiles must never replenish the read budget.
struct BudgetReader<R> {
    inner: R,
    remaining: usize,
}

impl<R: Read> Read for BudgetReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 && !buf.is_empty() {
            return Err(io::Error::other("TIFF read budget exceeded"));
        }
        let len = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..len])?;
        self.remaining -= n;
        Ok(n)
    }
}

impl<R: Seek> Seek for BudgetReader<R> {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl<R: BufRead> BufRead for BudgetReader<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        let buf = self.inner.fill_buf()?;
        if self.remaining == 0 && !buf.is_empty() {
            return Err(io::Error::other("TIFF read budget exceeded"));
        }
        Ok(&buf[..buf.len().min(self.remaining)])
    }

    fn consume(&mut self, amt: usize) {
        self.inner.consume(amt);
        self.remaining -= amt;
    }
}

fn image_reader(
    bytes: &[u8],
    format: ImageFormat,
    tiff_budget: Option<usize>,
) -> ImageReader<BudgetReader<Cursor<&[u8]>>> {
    ImageReader::with_format(
        BudgetReader {
            inner: Cursor::new(bytes),
            remaining: tiff_budget.unwrap_or(usize::MAX),
        },
        format,
    )
}

fn check_tiff(bytes: &[u8], decoder_bytes: u64) -> Result<usize> {
    use tiff::{
        decoder::{ChunkType, Decoder, Limits},
        tags::{CompressionMethod, Tag},
    };
    let budget = usize::try_from(decoder_bytes)?;
    let mut limits = Limits::default();
    limits.decoding_buffer_size = budget;
    limits.ifd_value_size = budget;
    limits.intermediate_buffer_size = budget;
    let mut decoder = Decoder::new(Cursor::new(bytes))?.with_limits(limits);
    let compression = decoder
        .find_tag_unsigned::<u16>(Tag::Compression)?
        .and_then(CompressionMethod::from_u16);
    ensure!(
        !matches!(
            compression,
            Some(CompressionMethod::JPEG | CompressionMethod::ModernJPEG)
        ),
        "unsupported TIFF JPEG compression"
    );
    let (width, height) = decoder.dimensions()?;
    ensure!(
        (1..=8192).contains(&width) && (1..=8192).contains(&height),
        "TIFF dimension limit"
    );
    let samples = decoder
        .find_tag_unsigned::<u64>(Tag::SamplesPerPixel)?
        .unwrap_or(1);
    ensure!((1..=4).contains(&samples), "TIFF sample count");
    let bits = decoder
        .find_tag_unsigned_vec::<u64>(Tag::BitsPerSample)?
        .unwrap_or_else(|| vec![1]);
    let depth = bits
        .into_iter()
        .max()
        .context("missing TIFF sample depth")?;
    ensure!((1..=32).contains(&depth), "TIFF sample depth");

    let planes = match decoder.find_tag_unsigned::<u16>(Tag::PlanarConfiguration)? {
        Some(2) => samples,
        _ => 1,
    };
    let row_samples = samples / planes;
    let (w, h, chunks) = match decoder.get_chunk_type() {
        ChunkType::Tile => {
            // Charge the full tile, including edge padding.
            let (w, h) = decoder.chunk_dimensions();
            ensure!(
                (1..=8192).contains(&w) && (1..=8192).contains(&h),
                "TIFF chunk dimension limit"
            );
            (w, h, u64::from(decoder.tile_count()?))
        }
        ChunkType::Strip => {
            // RowsPerStrip may be u32::MAX for a single strip.
            let (_, rows_per_strip) = decoder.chunk_dimensions();
            ensure!(rows_per_strip > 0, "TIFF chunk dimension limit");
            let strip_h = rows_per_strip.min(height);
            let strip_count = u64::from(height.div_ceil(strip_h));
            (width, strip_h, strip_count * planes)
        }
    };
    ensure!((1..=16384).contains(&chunks), "TIFF chunk count limit");
    let row_bytes = u64::from(w)
        .checked_mul(row_samples)
        .and_then(|n| n.checked_mul(depth))
        .context("TIFF row overflow")?
        .div_ceil(8);
    ensure!(
        row_bytes <= decoder_bytes
            && row_bytes
                .checked_mul(u64::from(h))
                .and_then(|n| n.checked_mul(chunks))
                .is_some_and(|n| n <= decoder_bytes),
        "TIFF chunk budget"
    );

    let base = bytes.len().saturating_mul(2).clamp(1 << 20, 32 << 20);
    // flate2 can read ahead past each strip or tile. The chunk limit above
    // bounds this allowance to 512 MiB per pass, including planar strips.
    if matches!(
        compression,
        Some(CompressionMethod::Deflate | CompressionMethod::OldDeflate)
    ) {
        let extra = chunks.saturating_mul(bytes.len().min(32 << 10) as u64);
        return Ok(base.saturating_add(usize::try_from(extra).unwrap_or(usize::MAX)));
    }
    Ok(base)
}

// RIFF sizes exclude the header and the padding byte for odd-sized chunks.
fn webp_chunk<'a>(chunks: &mut &'a [u8]) -> Result<(&'a [u8], &'a [u8])> {
    let (header, rest) = chunks
        .split_first_chunk::<8>()
        .context("short WebP header")?;
    let size = u32::from_le_bytes(header[4..].try_into()?) as usize;
    let data = rest.get(..size).context("short WebP chunk")?;
    *chunks = rest
        .get(size + (size & 1)..)
        .context("short WebP padding")?;
    Ok((&header[..4], data))
}

// image-webp 0.2.5 checks lossy dimensions only after allocating VP8 buffers.
fn check_webp_frame(kind: &[u8], data: &[u8], canvas: (u32, u32)) -> Result<()> {
    let dims = match kind {
        b"VP8 " => {
            ensure!(data.len() >= 10, "short VP8 header");
            let width = u16::from_le_bytes([data[6], data[7]]) & 0x3fff;
            let height = u16::from_le_bytes([data[8], data[9]]) & 0x3fff;
            (u32::from(width), u32::from(height))
        }
        b"VP8L" => {
            ensure!(data.len() >= 5, "short VP8L header");
            // Two 14-bit dimensions, each stored minus one after the signature.
            let bits = u32::from_le_bytes(data[1..5].try_into()?);
            ((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1)
        }
        _ => anyhow::bail!("missing WebP bitstream"),
    };
    ensure!(dims == canvas, "WebP canvas mismatch");
    Ok(())
}

fn check_webp_canvas(bytes: &[u8], canvas: (u32, u32)) -> Result<()> {
    let (header, rest) = bytes.split_first_chunk::<12>().context("short WebP")?;
    let size = u32::from_le_bytes(header[4..8].try_into()?) as usize;
    ensure!(
        8 + (size as u64) + (size & 1) as u64 == bytes.len() as u64,
        "invalid WebP RIFF length"
    );
    let mut chunks = rest
        .get(..size.checked_sub(4).context("invalid RIFF size")?)
        .context("short WebP")?;
    let mut animated = false;
    let mut found = false;
    while !chunks.is_empty() {
        let (kind, data) = webp_chunk(&mut chunks)?;
        match kind {
            b"VP8X" => {
                ensure!(data.len() == 10 && !found, "invalid VP8X");
                animated = data[0] & 2 != 0;
            }
            b"ANMF" => {
                ensure!(animated && data.len() >= 16, "invalid WebP animation frame");
                let field = |i: usize| u32::from_le_bytes([data[i], data[i + 1], data[i + 2], 0]);
                let (x, y, w, h) = (2 * field(0), 2 * field(3), field(6) + 1, field(9) + 1);
                ensure!(
                    x + w <= canvas.0 && y + h <= canvas.1,
                    "WebP frame outside canvas"
                );
                let mut frame = &data[16..];
                if frame.starts_with(b"ALPH") {
                    webp_chunk(&mut frame)?;
                    ensure!(frame.starts_with(b"VP8 "), "WebP ALPH requires VP8");
                }
                let (kind, bitstream) = webp_chunk(&mut frame)?;
                check_webp_frame(kind, bitstream, (w, h))?;
                found = true;
            }
            b"ALPH" => {
                ensure!(
                    !animated && !found && chunks.starts_with(b"VP8 "),
                    "WebP ALPH requires VP8"
                );
            }
            b"VP8 " | b"VP8L" => {
                ensure!(!animated && !found, "unexpected WebP frame");
                check_webp_frame(kind, data, canvas)?;
                found = true;
            }
            _ => {}
        }
    }
    ensure!(found, "missing WebP frame");
    Ok(())
}

// image exposes only the EXR display window. A cropped image may still require
// decompressing a much larger data window, including channels other than RGBA.
fn check_exr(bytes: &[u8], max_alloc: u64) -> Result<u64> {
    let reader = exr::block::read(Cursor::new(bytes), false)?;
    let [header] = reader.headers() else {
        anyhow::bail!("multi-layer EXR not supported");
    };
    let chunk_count = header.chunk_count;
    ensure!(chunk_count <= 16_384, "too many EXR chunks");
    let size = header.layer_size;
    ensure!(
        (1..=8192).contains(&size.width()) && (1..=8192).contains(&size.height()),
        "EXR data window limit"
    );
    let pixels = size.area() as u64;
    ensure!(
        pixels
            .checked_mul(header.channels.bytes_per_pixel as u64)
            .is_some_and(|n| n <= max_alloc),
        "EXR channel limit"
    );
    let block = header.max_block_pixel_size();
    ensure!(
        (block.width() as u64)
            .checked_mul(block.height() as u64)
            .and_then(|n| n.checked_mul(header.channels.bytes_per_pixel as u64))
            .and_then(|n| n.checked_mul(chunk_count as u64))
            .is_some_and(|n| n <= max_alloc),
        "EXR chunk budget"
    );
    Ok(pixels)
}

fn decode(urls: &[String], bounds: Bounds, recipe: Recipe) -> Result<Vec<Tiles>> {
    ensure!(urls.len() <= 16 && (urls.is_empty() || cfg!(feature = "capability-vision")));
    let mut remaining = bounds;
    // Keep the input decoder bounded independently of the GPU grid. A
    // large source can be downsampled to a smaller Qwen profile budget.
    if recipe == Recipe::Qwen {
        remaining.max_tiles = remaining.max_tiles.min(bounds.max_pixels / 1024);
        remaining.max_pixels = Bounds::default().max_pixels;
    }
    let decoder_bytes = remaining
        .max_pixels
        .checked_mul(16)
        .context("decoder bound")?;
    let mut pending = Vec::new();
    for url in urls {
        let (hint, payload) = parse_data_url(url)?;
        remaining.max_encoded = remaining
            .max_encoded
            .checked_sub(payload.len())
            .context("encoded image limit")?;
        let bytes = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = payload
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            STANDARD.decode(&cleaned)?
        } else {
            STANDARD.decode(payload)?
        };
        let mut format = raster_format(&bytes, hint)?;
        let mut source = 0..bytes.len();
        let mut ico_dims = None;
        if format == ImageFormat::Ico {
            let (range, dims) = ico_entry(&bytes)?;
            if bytes[range.clone()].starts_with(b"\x89PNG\r\n\x1a\n") {
                source = range;
                format = ImageFormat::Png;
                ico_dims = Some(dims);
            }
        }
        let (data_pixels, tiff_budget) = match format {
            ImageFormat::Tiff => (0, Some(check_tiff(&bytes, decoder_bytes)?)),
            ImageFormat::OpenExr => (check_exr(&bytes, decoder_bytes)?, None),
            _ => (0, None),
        };
        let mut limits = Limits::default();
        limits.max_image_height = Some(8192);
        limits.max_image_width = Some(8192);
        limits.max_alloc = Some(decoder_bytes);
        let mut reader = image_reader(&bytes[source.clone()], format, tiff_budget);
        reader.limits(limits.clone());
        let mut decoder = reader.into_decoder()?;
        let (width, height) = decoder.dimensions();
        ensure!(width > 0 && height > 0 && width <= 8192 && height <= 8192);
        if let Some(dims) = ico_dims {
            ensure!(
                dims == (width.min(256), height.min(256)),
                "ICO dimensions mismatch"
            );
        }
        match format {
            ImageFormat::Gif => check_gif(&bytes, (width, height))?,
            ImageFormat::WebP => check_webp_canvas(&bytes, (width, height))?,
            _ => {}
        }
        // ImageReader::decode reserves this output buffer again during the second pass.
        ensure!(decoder.total_bytes() <= decoder_bytes, "decoder bound");
        let orientation = decoder.orientation()?;
        drop(decoder);
        let (width, height) = match orientation {
            Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH => (height, width),
            _ => (width, height),
        };
        let pixels = data_pixels.max(u64::from(width) * u64::from(height));
        let grid = if recipe == Recipe::Qwen {
            qwen_smart_resize(height, width, remaining.max_tiles.min(4096))?
        } else if recipe == Recipe::Glimmer {
            smart_resize(height, width, bounds.max_tiles.min(4096) as u32)?
        } else {
            [height.div_ceil(32), width.div_ceil(32)]
        };
        let count = u64::from(grid[0]) * u64::from(grid[1]);
        remaining.max_pixels = remaining
            .max_pixels
            .checked_sub(pixels)
            .context("pixel limit")?;
        remaining.max_tiles = remaining
            .max_tiles
            .checked_sub(count)
            .context("tile limit")?;
        pending.push((
            (bytes, source, tiff_budget),
            format,
            limits,
            orientation,
            width,
            height,
            grid,
            count,
        ));
    }
    // Check the aggregate before allocating decoded pixels for any image.
    let mut result = Vec::new();
    for ((bytes, source, tiff_budget), format, limits, orientation, width, height, grid, count) in
        pending
    {
        let mut reader = image_reader(&bytes[source], format, tiff_budget);
        reader.limits(limits);
        // The still-image API reads frame zero for GIF/WebP and the default PNG for APNG.
        let mut image = reader.decode()?;
        image.apply_orientation(orientation);
        let pixels = image.into_rgb8();
        ensure!(pixels.dimensions() == (width, height));
        if recipe == Recipe::Qwen {
            let [h, w] = grid;
            let resized = image::imageops::resize(
                &pixels,
                w * 32,
                h * 32,
                image::imageops::FilterType::CatmullRom,
            );
            let mut patches = Vec::with_capacity(count as usize * 4 * 1536);
            for block in 0..h * w {
                for inner in 0..4 {
                    let x0 = (block % w) * 32 + (inner % 2) * 16;
                    let y0 = (block / w) * 32 + (inner / 2) * 16;
                    for channel in 0..3 {
                        let start = patches.len();
                        for y in y0..y0 + 16 {
                            for x in x0..x0 + 16 {
                                let v = resized.get_pixel(x, y)[channel];
                                patches.push(bf16((f32::from(v) / 255. - 0.5) * 2.));
                            }
                        }
                        patches.extend_from_within(start..);
                    }
                }
            }
            result.push(Tiles {
                grid: [h * 2, w * 2],
                rgb_bf16: patches,
            });
            continue;
        }
        if recipe == Recipe::Glimmer {
            let [h, w] = grid.map(|n| n * 2);
            let resized = image::imageops::resize(
                &pixels,
                w * 14,
                h * 14,
                image::imageops::FilterType::Lanczos3,
            );
            let mut patches = Vec::with_capacity(count as usize * 4 * 1176);
            for row in 0..h {
                for col in 0..w {
                    let start = patches.len();
                    for channel in 0..3 {
                        for y in 0..14 {
                            for x in 0..14 {
                                let v = resized.get_pixel(col * 14 + x, row * 14 + y)[channel];
                                patches.push(bf16((f32::from(v) / 255.0 - 0.5) * 2.0));
                            }
                        }
                    }
                    patches.extend_from_within(start..);
                }
            }
            result.push(Tiles {
                grid: [h, w],
                rgb_bf16: patches,
            });
            continue;
        }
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

// Search in merged (28px) units, as in MuseGlimmerImageProcessor.resize.
fn smart_resize(height: u32, width: u32, cap: u32) -> Result<[u32; 2]> {
    ensure!(cap > 0, "vision disabled");
    let (mut h, mut w) = (height as f64 / 28., width as f64 / 28.);
    let ratio = w / h;
    if h * w > cap as f64 {
        h = (cap as f64 / ratio).sqrt();
        w = h * ratio;
    }
    let mut best = None;
    let mut error = f64::INFINITY;
    for y in [h.floor(), h.ceil()] {
        for x in [w.floor(), w.ceil()] {
            if x < 1. || y < 1. || x * y > cap as f64 {
                continue;
            }
            let diff = (y / x - height as f64 / width as f64).abs();
            if diff < error {
                best = Some([y as u32, x as u32]);
                error = diff;
            }
        }
    }
    let grid = best.unwrap_or([h, w].map(|v| (v.round_ties_even() as u32).max(1)));
    ensure!(
        grid[0] * grid[1] <= cap,
        "image aspect ratio exceeds token cap"
    );
    Ok(grid)
}

pub fn glimmer(urls: &[String], bounds: Bounds) -> Result<Vec<hdlab_worker::ImageSpan>> {
    spans(decode(urls, bounds, Recipe::Glimmer)?)
}
pub fn qwen38(urls: &[String], bounds: Bounds) -> Result<Vec<hdlab_worker::ImageSpan>> {
    spans(decode(urls, bounds, Recipe::Qwen)?)
}
fn spans(tiles: Vec<Tiles>) -> Result<Vec<hdlab_worker::ImageSpan>> {
    use sha2::{Digest, Sha256};
    tiles
        .into_iter()
        .map(|t| {
            let [h, w] = t.grid;
            let grid = [1, h, w];
            let mut hash = Sha256::new();
            for n in grid {
                hash.update(n.to_le_bytes());
            }
            for v in &t.rgb_bf16 {
                hash.update(v.to_le_bytes());
            }
            Ok(hdlab_worker::ImageSpan {
                first_token: 0,
                token_count: h * w / 4,
                grid,
                sha256: hash.finalize().into(),
                patches: t.rgb_bf16,
            })
        })
        .collect()
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn glimmer_oracle() -> Result<()> {
    let root =
        std::path::PathBuf::from(std::env::var("HDLAB_TEST_VISION_ORACLE").unwrap_or_default());
    if root.as_os_str().is_empty() || !root.exists() {
        return Ok(());
    }
    for (name, grid) in [("sq224", [1, 16, 16]), ("rect448x336", [1, 24, 32])] {
        let png = std::fs::read(root.join(format!("{name}.png")))?;
        let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
        let img = glimmer(&[url], Bounds::default())?.pop().unwrap();
        assert_eq!(img.grid, grid);
        let pv = std::fs::read(root.join(format!("{name}_pv.f32")))?;
        assert_eq!(pv.len(), img.patches.len() * 4);
        let (mut a, mut b, mut dot) = (0., 0., 0.);
        for (&v, bytes) in img.patches.iter().zip(pv.as_chunks::<4>().0) {
            let x = f32::from_bits(u32::from(v) << 16) as f64;
            let y = f32::from_le_bytes(*bytes) as f64;
            a += x * x;
            b += y * y;
            dot += x * y;
        }
        let cos = dot / (a * b).sqrt();
        eprintln!("{name} cosine={cos}");
        assert!(cos > 0.999);
    }
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn glimmer_resized_jpeg_identity() -> Result<()> {
    let bounds = Bounds {
        max_tiles: 4,
        ..Default::default()
    };
    let process = |color| {
        let mut encoded = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(101, 101, image::Rgb(color))
            .write_to(&mut encoded, ImageFormat::Jpeg)?;
        let url = format!(
            "data:image/jpeg;base64,{}",
            STANDARD.encode(encoded.into_inner())
        );
        Ok::<_, anyhow::Error>(glimmer(&[url], bounds)?.pop().unwrap())
    };
    let red = process([255, 0, 0])?;
    assert_eq!(red.grid, [1, 4, 4]);
    assert_eq!(red.token_count, 4);
    assert_eq!(red.patches.len(), 16 * 1176);
    assert_eq!(red.patches[..588], red.patches[588..1176]);
    assert_eq!(red.sha256, process([255, 0, 0])?.sha256);
    assert_ne!(red.sha256, process([0, 0, 255])?.sha256);
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn glimmer_lanczos_resize() -> Result<()> {
    for (side, cap, merged) in [(17, 4096, 1), (39, 4096, 1), (112, 4, 2)] {
        assert_eq!(smart_resize(side, side, cap)?, [merged; 2]);
        let pixels = image::RgbImage::from_fn(side, side, |x, y| {
            image::Rgb([(37 * x + 53 * y) as u8, 0, 0])
        });
        let mut png = Cursor::new(Vec::new());
        pixels.write_to(&mut png, ImageFormat::Png)?;
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        let bounds = Bounds {
            max_tiles: cap.into(),
            ..Default::default()
        };
        let img = glimmer(&[url], bounds)?.pop().unwrap();
        assert_eq!(img.grid, [1, merged * 2, merged * 2]);
        assert_eq!(img.token_count, merged * merged);
        let size = merged * 28;
        let expected =
            image::imageops::resize(&pixels, size, size, image::imageops::FilterType::Lanczos3);
        for y in 0..size {
            for x in 0..size {
                let patch = (y / 14) * (size / 14) + x / 14;
                let index = patch * 1176 + (y % 14) * 14 + x % 14;
                let red = f32::from(expected.get_pixel(x, y)[0]);
                assert_eq!(img.patches[index as usize], bf16((red / 255. - 0.5) * 2.));
            }
        }
    }
    Ok(())
}

#[test]
fn qwen_smart_resize_grids() -> Result<()> {
    // Transformers Qwen2VL smart_resize with factor 32 and a 4096-tile budget.
    for (h, w, expected) in [
        (64, 96, [7, 10]),
        (100, 100, [8, 8]),
        (224, 224, [8, 8]),
        (32, 2000, [2, 64]),
        (480, 640, [15, 20]),
        (1080, 1920, [34, 60]),
        (3000, 4000, [55, 73]),
    ] {
        assert_eq!(qwen_smart_resize(h, w, 4096)?, expected, "{h}x{w}");
    }
    assert_eq!(qwen_smart_resize(32, 2000, 64)?, [1, 64]);
    assert_eq!(qwen_smart_resize(64, 96, 64)?, [6, 10]);
    assert_eq!(qwen_smart_resize(32, 32, 16)?, [4, 4]);
    assert_eq!(qwen_smart_resize(32, 32, 3)?, [1, 2]);
    assert_eq!(qwen_smart_resize(32, 2000, 2)?, [1, 2]);
    assert_eq!(qwen_smart_resize(64, 96, 1)?, [1, 1]);
    assert!(qwen_smart_resize(64, 96, 0).is_err());
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn qwen38_merge_order_temporal_planes_and_cache() -> Result<()> {
    let source = |blue: u8| {
        image::RgbImage::from_fn(96, 64, |x, y| {
            image::Rgb([(x * 17) as u8, (y * 31) as u8, blue])
        })
    };
    let url = |blue| -> Result<String> {
        let rgb = source(blue);
        let mut png = Cursor::new(Vec::new());
        rgb.write_to(&mut png, ImageFormat::Png)?;
        Ok(format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        ))
    };
    let first = qwen38(&[url(255)?], Bounds::default())?;
    let img = &first[0];
    assert_eq!(img.grid, [1, 14, 20]);
    assert_eq!(img.token_count, 70);
    assert_eq!(img.patches.len(), 280 * 1536);
    let expected = image::imageops::resize(
        &source(255),
        320,
        224,
        image::imageops::FilterType::CatmullRom,
    );
    for y in 0..224 {
        for x in 0..320 {
            let patch = (y / 32 * 10 + x / 32) * 4 + y % 32 / 16 * 2 + x % 32 / 16;
            for (c, v) in expected
                .get_pixel(x as u32, y as u32)
                .0
                .into_iter()
                .enumerate()
            {
                for t in 0..2 {
                    let i = patch * 1536 + (c * 2 + t) * 256 + y % 16 * 16 + x % 16;
                    assert_eq!(img.patches[i], bf16((v as f32 / 255. - 0.5) * 2.));
                }
            }
        }
    }
    let second = qwen38(&[url(254)?], Bounds::default())?;
    let a = first[0].media_tag();
    let b = second[0].media_tag();
    assert_ne!(a, b);
    let ns = hdlab_core::state::Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 1,
    };
    let mut index = hdlab_core::state::PrefixIndex::default();
    let tokens = [248056; 160];
    index.insert_with_media(ns, 1, &tokens[..64], &[a], 1);
    assert_eq!(index.longest_with_media(ns, 1, &tokens, &[b]), None);
    assert_eq!(
        index.longest_with_media(
            ns,
            1,
            &tokens,
            &[
                a,
                hdlab_worker::MediaTag {
                    first_token: 80,
                    ..b
                }
            ]
        ),
        Some(1)
    );
    let small = qwen38(
        &[url(255)?],
        Bounds {
            max_tiles: 2,
            ..Bounds::default()
        },
    )?;
    assert!(small[0].token_count <= 2);
    let tiny = Bounds {
        max_pixels: 1024,
        ..Bounds::default()
    };
    assert_eq!(qwen38(&[url(255)?], tiny)?[0].grid, [1, 2, 2]);
    assert!(qwen38(&[url(255)?, url(254)?], tiny).is_err());
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
mod inline_images {
    use super::*;

    // 4x4 red libwebp fixtures. The alpha sample has VP8X flags 0x10,
    // a separate ALPH chunk (opacity 128), and the same lossy VP8 data.
    const VP8: &str = "UklGRkAAAABXRUJQVlA4IDQAAAAwAgCdASoEAAQAAMASJaACdLoB+AH4AARoAAD++iGX/3easNN39a3/9aOfron+tHP/WVgA";
    const VP8X: &str = "UklGRmQAAABXRUJQVlA4WAoAAAAQAAAAAwAAAwAAQUxQSAoAAAABB1DAiAhERP8DVlA4IDQAAAAwAgCdASoEAAQAAMASJaACdLoB+AH4AARoAAD++iGX/3easNN39a3/9aOfron+tHP/WVgA";
    const ANIMATED_WEBP: &str = "UklGRswAAABXRUJQVlA4WAoAAAACAAAAAwAAAwAAQU5JTQYAAAAAAAAAAABBTk1GTAAAAAAAAAAAAAMAAAMAAGQAAABWUDggNAAAADACAJ0BKgQABAAAwBIloAJ0ugH4AfgABGgAAP76IZf/d5qw03f1rf/1o5+uif60c/9ZWABBTk1GTAAAAAAAAAAAAAMAAAMAAGQAAABWUDggNAAAADACAJ0BKgQABAAAwBIloAJ0ugH4AfgABGgAAP76IZf/d5qw03f1rf/1o5+uif60c/9ZWAA=";

    fn red(format: ImageFormat) -> Result<String> {
        let mut buf = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 4, image::Rgb([255, 0, 0])).write_to(&mut buf, format)?;
        Ok(STANDARD.encode(buf.into_inner()))
    }

    #[test]
    fn static_images_in_all_recipes() -> Result<()> {
        let lossless = red(ImageFormat::WebP)?;
        assert_eq!(&STANDARD.decode(&lossless)?[12..16], b"VP8L");
        let alpha = STANDARD.decode(VP8X)?;
        assert_eq!(alpha[20], 0x10);
        let decoder = image::codecs::webp::WebPDecoder::new(Cursor::new(alpha))?;
        assert!(!decoder.has_animation());
        assert_eq!(decoder.color_type(), image::ColorType::Rgba8);

        let bounds = Bounds {
            max_tiles: 1,
            ..Default::default()
        };
        for url in [
            format!("data:image/webp;base64,{lossless}"),
            format!("data:image/webp;base64,{VP8}"),
            format!("data:image/webp;base64,{VP8X}"),
            format!("data:image/gif;base64,{}", red(ImageFormat::Gif)?),
        ] {
            let urls = &[url];
            let tiles = preprocess(urls, bounds)?;
            assert_eq!(tiles[0].grid, [1, 1]);
            let rgb = &tiles[0].rgb_bf16;
            for y in 0..32 {
                for x in 0..32 {
                    let i = (32 * y + x) * 3;
                    if x < 4 && y < 4 {
                        assert!(
                            rgb[i] >= bf16(0.98)
                                && rgb[i + 1] < bf16(0.02)
                                && rgb[i + 2] < bf16(0.02)
                        );
                    } else {
                        assert_eq!(rgb[i..i + 3], [0; 3]);
                    }
                }
            }
            for (spans, plane) in [(glimmer(urls, bounds)?, 196), (qwen38(urls, bounds)?, 512)] {
                assert_eq!(spans[0].grid, [1, 2, 2]);
                let channel = |i: usize| f32::from_bits(u32::from(spans[0].patches[i]) << 16);
                assert!(channel(0) > 0.95);
                assert!(channel(plane) < -0.95);
                assert!(channel(plane * 2) < -0.95);
            }
        }
        Ok(())
    }

    #[test]
    fn tolerant_data_urls() -> Result<()> {
        let png = red(ImageFormat::Png)?;
        let jpeg = red(ImageFormat::Jpeg)?;
        let urls = [
            format!("DATA:IMAGE/PNG;BASE64,{png}"),
            format!("data:image/jpg;base64,{jpeg}"),
            format!("data:image/jpeg;charset=utf-8;base64,{jpeg}"),
            format!(
                " DaTa: image/png ; a_b.c-d = yes ; charset=utf-8 ; Base64 , {}\r\n {}\t",
                &png[..7],
                &png[7..]
            ),
        ];
        let tiles = preprocess(&urls, Bounds::default())?;
        assert_eq!(tiles[0].rgb_bf16, tiles[3].rgb_bf16);
        assert_eq!(tiles[1].rgb_bf16, tiles[2].rgb_bf16);
        Ok(())
    }

    #[test]
    fn rejects_invalid_headers_and_payloads() -> Result<()> {
        for header in [
            "daté:image/png;base64",
            "data:image/png;name=café;base64",
            "data:image/svg+xml;base64",
            "data:image/;base64",
            "data:image/foo/bar;base64",
            "data:image/bad type;base64",
            "data:text/plain;base64",
            "data:image/png;key=bad value;base64",
            "file:///tmp/a",
            "http://example.com/a",
            "data:image/png",
            "data:image/png;;base64",
            "data:image/png;foo;base64",
            "data:image/png;charset=;base64",
            "data:image/png;=value;base64",
            "data:image/png;bad key=value;base64",
            "data:image/png;base64;charset=utf-8",
            "https://example.com/a",
        ] {
            assert!(
                parse_data_url(&format!("{header},b.png")).is_err(),
                "{header}"
            );
        }
        assert!(parse_data_url("data:image/png").is_err());
        let header = "data:image/png;base64";
        let padding = " ".repeat(1024 - header.len());
        parse_data_url(&format!("{header}{padding},payload"))?;
        assert!(parse_data_url(&format!("{header}{padding} ,payload")).is_err());
        for payload in ["!!!", "YWJj", "AAAAAGZ0eXBhdmlm"] {
            let url = format!("data:image/png;base64,{payload}");
            assert!(preprocess(&[url], Bounds::default()).is_err());
        }
        Ok(())
    }

    #[test]
    fn magic_overrides_mime() -> Result<()> {
        let jpeg = red(ImageFormat::Jpeg)?;
        let bmp = red(ImageFormat::Bmp)?;
        for (mime, payload) in [
            ("image/jpeg", VP8X),
            ("image/png", &jpeg),
            ("image/jfif", &jpeg),
            ("image/x-ms-bmp", &bmp),
            ("image/*", &bmp),
            ("image/x-tga", VP8),
            ("application/octet-stream", VP8),
            ("", &jpeg),
        ] {
            let url = format!("data:{mime};base64,{payload}");
            assert!(preprocess(&[url], Bounds::default())?[0].rgb_bf16[0] > bf16(0.95));
        }
        let tga = red(ImageFormat::Tga)?;
        for mime in ["image/tga", "image/x-tga", "image/x-targa", "image/png"] {
            let url = format!("data:{mime};base64,{tga}");
            assert_eq!(
                preprocess(&[url], Bounds::default()).is_ok(),
                mime != "image/png"
            );
        }
        Ok(())
    }

    fn decode_bytes(bytes: &[u8]) -> Result<Vec<Tiles>> {
        preprocess(
            &[format!(
                "data:application/octet-stream;base64,{}",
                STANDARD.encode(bytes)
            )],
            Bounds::default(),
        )
    }

    fn wrap_ico(data: &[u8], width: u8, height: u8) -> Vec<u8> {
        let mut ico = vec![0, 0, 1, 0, 1, 0, width, height, 0, 0, 1, 0, 32, 0];
        ico.extend((data.len() as u32).to_le_bytes());
        ico.extend(22u32.to_le_bytes());
        ico.extend(data);
        ico
    }

    #[test]
    fn ico_png_and_bmp_entries() -> Result<()> {
        let png = STANDARD.decode(red(ImageFormat::Png)?)?;
        let mut ico = wrap_ico(&png, 4, 4);
        assert_eq!(decode_bytes(&ico)?[0].rgb_bf16[0], bf16(1.));
        // The underlying ICO decoder probes eight bytes even for a short entry.
        ico[14..18].copy_from_slice(&7u32.to_le_bytes());
        assert!(ico_entry(&ico).is_err());
        ico[4] = 0;
        assert!(ico_entry(&ico).is_err());

        // BITMAPINFOHEADER with doubled height for the XOR and AND planes.
        let mut dib = vec![0; 40];
        dib[0] = 40;
        dib[4] = 1;
        dib[8] = 2;
        dib[12] = 1;
        dib[14] = 32;
        dib.extend([0, 0, 255, 255, 0, 0, 0, 0]);
        assert_eq!(
            decode_bytes(&wrap_ico(&dib, 1, 1))?[0].rgb_bf16[0],
            bf16(1.)
        );
        Ok(())
    }

    #[test]
    fn ico_entry_priority_and_bounds() -> Result<()> {
        let mut ico = vec![0, 0, 1, 0, 3, 0];
        for (width, depth, start) in [(0, 24, 54), (4, 32, 62), (4, 32, 70)] {
            ico.extend([
                width, width, 0, 0, 1, 0, depth, 0, 8, 0, 0, 0, start, 0, 0, 0,
            ]);
        }
        ico.resize(78, 0);
        assert_eq!(ico_entry(&ico)?.0, 70..78);
        ico[38] = 2;
        assert_eq!(ico_entry(&ico)?.0, 62..70);
        ico[12] = 32;
        assert_eq!(ico_entry(&ico)?, (54..62, (256, 256)));
        ico.pop();
        assert!(ico_entry(&ico).is_err());
        Ok(())
    }

    #[test]
    fn ico_png_uses_png_limits() -> Result<()> {
        let mut png = Cursor::new(Vec::new());
        image::RgbaImage::new(8193, 1).write_to(&mut png, ImageFormat::Png)?;
        let ico = wrap_ico(png.get_ref(), 0, 1);
        let err = decode_bytes(&ico).err().unwrap();
        assert!(
            matches!(
                err.downcast_ref::<image::ImageError>(),
                Some(image::ImageError::Limits(_))
            ),
            "{err}"
        );
        Ok(())
    }

    fn encode_tiff(
        rgb: &image::RgbImage,
        compression: tiff::encoder::Compression,
        orientation: u16,
    ) -> Result<Vec<u8>> {
        use tiff::encoder::{TiffEncoder, colortype::RGB8};
        let mut buf = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut buf)?.with_compression(compression);
        let mut img = encoder.new_image::<RGB8>(rgb.width(), rgb.height())?;
        img.rows_per_strip(rgb.height())?;
        img.encoder()
            .write_tag(tiff::tags::Tag::Orientation, orientation)?;
        img.write_data(rgb.as_raw())?;
        Ok(buf.into_inner())
    }

    #[test]
    fn tiff_strip_compressions() -> Result<()> {
        use tiff::encoder::Compression;
        let rgb = image::RgbImage::from_pixel(4, 4, image::Rgb([255, 0, 0]));
        for compression in [
            Compression::Uncompressed,
            Compression::Deflate(Default::default()),
            Compression::Lzw,
        ] {
            let bytes = encode_tiff(&rgb, compression, 1)?;
            assert_eq!(decode_bytes(&bytes)?[0].rgb_bf16[0], bf16(1.));
        }
        Ok(())
    }

    #[test]
    fn tiff_single_strip_rows() -> Result<()> {
        use tiff::{
            decoder::Decoder,
            encoder::{TiffEncoder, colortype::RGB8},
            tags::Tag,
        };
        let stock = STANDARD.decode(red(ImageFormat::Tiff)?)?;
        let mut buf = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut buf)?;
        let mut img = encoder.new_image::<RGB8>(4, 4)?;
        img.rows_per_strip(u32::MAX)?;
        img.write_data(&[255, 0, 0].repeat(16))?;
        for (bytes, rows) in [(stock, 83_334), (buf.into_inner(), u32::MAX)] {
            assert_eq!(
                Decoder::new(Cursor::new(&bytes))?.get_tag_u32(Tag::RowsPerStrip)?,
                rows
            );
            assert_eq!(decode_bytes(&bytes)?[0].rgb_bf16[0], bf16(1.));
        }
        Ok(())
    }

    #[test]
    fn tiff_many_deflate_strips() -> Result<()> {
        use tiff::encoder::{Compression, TiffEncoder, colortype::RGB8};

        // A gradient keeps enough data after most strips for full 32 KiB reads.
        let rgb = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([255, x as u8, y as u8]));
        let mut buf = Cursor::new(Vec::new());
        let mut encoder =
            TiffEncoder::new(&mut buf)?.with_compression(Compression::Deflate(Default::default()));
        let mut img = encoder.new_image::<RGB8>(256, 256)?;
        img.rows_per_strip(2)?;
        img.write_data(rgb.as_raw())?;
        assert_eq!(decode_bytes(buf.get_ref())?[0].rgb_bf16[0], bf16(1.));
        Ok(())
    }

    #[test]
    fn tiff_planar_single_strip_per_plane() -> Result<()> {
        use tiff::{
            encoder::TiffEncoder,
            tags::{PlanarConfiguration, Tag},
        };

        let mut buf = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut buf)?;
        let mut dir = encoder.image_directory()?;
        let mut offsets = [0u32; 3];
        for (offset, value) in offsets.iter_mut().zip([255u8, 0, 0]) {
            *offset = u32::try_from(dir.write_data(&[value; 16][..])?)?;
        }
        dir.write_tag(Tag::ImageWidth, 4u32)?;
        dir.write_tag(Tag::ImageLength, 4u32)?;
        dir.write_tag(Tag::BitsPerSample, &[8u16; 3][..])?;
        dir.write_tag(Tag::PhotometricInterpretation, 2u16)?;
        dir.write_tag(Tag::SamplesPerPixel, 3u16)?;
        dir.write_tag(
            Tag::PlanarConfiguration,
            PlanarConfiguration::Planar.to_u16(),
        )?;
        dir.write_tag(Tag::RowsPerStrip, u32::MAX)?;
        dir.write_tag(Tag::StripOffsets, &offsets[..])?;
        dir.write_tag(Tag::StripByteCounts, &[16u32; 3][..])?;
        dir.finish()?;
        assert_eq!(
            &decode_bytes(buf.get_ref())?[0].rgb_bf16[..3],
            &[bf16(1.), 0, 0]
        );
        Ok(())
    }

    #[test]
    fn tiff_shared_strip_read_budget() -> Result<()> {
        use tiff::{
            decoder::Decoder,
            encoder::{Compression, TiffEncoder},
            tags::Tag,
        };
        // Encode one incompressible row, then let every strip point to that row.
        let mut seed = 1u32;
        let row = image::RgbImage::from_fn(1024, 1, |_, _| {
            image::Rgb(std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            }))
        });
        for compression in [
            Compression::Packbits,
            Compression::Deflate(Default::default()),
            Compression::Lzw,
        ] {
            let bytes = encode_tiff(&row, compression, 1)?;
            let mut decoder = Decoder::new(Cursor::new(&bytes))?;
            let start = decoder.get_tag_u32(Tag::StripOffsets)? as usize;
            let len = decoder.get_tag_u32(Tag::StripByteCounts)?;
            let mut buf = Cursor::new(Vec::new());
            let mut encoder = TiffEncoder::new(&mut buf)?;
            let mut dir = encoder.image_directory()?;
            let mut strip = bytes[start..start + len as usize].to_vec();
            if matches!(compression, Compression::Deflate(_)) {
                // Empty non-final stored blocks after the zlib header leave the
                // pixels and checksum intact, but cost more than 32 KiB per seek.
                strip.splice(2..2, [0, 0, 0, 255, 255].repeat(8192));
            }
            let len = u32::try_from(strip.len())?;
            let offset = u32::try_from(dir.write_data(strip.as_slice())?)?;
            dir.write_tag(Tag::ImageWidth, row.width())?;
            dir.write_tag(Tag::ImageLength, 512u32)?;
            dir.write_tag(Tag::BitsPerSample, &[8u16; 3][..])?;
            dir.write_tag(
                Tag::Compression,
                decoder.get_tag_u32(Tag::Compression)? as u16,
            )?;
            dir.write_tag(Tag::PhotometricInterpretation, 2u16)?;
            dir.write_tag(Tag::SamplesPerPixel, 3u16)?;
            dir.write_tag(Tag::RowsPerStrip, 1u32)?;
            dir.write_tag(Tag::StripOffsets, &[offset; 512][..])?;
            dir.write_tag(Tag::StripByteCounts, &[len; 512][..])?;
            dir.finish()?;
            let err = decode_bytes(buf.get_ref())
                .err()
                .expect("shared strips must exhaust budget");
            assert!(
                format!("{err:#}").contains("TIFF read budget exceeded"),
                "{err:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn exr_chunk_count_limit() -> Result<()> {
        use exr::prelude::{
            Blocks, Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2, WritableImage,
        };
        let layer = Layer::new(
            Vec2(129, 128),
            LayerAttributes::default(),
            Encoding {
                blocks: Blocks::Tiles(Vec2(1, 1)),
                ..Encoding::FAST_LOSSLESS
            },
            SpecificChannels::rgb(|_| (1f32, 0f32, 0f32)),
        );
        let mut buf = Cursor::new(Vec::new());
        Image::from_layer(layer).write().to_buffered(&mut buf)?;
        assert_eq!(
            check_exr(buf.get_ref(), 1 << 20).unwrap_err().to_string(),
            "too many EXR chunks"
        );
        Ok(())
    }

    // A 1x1 grayscale IFD with a single padded tile and no pixel payload.
    fn tiled_tiff(compression: u32, width: u32) -> Vec<u8> {
        let mut bytes = b"II*\0\x08\0\0\0\x09\0".to_vec();
        for (tag, kind, value) in [
            (256u16, 4u16, 1),
            (257, 4, 1),
            (258, 3, 8),
            (259, 3, compression),
            (262, 3, 1),
            (322, 4, width),
            (323, 4, 16),
            (324, 4, 122),
            (325, 4, 1),
        ] {
            bytes.extend(tag.to_le_bytes());
            bytes.extend(kind.to_le_bytes());
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend([0; 4]);
        bytes
    }

    #[test]
    fn tiff_checks_compression_and_tile_padding_before_decode() -> Result<()> {
        for code in [6, 7] {
            assert_eq!(
                decode_bytes(&tiled_tiff(code, 16))
                    .err()
                    .unwrap()
                    .to_string(),
                "unsupported TIFF JPEG compression"
            );
        }
        assert_eq!(
            check_tiff(&tiled_tiff(1, 8193), 1 << 20)
                .unwrap_err()
                .to_string(),
            "TIFF chunk dimension limit"
        );
        check_tiff(&tiled_tiff(1, 16), 256)?;
        assert_eq!(
            check_tiff(&tiled_tiff(1, 16), 255).unwrap_err().to_string(),
            "TIFF chunk budget"
        );
        Ok(())
    }

    #[test]
    fn exr_layer_and_block_limits() -> Result<()> {
        use exr::prelude::{
            Encoding, Image, ImageAttributes, IntegerBounds, Layer, LayerAttributes,
            SpecificChannels, Vec2, WritableImage,
        };
        let size = Vec2(4, 4);
        let layer = |name: &'static str| {
            Layer::new(
                size,
                LayerAttributes::named(name),
                Encoding::FAST_LOSSLESS,
                SpecificChannels::rgb(|_| (1f32, 0f32, 0f32)),
            )
        };
        let attrs = ImageAttributes::new(IntegerBounds::from_dimensions(size));
        let single = Image::empty(attrs).with_layer(layer("first"));
        let mut buf = Cursor::new(Vec::new());
        single.write().to_buffered(&mut buf)?;
        assert_eq!(decode_bytes(buf.get_ref())?[0].rgb_bf16[0], bf16(1.));
        assert_eq!(
            check_exr(buf.get_ref(), 192).unwrap_err().to_string(),
            "EXR chunk budget"
        );
        let mut buf = Cursor::new(Vec::new());
        single
            .with_layer(layer("second"))
            .write()
            .to_buffered(&mut buf)?;
        assert_eq!(
            decode_bytes(buf.get_ref()).err().unwrap().to_string(),
            "multi-layer EXR not supported"
        );
        Ok(())
    }

    #[test]
    fn webp_rejects_trailing_data_and_lossless_after_alpha() -> Result<()> {
        let mut trailing = STANDARD.decode(VP8)?;
        trailing.extend([0; 2]);
        assert_eq!(
            check_webp_canvas(&trailing, (4, 4))
                .unwrap_err()
                .to_string(),
            "invalid WebP RIFF length"
        );
        let extended = STANDARD.decode(VP8X)?;
        let lossless = STANDARD.decode(red(ImageFormat::WebP)?)?;
        let mut frame = extended[30..48].to_vec(); // ALPH, including header
        frame.extend_from_slice(&lossless[12..]);
        let mut still = extended[..30].to_vec();
        still.extend_from_slice(&frame);
        let mut animated = STANDARD.decode(ANIMATED_WEBP)?[..68].to_vec();
        animated[48..52].copy_from_slice(&(16 + frame.len() as u32).to_le_bytes());
        animated.extend(frame);
        for mut bytes in [still, animated] {
            let size = (bytes.len() - 8) as u32;
            bytes[4..8].copy_from_slice(&size.to_le_bytes());
            assert_eq!(
                check_webp_canvas(&bytes, (4, 4)).unwrap_err().to_string(),
                "WebP ALPH requires VP8"
            );
        }
        Ok(())
    }

    #[test]
    fn raster_round_trips() -> Result<()> {
        use image::DynamicImage;
        let rgb =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(4, 4, image::Rgb([255, 0, 0])));
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::WebP,
            ImageFormat::Gif,
            ImageFormat::Bmp,
            ImageFormat::Ico,
            ImageFormat::Tiff,
            ImageFormat::Tga,
            ImageFormat::Pnm,
            ImageFormat::Qoi,
            ImageFormat::Hdr,
            ImageFormat::Farbfeld,
            ImageFormat::OpenExr,
            ImageFormat::Dds,
        ] {
            let mut buf = Cursor::new(Vec::new());
            match format {
                ImageFormat::Hdr | ImageFormat::OpenExr => {
                    DynamicImage::ImageRgb32F(rgb.to_rgb32f()).write_to(&mut buf, format)?
                }
                ImageFormat::Farbfeld => {
                    DynamicImage::ImageRgba16(rgb.to_rgba16()).write_to(&mut buf, format)?
                }
                ImageFormat::Ico => {
                    DynamicImage::ImageRgba8(rgb.to_rgba8()).write_to(&mut buf, format)?
                }
                ImageFormat::Tiff => {
                    buf = Cursor::new(encode_tiff(
                        &rgb.to_rgb8(),
                        tiff::encoder::Compression::Uncompressed,
                        1,
                    )?);
                }
                ImageFormat::Dds => {
                    // DDS has no encoder. One 4x4 DXT1 block, red RGB565 endpoint.
                    let mut dds = vec![0u8; 136];
                    for (offset, value) in [(0, b"DDS "), (84, b"DXT1")] {
                        dds[offset..offset + 4].copy_from_slice(value);
                    }
                    for (offset, value) in [
                        (4, 124u32),
                        (8, 0x1007),
                        (12, 4),
                        (16, 4),
                        (76, 32),
                        (80, 4),
                        (108, 0x1000),
                        (128, 0xf800),
                    ] {
                        dds[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                    }
                    buf = Cursor::new(dds);
                }
                _ => rgb.write_to(&mut buf, format)?,
            }
            let mime = if format == ImageFormat::Tga {
                "image/tga"
            } else {
                "application/octet-stream"
            };
            let url = format!("data:{mime};base64,{}", STANDARD.encode(buf.into_inner()));
            let tiles =
                preprocess(&[url], Bounds::default()).with_context(|| format!("{format:?}"))?;
            assert_eq!(tiles[0].grid, [1, 1]);
            let px = &tiles[0].rgb_bf16;
            assert!(
                px[0] > bf16(0.95) && px[1] < bf16(0.05) && px[2] < bf16(0.05),
                "{format:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn exr_nonfinite_channels_and_data_window() -> Result<()> {
        let mut buf = Cursor::new(Vec::new());
        image::Rgb32FImage::from_pixel(4, 4, image::Rgb([f32::NAN, f32::INFINITY, -1.0]))
            .write_to(&mut buf, ImageFormat::OpenExr)?;
        let bytes = buf.into_inner();
        let decode = |bytes: &[u8]| {
            preprocess(
                &[format!(
                    "data:image/x-exr;base64,{}",
                    STANDARD.encode(bytes)
                )],
                Bounds::default(),
            )
        };
        let tiles = decode(&bytes)?;
        assert_eq!(tiles[0].rgb_bf16[1..3], [bf16(1.), 0]);
        // Crop only the display window. Keep a valid 8193-wide data window and chunk table.
        let mut buf = Cursor::new(Vec::new());
        image::Rgb32FImage::new(8193, 1).write_to(&mut buf, ImageFormat::OpenExr)?;
        let mut bytes = buf.into_inner();
        let tag = b"displayWindow\0box2i\0";
        let offset = bytes.windows(tag.len()).position(|w| w == tag).unwrap() + tag.len() + 4 + 8;
        bytes[offset..offset + 4].copy_from_slice(&3_i32.to_le_bytes());
        assert_eq!(
            decode(&bytes).err().unwrap().to_string(),
            "EXR data window limit"
        );
        Ok(())
    }

    #[test]
    fn orientation_precedes_grid_and_tiling() -> Result<()> {
        // Red marks the left half, green marks the top. Each corner is unique.
        let rgb = image::RgbImage::from_fn(64, 32, |x, y| {
            image::Rgb([
                if x < 32 { 255 } else { 0 },
                if y < 16 { 255 } else { 0 },
                0,
            ])
        });
        let mut jpeg = Cursor::new(Vec::new());
        rgb.write_to(&mut jpeg, ImageFormat::Jpeg)?;
        for (orientation, red, green) in [
            (5, true, true),
            (6, true, false),
            (7, false, false),
            (8, false, true),
        ] {
            let mut bytes = jpeg.get_ref().clone();
            // APP1 with one little-endian TIFF Orientation tag.
            let mut app = *b"\xff\xe1\0\x22Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
            app[28] = orientation;
            bytes.splice(2..2, app);
            let urls = [format!(
                "data:image/jpeg;base64,{}",
                STANDARD.encode(&bytes)
            )];
            let tiff = encode_tiff(
                &rgb,
                tiff::encoder::Compression::Uncompressed,
                orientation.into(),
            )?;
            for data in [bytes, tiff] {
                let tiles = decode_bytes(&data)?;
                assert_eq!(tiles[0].grid, [2, 1]);
                let pixels = &tiles[0].rgb_bf16;
                assert_eq!(pixels[0] > bf16(0.95), red);
                assert_eq!(pixels[1] > bf16(0.95), green);
                assert_eq!(pixels[32 * 32 * 3] > bf16(0.95), !red);
            }
            for span in [
                glimmer(&urls, Bounds::default())?,
                qwen38(&urls, Bounds::default())?,
            ] {
                assert!(span[0].grid[1] > span[0].grid[2]);
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_oversize_and_invalid_frames() -> Result<()> {
        let url = |bytes: &[u8]| format!("data:image/*;base64,{}", STANDARD.encode(bytes));
        for (width, height) in [(8192, 1), (8193, 1), (1, 8193), (0, 1)] {
            let mut pnm = format!("P6\n{width} {height}\n255\n").into_bytes();
            pnm.resize(pnm.len() + 3 * width * height, 0);
            assert_eq!(
                preprocess(&[url(&pnm)], Bounds::default()).is_ok(),
                width == 8192
            );
        }
        assert!(preprocess(&vec![url(GIF); 17], Bounds::default()).is_err());
        for fixture in [VP8, VP8X, ANIMATED_WEBP] {
            let bytes = STANDARD.decode(fixture)?;
            assert!(preprocess(&[url(&bytes[..bytes.len() - 1])], Bounds::default()).is_err());
        }
        // ANMF x, y, width, height and the nested VP8 width.
        for (index, value) in [(52, 1), (55, 1), (58, 4), (61, 4), (82, 5)] {
            let mut bytes = STANDARD.decode(ANIMATED_WEBP)?;
            bytes[index] = value;
            assert!(check_webp_canvas(&bytes, (4, 4)).is_err(), "{index}");
            assert!(preprocess(&[url(&bytes)], Bounds::default()).is_err());
        }
        Ok(())
    }

    // One white pixel at palette index zero, marked transparent by the GCE.
    const GIF: &[u8] = b"GIF89a\x01\0\x01\0\x80\0\0\xff\xff\xff\0\0\0\
        \x21\xf9\x04\x01\0\0\0\0\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0\x3b";

    fn gif_tiles(bytes: &[u8]) -> Result<Vec<Tiles>> {
        let url = format!("data:image/gif;base64,{}", STANDARD.encode(bytes));
        preprocess(&[url], Bounds::default())
    }

    #[test]
    fn rejects_gif_frames_outside_screen_before_decode() {
        for (screen, left, width, height) in [(1u16, 0u16, 8192u16, 8191u16), (4, 2, 3, 1)] {
            let mut gif = GIF.to_vec();
            gif[6..10].copy_from_slice(&screen.to_le_bytes().repeat(2));
            gif[28..30].copy_from_slice(&left.to_le_bytes());
            gif[32..34].copy_from_slice(&width.to_le_bytes());
            gif[34..36].copy_from_slice(&height.to_le_bytes());
            assert_eq!(
                gif_tiles(&gif).err().unwrap().to_string(),
                "GIF frame outside canvas"
            );
        }
    }

    #[test]
    fn static_gif_palette_trailer_and_subframe() -> Result<()> {
        for bytes in [GIF, GIF.strip_suffix(&[0x3b]).unwrap()] {
            assert_eq!(gif_tiles(bytes)?[0].rgb_bf16[..3], [bf16(1.); 3]);
        }
        let mut gif = GIF.to_vec();
        gif[6..10].copy_from_slice(&[33, 0, 2, 0]);
        gif[28..32].copy_from_slice(&[32, 0, 1, 0]);
        let tiles = gif_tiles(&gif)?;
        assert_eq!(tiles[0].grid, [1, 2]);
        let offset = (32 * 32 + 32) * 3;
        assert_eq!(tiles[0].rgb_bf16[offset..offset + 3], [bf16(1.); 3]);
        Ok(())
    }

    #[test]
    fn rejects_truncated_gif_blocks() -> Result<()> {
        // Exercise both global and local tables, including every partial
        // descriptor, extension and image data sub-block.
        let mut local = GIF.to_vec();
        local[36] = 0x80;
        local.splice(37..37, GIF[13..19].iter().copied());
        for bytes in [GIF, local.as_slice()] {
            gif_tiles(bytes)?;
            for end in 0..bytes.len() - 1 {
                assert!(check_gif(&bytes[..end], (1, 1)).is_err(), "{end}");
                assert!(gif_tiles(&bytes[..end]).is_err(), "{end}");
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_mismatched_webp_canvas_before_decode() -> Result<()> {
        let mut bytes = STANDARD.decode(VP8X)?;
        bytes[24] = 0; // VP8X canvas width 1, VP8 frame width 4.
        let lossless = STANDARD.decode(red(ImageFormat::WebP)?)?;
        let mut extended = bytes[..30].to_vec();
        extended[20] = 0; // No separate alpha chunk.
        extended.extend_from_slice(&lossless[12..]);
        let size = (extended.len() - 8) as u32;
        extended[4..8].copy_from_slice(&size.to_le_bytes());
        for image in [bytes, extended] {
            let url = format!("data:image/webp;base64,{}", STANDARD.encode(image));
            assert_eq!(
                preprocess(&[url], Bounds::default())
                    .err()
                    .unwrap()
                    .to_string(),
                "WebP canvas mismatch"
            );
        }
        Ok(())
    }

    #[test]
    fn animations_decode_frame_zero() -> Result<()> {
        // Two 1x1 RGBA frames, red then blue.
        const APNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACGFjVEwAAAACAAAAAPONk3AAAAAaZmNUTAAAAAAAAAABAAAAAQAAAAAAAAAAAAEACgAAWn8w0AAAAA1JREFUeJxj+M/A8B8ABQAB/4mZPR0AAAAaZmNUTAAAAAEAAAABAAAAAQAAAAAAAAAAAAEACgAAwQzaBAAAABFmZEFUAAAAAnicY2Bg+P8fAAMCAf/1e6XXAAAAAElFTkSuQmCC";
        let mut gif = Vec::new();
        image::codecs::gif::GifEncoder::new(&mut gif).encode_frames([0, 255].map(|v| {
            image::Frame::new(image::RgbaImage::from_pixel(
                4,
                4,
                image::Rgba([v, 0, 0, 255]),
            ))
        }))?;
        for (url, red) in [
            (
                format!("data:image/gif;base64,{}", STANDARD.encode(gif)),
                false,
            ),
            (format!("data:image/webp;base64,{ANIMATED_WEBP}"), true),
            (format!("data:image/png;base64,{APNG}"), true),
        ] {
            let tiles = preprocess(&[url], Bounds::default())?;
            let px = &tiles[0].rgb_bf16;
            assert_eq!(px[0] > bf16(0.95), red);
            assert!(px[1] < bf16(0.05) && px[2] < bf16(0.05));
        }
        Ok(())
    }

    #[test]
    fn aggregate_limits_include_whitespace() -> Result<()> {
        let gif = red(ImageFormat::Gif)?;
        let urls = [
            format!("data:image/gif;base64,{gif}"),
            format!("data:image/webp;base64, {VP8X}"),
        ];
        let bounds = Bounds {
            max_pixels: 32,
            max_tiles: 2,
            max_encoded: gif.len() + VP8X.len() + 1,
        };
        preprocess(&urls, bounds)?;
        for (limit, message) in [
            (
                Bounds {
                    max_encoded: bounds.max_encoded - 1,
                    ..bounds
                },
                "encoded image limit",
            ),
            (
                Bounds {
                    max_pixels: 31,
                    ..bounds
                },
                "pixel limit",
            ),
            (
                Bounds {
                    max_tiles: 1,
                    ..bounds
                },
                "tile limit",
            ),
        ] {
            assert_eq!(preprocess(&urls, limit).err().unwrap().to_string(), message);
        }
        Ok(())
    }
}
