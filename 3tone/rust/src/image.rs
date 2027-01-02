//! Dependency-free image import (PNG, BMP, TGA) into CPU-side [`TextureAsset`]s.
//!
//! The engine deliberately avoids third-party image crates. PNG uses a local strict
//! INFLATE/zlib decoder (stored, fixed, and dynamic Huffman blocks) with CRC-32 and
//! Adler-32 validation. Only 8-bit non-interlaced PNGs and common uncompressed/RLE
//! TGA and 24/32-bit BMP layouts are accepted; unsupported variants are rejected
//! explicitly instead of being guessed.

use std::fmt;
use std::fs;
use std::path::Path;

use crate::assets::TextureAsset;

const MAX_IMAGE_DIMENSION: u32 = 16_384;
const MAX_DECODED_BYTES: usize = 256 * 1024 * 1024;
const MAX_INPUT_BYTES: usize = 512 * 1024 * 1024;
const MAX_PNG_CHUNKS: usize = 16_384;
const MAX_PNG_PLTE_BYTES: usize = 256 * 3;

#[derive(Debug)]
/// Errors produced by image decoding and loading.
pub enum ImageError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// Image data or header is invalid.
    InvalidFormat,
    /// Image format or variant is unsupported.
    UnsupportedFormat,
    /// Image exceeds dimension or size limits.
    LimitExceeded,
}
impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "ошибка ввода-вывода изображения: {error}"),
            Self::InvalidFormat => f.write_str("недопустимые данные изображения"),
            Self::UnsupportedFormat => {
                f.write_str("неподдерживаемый формат или вариант изображения")
            }
            Self::LimitExceeded => f.write_str("изображение превышает ограничения размера"),
        }
    }
}
impl std::error::Error for ImageError {}
impl From<std::io::Error> for ImageError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Decode an image by magic bytes. PNG and BMP are detected by signature; callers that
/// know a file is TGA should call [`decode_tga`] or [`load_image`] with a path.
pub fn decode_image(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else {
        Err(ImageError::UnsupportedFormat)
    }
}

/// Load an image file, selecting the decoder by extension (`.png`, `.bmp`, `.tga`).
pub fn load_image(path: impl AsRef<Path>) -> Result<TextureAsset, ImageError> {
    let path = path.as_ref();
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_INPUT_BYTES as u64 {
        return Err(ImageError::LimitExceeded);
    }
    let bytes = fs::read(path)?;
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("png") => decode_png(&bytes),
        Some("bmp") => decode_bmp(&bytes),
        Some("tga") => decode_tga(&bytes),
        _ => decode_image(&bytes),
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<usize, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::InvalidFormat);
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(ImageError::LimitExceeded);
    }
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or(ImageError::LimitExceeded)?;
    let bytes = pixels.checked_mul(4).ok_or(ImageError::LimitExceeded)?;
    if bytes > MAX_DECODED_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    Ok(pixels)
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

/// Decode strict 8-bit non-interlaced PNG data into an RGBA8 texture.
pub fn decode_png(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    let state = parse_png_chunks(bytes)?;
    let header = state.header.ok_or(ImageError::InvalidFormat)?;
    if state.idat.is_empty() {
        return Err(ImageError::InvalidFormat);
    }
    if header.color_type == 3 && state.palette.is_none() {
        return Err(ImageError::InvalidFormat);
    }
    let width = header.width as usize;
    let height = header.height as usize;
    let bits_per_pixel = header
        .channels
        .checked_mul(usize::from(header.bit_depth))
        .ok_or(ImageError::LimitExceeded)?;
    let total_bits = width
        .checked_mul(bits_per_pixel)
        .ok_or(ImageError::LimitExceeded)?;
    let row_bytes = total_bits.checked_add(7).ok_or(ImageError::LimitExceeded)? / 8;
    let expected_raw = height
        .checked_mul(row_bytes.checked_add(1).ok_or(ImageError::LimitExceeded)?)
        .ok_or(ImageError::LimitExceeded)?;
    if expected_raw > MAX_DECODED_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    let raw = zlib_decompress(&state.idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(ImageError::InvalidFormat);
    }
    let filter_bpp = ((bits_per_pixel + 7) / 8).max(1);
    let pixels = unfilter_png(&raw, height, row_bytes, filter_bpp)?;
    let rgba = expand_png(
        &pixels,
        &header,
        state.palette.as_deref(),
        &state.transparency,
    )?;
    TextureAsset::new(header.width, header.height, rgba).map_err(|_| ImageError::LimitExceeded)
}

struct PngHeader {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    channels: usize,
}

#[derive(Default)]
struct PngState {
    header: Option<PngHeader>,
    palette: Option<Vec<[u8; 3]>>,
    transparency: Vec<u8>,
    idat: Vec<u8>,
    saw_iend: bool,
}

fn parse_png_chunks(bytes: &[u8]) -> Result<PngState, ImageError> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(ImageError::InvalidFormat);
    }
    let mut state = PngState::default();
    let mut offset = 8usize;
    let mut chunk_count = 0usize;
    while offset < bytes.len() && !state.saw_iend {
        chunk_count += 1;
        if chunk_count > MAX_PNG_CHUNKS {
            return Err(ImageError::LimitExceeded);
        }
        if offset.checked_add(12).map_or(true, |end| end > bytes.len()) {
            return Err(ImageError::InvalidFormat);
        }
        let length = u32::from_be_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .map_err(|_| ImageError::InvalidFormat)?,
        ) as usize;
        if length > MAX_INPUT_BYTES {
            return Err(ImageError::LimitExceeded);
        }
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(length)
            .ok_or(ImageError::LimitExceeded)?;
        if data_end
            .checked_add(4)
            .map_or(true, |end| end > bytes.len())
        {
            return Err(ImageError::InvalidFormat);
        }
        let kind = &bytes[offset + 4..offset + 8];
        if chunk_count == 1 && kind != b"IHDR" {
            return Err(ImageError::InvalidFormat);
        }
        let stored_crc = u32::from_be_bytes(
            bytes[data_end..data_end + 4]
                .try_into()
                .map_err(|_| ImageError::InvalidFormat)?,
        );
        if stored_crc != crc32(&bytes[offset + 4..data_end]) {
            return Err(ImageError::InvalidFormat);
        }
        parse_png_chunk(kind, &bytes[data_start..data_end], &mut state)?;
        offset = data_end + 4;
    }
    if !state.saw_iend {
        return Err(ImageError::InvalidFormat);
    }
    if offset != bytes.len() {
        return Err(ImageError::InvalidFormat);
    }
    Ok(state)
}

fn parse_png_chunk(kind: &[u8], data: &[u8], state: &mut PngState) -> Result<(), ImageError> {
    match kind {
        b"IHDR" => {
            if state.header.is_some() || data.len() != 13 {
                return Err(ImageError::InvalidFormat);
            }
            state.header = Some(parse_png_ihdr(data)?);
        }
        b"PLTE" => {
            if state.header.is_none()
                || state.palette.is_some()
                || !state.idat.is_empty()
                || state.saw_iend
                || data.is_empty()
                || data.len() % 3 != 0
                || data.len() > MAX_PNG_PLTE_BYTES
            {
                return Err(ImageError::InvalidFormat);
            }
            if let Some(header) = state.header.as_ref() {
                // PLTE is forbidden for grayscale and grayscale+alpha.
                if header.color_type == 0 || header.color_type == 4 {
                    return Err(ImageError::InvalidFormat);
                }
            }
            state.palette = Some(
                data.chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2]])
                    .collect(),
            );
        }
        b"tRNS" => {
            let header = state.header.as_ref().ok_or(ImageError::InvalidFormat)?;
            if !state.transparency.is_empty() || !state.idat.is_empty() || state.saw_iend {
                return Err(ImageError::InvalidFormat);
            }
            match header.color_type {
                0 => {
                    if data.len() != 2 {
                        return Err(ImageError::InvalidFormat);
                    }
                    state.transparency = data.to_vec();
                }
                2 => {
                    if data.len() != 6 {
                        return Err(ImageError::InvalidFormat);
                    }
                    state.transparency = data.to_vec();
                }
                3 => {
                    let palette_len = state.palette.as_ref().map_or(0usize, Vec::len);
                    if data.is_empty() || data.len() > palette_len {
                        return Err(ImageError::InvalidFormat);
                    }
                    state.transparency = data.to_vec();
                }
                _ => return Err(ImageError::InvalidFormat),
            }
        }
        b"IDAT" => {
            if state.header.is_none() || state.saw_iend {
                return Err(ImageError::InvalidFormat);
            }
            if let Some(header) = state.header.as_ref() {
                if header.color_type == 3 && state.palette.is_none() {
                    return Err(ImageError::InvalidFormat);
                }
            }
            if state
                .idat
                .len()
                .checked_add(data.len())
                .map_or(true, |total| total > MAX_INPUT_BYTES)
            {
                return Err(ImageError::LimitExceeded);
            }
            state.idat.extend_from_slice(data);
        }
        b"IEND" => {
            if state.header.is_none() || !data.is_empty() {
                return Err(ImageError::InvalidFormat);
            }
            if let Some(header) = state.header.as_ref() {
                if header.color_type == 3 && state.palette.is_none() {
                    return Err(ImageError::InvalidFormat);
                }
            }
            state.saw_iend = true;
        }
        _ => {
            if kind.len() == 4 {
                let is_critical = kind[0] & 32 == 0;
                if is_critical {
                    return Err(ImageError::UnsupportedFormat);
                }
            }
        }
    }
    Ok(())
}

fn parse_png_ihdr(data: &[u8]) -> Result<PngHeader, ImageError> {
    let width = u32::from_be_bytes(
        data[0..4]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    let height = u32::from_be_bytes(
        data[4..8]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    validate_dimensions(width, height)?;
    let bit_depth = data[8];
    let color_type = data[9];
    if data[10] != 0 || data[11] != 0 || data[12] != 0 {
        return Err(ImageError::UnsupportedFormat);
    }
    let supported_depth = match color_type {
        0 | 3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => bit_depth == 8,
        _ => false,
    };
    if !supported_depth {
        return Err(ImageError::UnsupportedFormat);
    }
    let channels = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(ImageError::UnsupportedFormat),
    };
    Ok(PngHeader {
        width,
        height,
        bit_depth,
        color_type,
        channels,
    })
}

fn unfilter_png(
    raw: &[u8],
    height: usize,
    row_bytes: usize,
    filter_bpp: usize,
) -> Result<Vec<u8>, ImageError> {
    let mut out = vec![
        0_u8;
        row_bytes
            .checked_mul(height)
            .ok_or(ImageError::LimitExceeded)?
    ];
    let stride = row_bytes + 1;
    for y in 0..height {
        let filter = raw[y * stride];
        let source = &raw[y * stride + 1..y * stride + 1 + row_bytes];
        let row_start = y * row_bytes;
        for x in 0..row_bytes {
            let left = if x >= filter_bpp {
                out[row_start + x - filter_bpp]
            } else {
                0
            };
            let up = if y > 0 {
                out[row_start + x - row_bytes]
            } else {
                0
            };
            let up_left = if y > 0 && x >= filter_bpp {
                out[row_start + x - row_bytes - filter_bpp]
            } else {
                0
            };
            let value = source[x];
            out[row_start + x] = match filter {
                0 => value,
                1 => value.wrapping_add(left),
                2 => value.wrapping_add(up),
                3 => value.wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => value.wrapping_add(paeth(left, up, up_left)),
                _ => return Err(ImageError::InvalidFormat),
            };
        }
    }
    Ok(out)
}

fn paeth(left: u8, up: u8, up_left: u8) -> u8 {
    let a = i32::from(left);
    let b = i32::from(up);
    let c = i32::from(up_left);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        left
    } else if pb <= pc {
        up
    } else {
        up_left
    }
}

fn png_sample(row: &[u8], index: usize, bit_depth: u8) -> Result<u16, ImageError> {
    if bit_depth == 8 {
        return row
            .get(index)
            .map(|&byte| u16::from(byte))
            .ok_or(ImageError::InvalidFormat);
    }
    let bits = usize::from(bit_depth);
    let bit_index = index.checked_mul(bits).ok_or(ImageError::LimitExceeded)?;
    let byte = *row.get(bit_index / 8).ok_or(ImageError::InvalidFormat)?;
    let shift = 8 - bits - (bit_index % 8);
    let mask = (1_u16 << bits) - 1;
    Ok(u16::from((byte >> shift) & mask as u8))
}

fn scale_gray(value: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => {
            if value == 0 {
                0
            } else {
                255
            }
        }
        2 => (value * 85) as u8,
        4 => (value * 17) as u8,
        _ => value as u8,
    }
}

fn expand_png(
    pixels: &[u8],
    header: &PngHeader,
    palette: Option<&[[u8; 3]]>,
    transparency: &[u8],
) -> Result<Vec<u8>, ImageError> {
    let width = header.width as usize;
    let height = header.height as usize;
    let bits_per_pixel = header.channels * usize::from(header.bit_depth);
    let row_bytes = (width * bits_per_pixel + 7) / 8;
    if pixels.len() != row_bytes * height {
        return Err(ImageError::InvalidFormat);
    }
    let mut rgba = Vec::with_capacity(width * height * 4);
    let transparent_gray = if header.color_type == 0 && transparency.len() >= 2 {
        Some(u16::from(transparency[0]) * 256 + u16::from(transparency[1]))
    } else {
        None
    };
    let transparent_rgb = if header.color_type == 2 && transparency.len() == 6 {
        Some([
            u16::from(transparency[0]) * 256 + u16::from(transparency[1]),
            u16::from(transparency[2]) * 256 + u16::from(transparency[3]),
            u16::from(transparency[4]) * 256 + u16::from(transparency[5]),
        ])
    } else {
        None
    };
    for y in 0..height {
        let row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            match header.color_type {
                0 => {
                    let raw = png_sample(row, x, header.bit_depth)?;
                    let gray = scale_gray(raw, header.bit_depth);
                    let alpha = if transparent_gray == Some(raw) {
                        0
                    } else {
                        255
                    };
                    rgba.extend_from_slice(&[gray, gray, gray, alpha]);
                }
                2 => {
                    let base = x * 3;
                    let pixel = row.get(base..base + 3).ok_or(ImageError::InvalidFormat)?;
                    let alpha = if transparent_rgb
                        == Some([
                            u16::from(pixel[0]),
                            u16::from(pixel[1]),
                            u16::from(pixel[2]),
                        ]) {
                        0
                    } else {
                        255
                    };
                    rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], alpha]);
                }
                3 => {
                    let palette = palette.ok_or(ImageError::InvalidFormat)?;
                    let index = usize::from(png_sample(row, x, header.bit_depth)?);
                    let color = palette.get(index).ok_or(ImageError::InvalidFormat)?;
                    let alpha = transparency.get(index).copied().unwrap_or(255);
                    rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
                }
                4 => {
                    let base = x * 2;
                    let pixel = row.get(base..base + 2).ok_or(ImageError::InvalidFormat)?;
                    rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
                }
                6 => {
                    let base = x * 4;
                    let pixel = row.get(base..base + 4).ok_or(ImageError::InvalidFormat)?;
                    rgba.extend_from_slice(pixel);
                }
                _ => return Err(ImageError::UnsupportedFormat),
            }
        }
    }
    Ok(rgba)
}

/// Decompress a raw zlib stream with a hard upper bound on the output bytes.
///
/// Shared by sibling asset importers (such as the FBX array decoder) so every
/// compressed payload goes through the same strict INFLATE implementation as PNG.
pub(crate) fn zlib_decompress_limited(
    data: &[u8],
    max_output: usize,
) -> Result<Vec<u8>, ImageError> {
    zlib_decompress(data, max_output)
}

fn zlib_decompress(data: &[u8], max_output: usize) -> Result<Vec<u8>, ImageError> {
    if data.len() < 6 {
        return Err(ImageError::InvalidFormat);
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 || cmf >> 4 > 7 {
        return Err(ImageError::UnsupportedFormat);
    }
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err(ImageError::InvalidFormat);
    }
    if flg & 0x20 != 0 {
        return Err(ImageError::UnsupportedFormat);
    }
    let deflate = &data[2..data.len() - 4];
    let output = inflate(deflate, max_output)?;
    let expected = u32::from_be_bytes(
        data[data.len() - 4..]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    if adler32(&output) != expected {
        return Err(ImageError::InvalidFormat);
    }
    Ok(output)
}

struct BitReader<'a> {
    data: &'a [u8],
    index: usize,
    bits: u32,
    value: u32,
}
impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            bits: 0,
            value: 0,
        }
    }
    fn read_bits(&mut self, count: u32) -> Result<u32, ImageError> {
        if count > 24 {
            return Err(ImageError::InvalidFormat);
        }
        while self.bits < count {
            let byte = *self.data.get(self.index).ok_or(ImageError::InvalidFormat)?;
            self.index += 1;
            self.value |= u32::from(byte) << self.bits;
            self.bits += 8;
        }
        let mask = if count == 0 { 0 } else { (1_u32 << count) - 1 };
        let result = self.value & mask;
        self.value >>= count;
        self.bits -= count;
        Ok(result)
    }
    fn align_byte(&mut self) {
        let drop = self.bits % 8;
        self.value >>= drop;
        self.bits -= drop;
    }
    fn read_byte(&mut self) -> Result<u8, ImageError> {
        let byte = *self.data.get(self.index).ok_or(ImageError::InvalidFormat)?;
        self.index += 1;
        Ok(byte)
    }
}

struct Huffman {
    counts: [u16; 16],
    first_code: [u32; 16],
    first_symbol: [usize; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}
impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, ImageError> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            if length > 15 {
                return Err(ImageError::InvalidFormat);
            }
            counts[usize::from(length)] += 1;
        }
        let mut first_code = [0_u32; 16];
        let mut code = 0_u32;
        for bits in 1..=15 {
            let previous = if bits == 1 {
                0
            } else {
                u32::from(counts[bits - 1])
            };
            code = (code + previous) << 1;
            first_code[bits] = code;
            if code + u32::from(counts[bits]) > (1_u32 << bits) {
                return Err(ImageError::InvalidFormat);
            }
        }
        let mut first_symbol = [0_usize; 16];
        let mut total = 0_usize;
        for bits in 1..=15 {
            first_symbol[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0_u16; total];
        let mut next = first_symbol;
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                let slot = &mut next[usize::from(length)];
                symbols[*slot] = u16::try_from(symbol).map_err(|_| ImageError::InvalidFormat)?;
                *slot += 1;
            }
        }
        let max_bits = (1..=15).rev().find(|&bits| counts[bits] > 0).unwrap_or(0);
        Ok(Self {
            counts,
            first_code,
            first_symbol,
            symbols,
            max_bits,
        })
    }
    fn decode(&self, reader: &mut BitReader) -> Result<u16, ImageError> {
        if self.max_bits == 0 {
            return Err(ImageError::InvalidFormat);
        }
        let mut code = 0_u32;
        for bits in 1..=self.max_bits {
            code = (code << 1) | reader.read_bits(1)?;
            let count = u32::from(self.counts[bits]);
            if count > 0 && code >= self.first_code[bits] && code < self.first_code[bits] + count {
                let index = self.first_symbol[bits] + (code - self.first_code[bits]) as usize;
                return self
                    .symbols
                    .get(index)
                    .copied()
                    .ok_or(ImageError::InvalidFormat);
            }
        }
        Err(ImageError::InvalidFormat)
    }
}

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn inflate(data: &[u8], max_output: usize) -> Result<Vec<u8>, ImageError> {
    let mut reader = BitReader::new(data);
    let mut output = Vec::new();
    let mut blocks = 0usize;
    // Empty non-final blocks are rejected below, so block count is bounded by progress.
    let max_blocks = data.len().saturating_add(max_output).saturating_add(2);
    loop {
        blocks += 1;
        if blocks > max_blocks {
            return Err(ImageError::LimitExceeded);
        }
        let final_block = reader.read_bits(1)? == 1;
        let block_type = reader.read_bits(2)?;
        match block_type {
            0 => {
                reader.align_byte();
                let length = reader.read_bits(16)? as usize;
                let complement = reader.read_bits(16)? as usize;
                if length != (!complement & 0xffff) {
                    return Err(ImageError::InvalidFormat);
                }
                if output
                    .len()
                    .checked_add(length)
                    .map_or(true, |n| n > max_output)
                {
                    return Err(ImageError::InvalidFormat);
                }
                if length == 0 && !final_block {
                    // Empty non-final stored blocks make no progress and can be used for DoS.
                    return Err(ImageError::InvalidFormat);
                }
                output.reserve(length);
                for _ in 0..length {
                    output.push(reader.read_byte()?);
                }
            }
            1 | 2 => {
                let (literal, distance) = if block_type == 1 {
                    (
                        fixed_huffman(&fixed_literal_lengths())?,
                        fixed_huffman(&[5_u8; 32])?,
                    )
                } else {
                    dynamic_huffman(&mut reader)?
                };
                let mut block_produced = 0usize;
                loop {
                    let symbol = literal.decode(&mut reader)? as usize;
                    if symbol == 256 {
                        break;
                    }
                    if symbol < 256 {
                        if output.len() >= max_output {
                            return Err(ImageError::InvalidFormat);
                        }
                        output.push(symbol as u8);
                        block_produced += 1;
                    } else {
                        let length_index =
                            symbol.checked_sub(257).ok_or(ImageError::InvalidFormat)?;
                        if length_index >= LENGTH_BASE.len() {
                            return Err(ImageError::InvalidFormat);
                        }
                        let length = LENGTH_BASE[length_index]
                            + reader.read_bits(LENGTH_EXTRA[length_index])? as usize;
                        let distance_symbol = distance.decode(&mut reader)? as usize;
                        if distance_symbol >= DIST_BASE.len() {
                            return Err(ImageError::InvalidFormat);
                        }
                        let distance = DIST_BASE[distance_symbol]
                            + reader.read_bits(DIST_EXTRA[distance_symbol])? as usize;
                        if distance == 0 || distance > output.len() {
                            return Err(ImageError::InvalidFormat);
                        }
                        if output
                            .len()
                            .checked_add(length)
                            .map_or(true, |n| n > max_output)
                        {
                            return Err(ImageError::InvalidFormat);
                        }
                        for _ in 0..length {
                            let byte = output[output.len() - distance];
                            output.push(byte);
                        }
                        block_produced += length;
                    }
                }
                if block_produced == 0 && !final_block {
                    return Err(ImageError::InvalidFormat);
                }
            }
            _ => return Err(ImageError::InvalidFormat),
        }
        if final_block {
            break;
        }
    }
    Ok(output)
}

fn fixed_literal_lengths() -> Vec<u8> {
    let mut lengths = vec![8_u8; 288];
    for length in &mut lengths[144..256] {
        *length = 9;
    }
    for length in &mut lengths[256..280] {
        *length = 7;
    }
    lengths
}
fn fixed_huffman(lengths: &[u8]) -> Result<Huffman, ImageError> {
    Huffman::new(lengths)
}
fn dynamic_huffman(reader: &mut BitReader) -> Result<(Huffman, Huffman), ImageError> {
    let literal_count = reader.read_bits(5)? as usize + 257;
    let distance_count = reader.read_bits(5)? as usize + 1;
    let code_length_count = reader.read_bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 32 {
        return Err(ImageError::InvalidFormat);
    }
    let mut code_lengths = [0_u8; 19];
    for &slot in &CODE_LENGTH_ORDER[..code_length_count] {
        code_lengths[slot] = reader.read_bits(3)? as u8;
    }
    let code_length_tree = Huffman::new(&code_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let symbol = code_length_tree.decode(reader)?;
        match symbol {
            0..=15 => lengths.push(symbol as u8),
            16 => {
                let previous = *lengths.last().ok_or(ImageError::InvalidFormat)?;
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths
                    .len()
                    .checked_add(repeat)
                    .map_or(true, |n| n > total)
                {
                    return Err(ImageError::InvalidFormat);
                }
                lengths.extend(std::iter::repeat(previous).take(repeat));
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths
                    .len()
                    .checked_add(repeat)
                    .map_or(true, |n| n > total)
                {
                    return Err(ImageError::InvalidFormat);
                }
                lengths.extend(std::iter::repeat(0).take(repeat));
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths
                    .len()
                    .checked_add(repeat)
                    .map_or(true, |n| n > total)
                {
                    return Err(ImageError::InvalidFormat);
                }
                lengths.extend(std::iter::repeat(0).take(repeat));
            }
            _ => return Err(ImageError::InvalidFormat),
        }
    }
    let literal = Huffman::new(&lengths[..literal_count])?;
    let distance = Huffman::new(&lengths[literal_count..])?;
    if literal.counts[0] as usize == literal_count {
        return Err(ImageError::InvalidFormat);
    }
    Ok((literal, distance))
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a = 1_u32;
    let mut b = 0_u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// PNG encoding
// ---------------------------------------------------------------------------

/// Encode an RGBA8 texture as a valid non-interlaced PNG using stored (uncompressed)
/// DEFLATE blocks. The output is deterministic and decodable by [`decode_png`].
pub fn encode_png(texture: &TextureAsset) -> Result<Vec<u8>, ImageError> {
    validate_texture_for_png(texture)?;
    let width = texture.width;
    let height = texture.height;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let row_bytes = width_usize
        .checked_mul(4)
        .ok_or(ImageError::LimitExceeded)?;
    let raw_len = height_usize
        .checked_mul(row_bytes.checked_add(1).ok_or(ImageError::LimitExceeded)?)
        .ok_or(ImageError::LimitExceeded)?;
    let raw = encode_png_scanlines(&texture.rgba8, width_usize, height_usize, row_bytes);
    if raw.len() != raw_len {
        return Err(ImageError::LimitExceeded);
    }
    let compressed = zlib_store(&raw);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    append_png_chunk(&mut out, *b"IHDR", &ihdr)?;
    append_png_chunk(&mut out, *b"IDAT", &compressed)?;
    append_png_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

/// Encode an RGBA8 texture and write it as a PNG file.
pub fn save_png(path: impl AsRef<Path>, texture: &TextureAsset) -> Result<(), ImageError> {
    let bytes = encode_png(texture)?;
    fs::write(path, bytes)?;
    Ok(())
}

fn encode_png_scanlines(rgba: &[u8], width: usize, height: usize, row_bytes: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(height * (row_bytes + 1));
    for y in 0..height {
        raw.push(0);
        let start = y * width * 4;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }
    raw
}

fn append_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) -> Result<(), ImageError> {
    let length = u32::try_from(data.len()).map_err(|_| ImageError::LimitExceeded)?;
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    Ok(())
}

fn zlib_store(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 65_535 * 5 + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65_535).collect()
    };
    for (index, chunk) in chunks.iter().enumerate() {
        let final_block = index + 1 == chunks.len();
        out.push(u8::from(final_block));
        let length = chunk.len() as u16;
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&(!length).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Encode an RGBA8 texture as an 8-bit grayscale PNG (color type 0).
/// Fails if any pixel is not grayscale opaque (R==G==B, A==255).
pub fn encode_png_gray8(texture: &TextureAsset) -> Result<Vec<u8>, ImageError> {
    encode_png_gray(texture, 8)
}

/// Encode an RGBA8 texture as a grayscale PNG (color type 0, bit depth 1/2/4/8).
/// Fails if any pixel is not grayscale opaque or cannot be represented by bit depth.
pub fn encode_png_gray(texture: &TextureAsset, bit_depth: u8) -> Result<Vec<u8>, ImageError> {
    validate_texture_for_png(texture)?;
    if !matches!(bit_depth, 1 | 2 | 4 | 8) {
        return Err(ImageError::UnsupportedFormat);
    }
    let width = texture.width as usize;
    let height = texture.height as usize;
    let maxv = (1u16 << bit_depth) - 1;
    let pixels_per_byte = (8 / bit_depth as usize).max(1);
    let row_bytes = width / pixels_per_byte + usize::from(width % pixels_per_byte != 0);
    let mut raw = Vec::with_capacity(height * (row_bytes + 1));
    for y in 0..height {
        raw.push(0);
        let mut packed: u8 = 0;
        let mut bits_in: u8 = 0;
        let row = &texture.rgba8[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let p = &row[x * 4..x * 4 + 4];
            if p[0] != p[1] || p[1] != p[2] || p[3] != 255 {
                return Err(ImageError::UnsupportedFormat);
            }
            let value = scale_to_bit_depth(p[0], bit_depth, maxv)?;
            if bit_depth == 8 {
                raw.push(value as u8);
            } else {
                let shift = 8 - bits_in - bit_depth;
                packed |= ((value as u8) & ((1u8 << bit_depth) - 1)) << shift;
                bits_in += bit_depth;
                if bits_in == 8 {
                    raw.push(packed);
                    packed = 0;
                    bits_in = 0;
                }
            }
        }
        if bit_depth != 8 && bits_in != 0 {
            raw.push(packed);
        }
    }
    build_png_from_raw(
        texture.width,
        texture.height,
        0,
        bit_depth,
        None,
        None,
        &raw,
    )
}

/// Encode an RGBA8 texture as 8-bit grayscale+alpha PNG (color type 4).
pub fn encode_png_gray_alpha8(texture: &TextureAsset) -> Result<Vec<u8>, ImageError> {
    validate_texture_for_png(texture)?;
    let width = texture.width as usize;
    let height = texture.height as usize;
    let mut raw = Vec::with_capacity(height * (width * 2 + 1));
    for y in 0..height {
        raw.push(0);
        let row = &texture.rgba8[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let p = &row[x * 4..x * 4 + 4];
            if p[0] != p[1] || p[1] != p[2] {
                return Err(ImageError::UnsupportedFormat);
            }
            raw.push(p[0]);
            raw.push(p[3]);
        }
    }
    build_png_from_raw(texture.width, texture.height, 4, 8, None, None, &raw)
}

/// Encode an RGBA8 texture as 8-bit RGB PNG (color type 2). Fails if alpha is not fully opaque.
pub fn encode_png_rgb8(texture: &TextureAsset) -> Result<Vec<u8>, ImageError> {
    validate_texture_for_png(texture)?;
    let width = texture.width as usize;
    let height = texture.height as usize;
    let mut raw = Vec::with_capacity(height * (width * 3 + 1));
    for y in 0..height {
        raw.push(0);
        let row = &texture.rgba8[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let p = &row[x * 4..x * 4 + 4];
            if p[3] != 255 {
                return Err(ImageError::UnsupportedFormat);
            }
            raw.push(p[0]);
            raw.push(p[1]);
            raw.push(p[2]);
        }
    }
    build_png_from_raw(texture.width, texture.height, 2, 8, None, None, &raw)
}

/// Encode an RGBA8 texture as indexed PNG (color type 3, bit depth 1/2/4/8).
/// Palette is built from exact colors present in the image; fails if too many colors.
pub fn encode_png_indexed(texture: &TextureAsset, bit_depth: u8) -> Result<Vec<u8>, ImageError> {
    validate_texture_for_png(texture)?;
    if !matches!(bit_depth, 1 | 2 | 4 | 8) {
        return Err(ImageError::UnsupportedFormat);
    }
    let max_colors = 1usize << bit_depth;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    for px in texture.rgba8.chunks_exact(4) {
        let color = [px[0], px[1], px[2], px[3]];
        if !palette.contains(&color) {
            if palette.len() >= max_colors {
                return Err(ImageError::UnsupportedFormat);
            }
            palette.push(color);
        }
    }
    if palette.is_empty() {
        palette.push([0, 0, 0, 0]);
    }
    let mut plte = Vec::with_capacity(palette.len() * 3);
    let mut trns: Vec<u8> = Vec::with_capacity(palette.len());
    let mut has_alpha = false;
    for c in &palette {
        plte.extend_from_slice(&[c[0], c[1], c[2]]);
        trns.push(c[3]);
        if c[3] != 255 {
            has_alpha = true;
        }
    }
    while has_alpha && trns.last() == Some(&255) {
        trns.pop();
    }
    if !has_alpha {
        trns.clear();
    }
    if plte.len() > MAX_PNG_PLTE_BYTES {
        return Err(ImageError::InvalidFormat);
    }

    let width = texture.width as usize;
    let height = texture.height as usize;
    let mut raw = Vec::new();
    for y in 0..height {
        raw.push(0);
        let mut packed: u8 = 0;
        let mut bits_in: u8 = 0;
        let row = &texture.rgba8[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let p = &row[x * 4..x * 4 + 4];
            let idx = palette
                .iter()
                .position(|c| c == &[p[0], p[1], p[2], p[3]])
                .ok_or(ImageError::UnsupportedFormat)? as u8;
            if bit_depth == 8 {
                raw.push(idx);
            } else {
                let shift = 8 - bits_in - bit_depth;
                packed |= (idx & ((1u8 << bit_depth) - 1)) << shift;
                bits_in += bit_depth;
                if bits_in == 8 {
                    raw.push(packed);
                    packed = 0;
                    bits_in = 0;
                }
            }
        }
        if bit_depth != 8 && bits_in != 0 {
            raw.push(packed);
        }
    }
    let trns_opt = if trns.is_empty() {
        None
    } else {
        Some(trns.as_slice())
    };
    build_png_from_raw(
        texture.width,
        texture.height,
        3,
        bit_depth,
        Some(&plte),
        trns_opt,
        &raw,
    )
}

fn validate_texture_for_png(texture: &TextureAsset) -> Result<(), ImageError> {
    let expected_pixels = validate_dimensions(texture.width, texture.height)?;
    let expected = expected_pixels
        .checked_mul(4)
        .ok_or(ImageError::LimitExceeded)?;
    if expected != texture.rgba8.len() {
        return Err(ImageError::InvalidFormat);
    }
    Ok(())
}

fn scale_to_bit_depth(value: u8, bit_depth: u8, maxv: u16) -> Result<u16, ImageError> {
    let scaled = (u16::from(value) * maxv + 127) / 255;
    let back = scale_gray(scaled, bit_depth);
    if back != value {
        return Err(ImageError::UnsupportedFormat);
    }
    Ok(scaled)
}

fn build_png_from_raw(
    width: u32,
    height: u32,
    color_type: u8,
    bit_depth: u8,
    palette: Option<&[u8]>,
    trns: Option<&[u8]>,
    raw: &[u8],
) -> Result<Vec<u8>, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::InvalidFormat);
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(ImageError::LimitExceeded);
    }
    let compressed = zlib_store(raw);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 0]);
    append_png_chunk(&mut out, *b"IHDR", &ihdr)?;
    if let Some(p) = palette {
        append_png_chunk(&mut out, *b"PLTE", p)?;
    }
    if let Some(t) = trns {
        append_png_chunk(&mut out, *b"tRNS", t)?;
    }
    append_png_chunk(&mut out, *b"IDAT", &compressed)?;
    append_png_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// BMP
// ---------------------------------------------------------------------------

/// Validated BITMAPINFOHEADER fields and derived row layout for BMP decoding.
struct BmpHeader {
    pixel_offset: usize,
    width: i32,
    width_u32: u32,
    height: u32,
    top_down: bool,
    bytes_per_pixel: usize,
    row_bytes: usize,
    stride: usize,
    pixel_count: usize,
}

/// Parse and validate the BMP information header and pixel-buffer bounds.
///
/// The caller has already checked the total size limit and the `BM` magic;
/// every remaining header read is range-checked here.
fn parse_bmp_header(bytes: &[u8]) -> Result<BmpHeader, ImageError> {
    let pixel_offset = u32::from_le_bytes(
        bytes[10..14]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    ) as usize;
    let dib_size = u32::from_le_bytes(
        bytes[14..18]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    ) as usize;
    if dib_size < 40 || bytes.len() < 14 + dib_size {
        return Err(ImageError::UnsupportedFormat);
    }
    let width = i32::from_le_bytes(
        bytes[18..22]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    let raw_height = i32::from_le_bytes(
        bytes[22..26]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    let planes = u16::from_le_bytes(
        bytes[26..28]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    let bits_per_pixel = u16::from_le_bytes(
        bytes[28..30]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    let compression = u32::from_le_bytes(
        bytes[30..34]
            .try_into()
            .map_err(|_| ImageError::InvalidFormat)?,
    );
    if width <= 0 || raw_height == 0 || planes != 1 || compression != 0 {
        return Err(ImageError::UnsupportedFormat);
    }
    if bits_per_pixel != 24 && bits_per_pixel != 32 {
        return Err(ImageError::UnsupportedFormat);
    }
    let top_down = raw_height < 0;
    let height = raw_height.unsigned_abs();
    let width_u32 = u32::try_from(width).map_err(|_| ImageError::InvalidFormat)?;
    let pixel_count = validate_dimensions(width_u32, height)?;
    let bytes_per_pixel = usize::from(bits_per_pixel / 8);
    let row_bytes = (width as usize)
        .checked_mul(bytes_per_pixel)
        .ok_or(ImageError::LimitExceeded)?;
    let stride = row_bytes
        .checked_add(3)
        .map(|value| value & !3)
        .ok_or(ImageError::LimitExceeded)?;
    let required = height
        .try_into()
        .ok()
        .and_then(|h: usize| h.checked_mul(stride))
        .and_then(|n| n.checked_add(pixel_offset))
        .ok_or(ImageError::LimitExceeded)?;
    if required > bytes.len() || pixel_offset < 14 + dib_size || pixel_offset > bytes.len() {
        return Err(ImageError::InvalidFormat);
    }
    Ok(BmpHeader {
        pixel_offset,
        width,
        width_u32,
        height,
        top_down,
        bytes_per_pixel,
        row_bytes,
        stride,
        pixel_count,
    })
}

/// Decode BMP data into an RGBA8 texture.
pub fn decode_bmp(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    if bytes.len() < 26 || !bytes.starts_with(b"BM") {
        return Err(ImageError::InvalidFormat);
    }
    let BmpHeader {
        pixel_offset,
        width,
        width_u32,
        height,
        top_down,
        bytes_per_pixel,
        row_bytes,
        stride,
        pixel_count,
    } = parse_bmp_header(bytes)?;
    let mut rgba = vec![0_u8; pixel_count * 4];
    let rows = height as usize;
    for y in 0..rows {
        let source_y = if top_down { y } else { rows - 1 - y };
        let row_start = pixel_offset
            .checked_add(
                source_y
                    .checked_mul(stride)
                    .ok_or(ImageError::LimitExceeded)?,
            )
            .ok_or(ImageError::LimitExceeded)?;
        let row_end = row_start
            .checked_add(row_bytes)
            .ok_or(ImageError::LimitExceeded)?;
        let row = bytes
            .get(row_start..row_end)
            .ok_or(ImageError::InvalidFormat)?;
        let out_start = y * (width as usize) * 4;
        for x in 0..width as usize {
            let b = row[x * bytes_per_pixel];
            let g = row[x * bytes_per_pixel + 1];
            let r = row[x * bytes_per_pixel + 2];
            let a = if bytes_per_pixel == 4 {
                row[x * bytes_per_pixel + 3]
            } else {
                255
            };
            let destination = &mut rgba[out_start + x * 4..out_start + x * 4 + 4];
            destination.copy_from_slice(&[r, g, b, a]);
        }
    }
    TextureAsset::new(width_u32, height, rgba).map_err(|_| ImageError::LimitExceeded)
}

// ---------------------------------------------------------------------------
// TGA
// ---------------------------------------------------------------------------

/// Decode TGA data into an RGBA8 texture.
pub fn decode_tga(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ImageError::LimitExceeded);
    }
    if bytes.len() < 18 {
        return Err(ImageError::InvalidFormat);
    }
    let id_length = usize::from(bytes[0]);
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    if color_map_type != 0 {
        return Err(ImageError::UnsupportedFormat);
    }
    let width = u32::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let height = u32::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let pixel_depth = bytes[16];
    let descriptor = bytes[17];
    if descriptor & 0xC0 != 0 {
        return Err(ImageError::UnsupportedFormat);
    }
    let alpha_attribute_bits = descriptor & 0x0F;
    let channels = match (image_type, pixel_depth) {
        (2 | 10, 24) => 3,
        (2 | 10, 32) => 4,
        (3 | 11, 8) => 1,
        _ => return Err(ImageError::UnsupportedFormat),
    };
    match channels {
        4 => {
            if alpha_attribute_bits != 0 && alpha_attribute_bits != 8 {
                return Err(ImageError::UnsupportedFormat);
            }
        }
        _ => {
            if alpha_attribute_bits != 0 {
                return Err(ImageError::UnsupportedFormat);
            }
        }
    }
    let pixels = validate_dimensions(width, height)?;
    let start = 18_usize
        .checked_add(id_length)
        .ok_or(ImageError::LimitExceeded)?;
    if start > bytes.len() {
        return Err(ImageError::InvalidFormat);
    }
    let decoded = decode_tga_pixels(bytes, start, pixels, channels, image_type)?;
    let rgba = expand_tga_pixels(&decoded, width, height, channels, descriptor)?;
    TextureAsset::new(width, height, rgba).map_err(|_| ImageError::LimitExceeded)
}

fn decode_tga_pixels(
    bytes: &[u8],
    start: usize,
    pixel_count: usize,
    channels: usize,
    image_type: u8,
) -> Result<Vec<u8>, ImageError> {
    let total = pixel_count
        .checked_mul(channels)
        .ok_or(ImageError::LimitExceeded)?;
    let mut decoded = Vec::with_capacity(total);
    if image_type == 2 || image_type == 3 {
        let data = bytes
            .get(start..start.checked_add(total).ok_or(ImageError::LimitExceeded)?)
            .ok_or(ImageError::InvalidFormat)?;
        decoded.extend_from_slice(data);
        return Ok(decoded);
    }
    let mut offset = start;
    while decoded.len() < total {
        let header = *bytes.get(offset).ok_or(ImageError::InvalidFormat)?;
        offset += 1;
        let count = usize::from(header & 0x7f) + 1;
        let needed = count
            .checked_mul(channels)
            .ok_or(ImageError::LimitExceeded)?;
        if decoded
            .len()
            .checked_add(needed)
            .map_or(true, |n| n > total)
        {
            return Err(ImageError::InvalidFormat);
        }
        if (header & 0x80) != 0 {
            let pixel = bytes
                .get(offset..offset + channels)
                .ok_or(ImageError::InvalidFormat)?;
            offset += channels;
            for _ in 0..count {
                decoded.extend_from_slice(pixel);
            }
        } else {
            let data = bytes
                .get(offset..offset + needed)
                .ok_or(ImageError::InvalidFormat)?;
            offset += needed;
            decoded.extend_from_slice(data);
        }
    }
    Ok(decoded)
}

fn expand_tga_pixels(
    decoded: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    descriptor: u8,
) -> Result<Vec<u8>, ImageError> {
    let width_usize = width as usize;
    let height_usize = height as usize;
    let pixel_count = width_usize
        .checked_mul(height_usize)
        .ok_or(ImageError::LimitExceeded)?;
    let expected = pixel_count
        .checked_mul(channels)
        .ok_or(ImageError::LimitExceeded)?;
    if decoded.len() != expected {
        return Err(ImageError::InvalidFormat);
    }
    let top_origin = descriptor & 0x20 != 0;
    let right_origin = descriptor & 0x10 != 0;
    let mut rgba = vec![
        0_u8;
        pixel_count
            .checked_mul(4)
            .ok_or(ImageError::LimitExceeded)?
    ];
    for source_y in 0..height_usize {
        let y = if top_origin {
            source_y
        } else {
            height_usize - 1 - source_y
        };
        for source_x in 0..width_usize {
            let x = if right_origin {
                width_usize - 1 - source_x
            } else {
                source_x
            };
            let source_index = (source_y * width_usize + source_x) * channels;
            let destination_index = (y * width_usize + x) * 4;
            let source = decoded
                .get(source_index..source_index + channels)
                .ok_or(ImageError::InvalidFormat)?;
            let destination = rgba
                .get_mut(destination_index..destination_index + 4)
                .ok_or(ImageError::InvalidFormat)?;
            let pixel = match channels {
                1 => {
                    let gray = source[0];
                    [gray, gray, gray, 255]
                }
                3 => [source[2], source[1], source[0], 255],
                _ => [source[2], source[1], source[0], source[3]],
            };
            destination.copy_from_slice(&pixel);
        }
    }
    Ok(rgba)
}

// ---------------------------------------------------------------------------
// Radiance HDR (RGBE)
// ---------------------------------------------------------------------------

/// Maximum HDR width/height (shared with the LDR decoders).
const MAX_HDR_DIMENSION: u32 = MAX_IMAGE_DIMENSION;
/// Maximum HDR pixel count; 16M pixels occupy 192 MiB as `[f32; 3]`.
const MAX_HDR_PIXELS: usize = 16 * 1024 * 1024;
/// Maximum bytes scanned for the HDR header plus resolution line.
const MAX_HDR_HEADER_BYTES: usize = 64 * 1024;
/// Smallest nonzero magnitude representable by Radiance RGBE (exponent 1, mantissa 1).
pub const RGBE_MIN_VALUE: f32 = 2.295_9e-41; // 2^-135

/// Errors produced by Radiance HDR decoding, encoding, and tone mapping.
#[derive(Debug)]
pub enum HdrError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// File does not start with `#?RADIANCE` or `#?RGBE`.
    InvalidMagic,
    /// Header is structurally invalid (missing/duplicate `FORMAT`, bad header).
    InvalidHeader,
    /// `FORMAT` is present but not `32-bit_rle_rgbe` (for example `32-bit_rle_xyze`).
    UnsupportedFormat,
    /// Resolution orientation is not a supported `±Y H ±X W` layout.
    UnsupportedOrientation,
    /// Resolution line is malformed or has a non-decimal/negative dimension.
    InvalidResolution,
    /// Width or height is zero.
    InvalidDimensions,
    /// Image exceeds dimension, pixel, header, or input byte limits.
    LimitExceeded,
    /// Input ended before the header, a scanline, or pixel data was complete.
    Truncated,
    /// Run-length stream contains an invalid code or illegal repeat.
    InvalidRle,
    /// Scanline or run length does not match the declared width.
    RleLengthMismatch,
    /// Bytes remain after the last declared scanline.
    TrailingData,
    /// Pixel component (or exposure) is NaN or infinite.
    NonFiniteValue,
    /// Pixel component is negative; RGBE represents non-negative radiance only.
    NegativeValue,
    /// `pixels.len()` does not equal `width * height`.
    PixelCountMismatch,
    /// Exposure value is negative or not finite.
    InvalidExposure,
}
impl fmt::Display for HdrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "?????? ?????-?????? HDR-???????????: {error}"),
            Self::InvalidMagic => f.write_str("???????? ????????? HDR-???????????"),
            Self::InvalidHeader => f.write_str("???????????? ????????? HDR-???????????"),
            Self::UnsupportedFormat => f.write_str("???????????????? ?????? HDR-???????????"),
            Self::UnsupportedOrientation => {
                f.write_str("???????????????? ?????????? HDR-???????????")
            }
            Self::InvalidResolution | Self::InvalidExposure => {
                f.write_str("???????????? ?????????? HDR")
            }
            Self::InvalidDimensions => f.write_str("??????? ??????? HDR-???????????"),
            Self::LimitExceeded => f.write_str("HDR-??????????? ????????? ????? ???????"),
            Self::Truncated => f.write_str("?????????? ?????? HDR-???????????"),
            Self::InvalidRle => f.write_str("???????????? ?????? RLE HDR-???????????"),
            Self::RleLengthMismatch => f.write_str("???????????? ????? RLE-?????? HDR"),
            Self::TrailingData => f.write_str("?????? ?????? ????? HDR-???????????"),
            Self::NonFiniteValue | Self::PixelCountMismatch => {
                f.write_str("???????????? ?????????? ???????? HDR")
            }
            Self::NegativeValue => f.write_str("????????????? ???????? HDR"),
        }
    }
}
impl std::error::Error for HdrError {}
impl From<std::io::Error> for HdrError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Linear floating-point HDR image in row-major, top-to-bottom, left-to-right order.
///
/// Each pixel stores linear RGB in `[f32; 3]`. The contract is that every component is
/// finite and non-negative (negative zero is accepted as zero); Radiance RGBE cannot
/// represent negative radiance. Values below the minimum RGBE magnitude
/// ([`RGBE_MIN_VALUE`]) quantize to zero on encode.
#[derive(Debug, Clone, PartialEq)]
pub struct HdrImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major linear RGB pixels, `width * height` entries.
    pub pixels: Vec<[f32; 3]>,
}

impl HdrImage {
    /// Construct a validated HDR image, checking dimensions, pixel count, and that
    /// every component is finite and non-negative.
    pub fn new(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Result<Self, HdrError> {
        let expected = validate_hdr_dimensions(width, height)?;
        if pixels.len() != expected {
            return Err(HdrError::PixelCountMismatch);
        }
        for pixel in &pixels {
            validate_hdr_pixel(*pixel)?;
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Convert to an RGBA8 texture for previews using exposure and a Reinhard tone map.
    ///
    /// Formula (documented contract): for each linear component `c`,
    /// `x = c * exposure`; `m = 1` if `x` overflows to infinity, otherwise
    /// `m = x / (1 + x)`; then sRGB transfer
    /// `s = 12.92*m` for `m <= 0.0031308`, else `s = 1.055*m^(1/2.4) - 0.055`;
    /// finally `byte = floor(clamp(s, 0, 1) * 255 + 0.5)`. Alpha is always 255.
    /// `exposure` must be finite and non-negative.
    pub fn to_ldr_texture(&self, exposure: f32) -> Result<TextureAsset, HdrError> {
        validate_hdr_image(self)?;
        if !exposure.is_finite() || exposure < 0.0 {
            return Err(HdrError::InvalidExposure);
        }
        let mut rgba = Vec::with_capacity(self.pixels.len() * 4);
        for &pixel in &self.pixels {
            for &component in &pixel {
                let linear = component * exposure;
                let mapped = if linear <= 0.0 {
                    0.0
                } else if linear.is_infinite() {
                    1.0
                } else {
                    linear / (1.0 + linear)
                };
                let srgb = if mapped <= 0.003_130_8 {
                    12.92 * mapped
                } else {
                    1.055 * mapped.powf(1.0 / 2.4) - 0.055
                };
                let value = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5).floor();
                rgba.push(value as u8);
            }
            rgba.push(255);
        }
        TextureAsset::new(self.width, self.height, rgba).map_err(|_| HdrError::LimitExceeded)
    }
}

fn validate_hdr_dimensions(width: u32, height: u32) -> Result<usize, HdrError> {
    if width == 0 || height == 0 {
        return Err(HdrError::InvalidDimensions);
    }
    if width > MAX_HDR_DIMENSION || height > MAX_HDR_DIMENSION {
        return Err(HdrError::LimitExceeded);
    }
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or(HdrError::LimitExceeded)?;
    if pixels > MAX_HDR_PIXELS {
        return Err(HdrError::LimitExceeded);
    }
    let bytes = pixels.checked_mul(12).ok_or(HdrError::LimitExceeded)?;
    if bytes > MAX_DECODED_BYTES {
        return Err(HdrError::LimitExceeded);
    }
    Ok(pixels)
}

fn validate_hdr_pixel(pixel: [f32; 3]) -> Result<(), HdrError> {
    for component in pixel {
        if !component.is_finite() {
            return Err(HdrError::NonFiniteValue);
        }
        if component < 0.0 {
            return Err(HdrError::NegativeValue);
        }
    }
    Ok(())
}

fn validate_hdr_image(image: &HdrImage) -> Result<usize, HdrError> {
    let expected = validate_hdr_dimensions(image.width, image.height)?;
    if image.pixels.len() != expected {
        return Err(HdrError::PixelCountMismatch);
    }
    for &pixel in &image.pixels {
        validate_hdr_pixel(pixel)?;
    }
    Ok(expected)
}

struct HdrResolution {
    width: u32,
    height: u32,
    /// `+Y` stores scanlines bottom-to-top; flip to canonical top-to-bottom.
    flip_y: bool,
    /// `-X` stores pixels right-to-left; flip to canonical left-to-right.
    flip_x: bool,
}

struct HdrReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> HdrReader<'a> {
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_u8(&mut self) -> Result<u8, HdrError> {
        let byte = *self.data.get(self.pos).ok_or(HdrError::Truncated)?;
        self.pos += 1;
        Ok(byte)
    }

    fn read_slice(&mut self, length: usize) -> Result<&'a [u8], HdrError> {
        let end = self.pos.checked_add(length).ok_or(HdrError::Truncated)?;
        let slice = self.data.get(self.pos..end).ok_or(HdrError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_rgbe(&mut self) -> Result<[u8; 4], HdrError> {
        let bytes = self.read_slice(4)?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

fn read_hdr_line<'a>(
    bytes: &'a [u8],
    offset: &mut usize,
    limit: usize,
) -> Result<&'a [u8], HdrError> {
    let start = *offset;
    if start >= bytes.len() {
        return Err(HdrError::Truncated);
    }
    let max_end = limit.min(bytes.len());
    if start >= max_end {
        return Err(HdrError::LimitExceeded);
    }
    let search = &bytes[start..max_end];
    match search.iter().position(|&byte| byte == b'\n') {
        Some(relative) => {
            let end = start + relative;
            *offset = end + 1;
            let mut line = &bytes[start..end];
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            Ok(line)
        }
        None => {
            if bytes.len() >= limit {
                Err(HdrError::LimitExceeded)
            } else {
                Err(HdrError::Truncated)
            }
        }
    }
}

fn parse_axis_token(token: &[u8]) -> Result<(bool, u8), HdrError> {
    if token.len() != 2 {
        return Err(HdrError::InvalidResolution);
    }
    let positive = match token[0] {
        b'+' => true,
        b'-' => false,
        _ => return Err(HdrError::InvalidResolution),
    };
    let axis = token[1];
    if axis != b'X' && axis != b'Y' {
        return Err(HdrError::InvalidResolution);
    }
    Ok((positive, axis))
}

fn parse_dimension_token(token: &[u8]) -> Result<u32, HdrError> {
    if token.is_empty() || !token.iter().all(u8::is_ascii_digit) {
        return Err(HdrError::InvalidResolution);
    }
    let mut value = 0_u32;
    for &byte in token {
        let digit = u32::from(byte - b'0');
        value = value
            .checked_mul(10)
            .and_then(|current| current.checked_add(digit))
            .ok_or(HdrError::LimitExceeded)?;
    }
    Ok(value)
}

fn parse_hdr_resolution(line: &[u8]) -> Result<HdrResolution, HdrError> {
    let mut tokens = line
        .split(|&byte| byte == b' ' || byte == b'\t')
        .filter(|token| !token.is_empty());
    let y_token = tokens.next().ok_or(HdrError::InvalidResolution)?;
    let height_token = tokens.next().ok_or(HdrError::InvalidResolution)?;
    let x_token = tokens.next().ok_or(HdrError::InvalidResolution)?;
    let width_token = tokens.next().ok_or(HdrError::InvalidResolution)?;
    if tokens.next().is_some() {
        return Err(HdrError::InvalidResolution);
    }
    let (y_positive, y_axis) = parse_axis_token(y_token)?;
    if y_axis != b'Y' {
        return Err(HdrError::UnsupportedOrientation);
    }
    let (x_positive, x_axis) = parse_axis_token(x_token)?;
    if x_axis != b'X' {
        return Err(HdrError::UnsupportedOrientation);
    }
    let height = parse_dimension_token(height_token)?;
    let width = parse_dimension_token(width_token)?;
    validate_hdr_dimensions(width, height)?;
    Ok(HdrResolution {
        width,
        height,
        flip_y: y_positive,
        flip_x: !x_positive,
    })
}

/// Convert four RGBE bytes into linear RGB.
///
/// `E == 0` decodes to black. Otherwise the result is
/// `(M / 256) * 2^(E - 128)` computed as `M * 2^(E - 136)`; for `E = 255` the
/// maximum is `(255/256) * 2^127` which remains finite in `f32`.
fn rgbe_to_linear(rgbe: [u8; 4]) -> [f32; 3] {
    if rgbe[3] == 0 {
        return [0.0, 0.0, 0.0];
    }
    let exponent = i32::from(rgbe[3]) - 136;
    [
        scale_pow2(f32::from(rgbe[0]), exponent),
        scale_pow2(f32::from(rgbe[1]), exponent),
        scale_pow2(f32::from(rgbe[2]), exponent),
    ]
}

/// Multiply a finite value by `2^exponent` in bounded power-of-two steps so that
/// intermediate factors stay in the normal `f32` exponent range (MSRV-safe, no `powi`).
fn scale_pow2(mut value: f32, mut exponent: i32) -> f32 {
    while exponent > 96 {
        value *= f32::from_bits((127_u32 + 96_u32) << 23);
        exponent -= 96;
    }
    while exponent < -96 {
        value *= f32::from_bits((127_u32 - 96_u32) << 23);
        exponent += 96;
    }
    if exponent != 0 {
        value *= f32::from_bits(((127_i32 + exponent) as u32) << 23);
    }
    value
}

/// Return `e` such that `value = m * 2^e` with `0.5 <= m < 1` for positive finite `value`.
fn binary_exponent(value: f32) -> i32 {
    let bits = value.to_bits();
    let exponent_field = ((bits >> 23) & 0xff) as i32;
    if exponent_field != 0 {
        exponent_field - 126
    } else {
        // Normalize subnormals by an exact power-of-two scale (2^24).
        let scaled = value * 16_777_216.0;
        let scaled_exponent = ((scaled.to_bits() >> 23) & 0xff) as i32;
        scaled_exponent - 126 - 24
    }
}

fn round_scaled(component: f32, shift: i32) -> f32 {
    if component == 0.0 {
        0.0
    } else {
        scale_pow2(component, shift).round()
    }
}

/// Convert one linear RGB pixel to canonical Radiance RGBE bytes.
///
/// Nonzero pixels are normalized so that the maximum mantissa lies in `128..=255`
/// whenever the exponent is not clamped to the RGBE minimum. Components are rounded
/// to the nearest mantissa; if the maximum rounds to 256 the exponent is bumped and
/// all mantissas are recomputed. Exponents are clamped to `1..=255` and mantissas to
/// `0..=255`; values below the RGBE minimum quantize to `[0, 0, 0, 0]`.
fn linear_to_rgbe(rgb: [f32; 3]) -> Result<[u8; 4], HdrError> {
    validate_hdr_pixel(rgb)?;
    let max_component = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_component == 0.0 {
        return Ok([0, 0, 0, 0]);
    }
    let exponent = binary_exponent(max_component);
    let mut exp_code = (exponent + 128).clamp(1, 255);
    let mut shift = 8 - (exp_code - 128);
    let mut mantissas = [
        round_scaled(rgb[0], shift),
        round_scaled(rgb[1], shift),
        round_scaled(rgb[2], shift),
    ];
    let max_mantissa = mantissas[0].max(mantissas[1]).max(mantissas[2]);
    if max_mantissa >= 256.0 && exp_code < 255 {
        exp_code += 1;
        shift -= 1;
        mantissas = [
            round_scaled(rgb[0], shift),
            round_scaled(rgb[1], shift),
            round_scaled(rgb[2], shift),
        ];
    }
    let mut out = [0_u8; 4];
    let mut any_nonzero = false;
    for (slot, &mantissa) in out.iter_mut().zip(mantissas.iter()) {
        let clamped = mantissa.clamp(0.0, 255.0);
        let value = clamped as u8;
        if value != 0 {
            any_nonzero = true;
        }
        *slot = value;
    }
    if !any_nonzero {
        return Ok([0, 0, 0, 0]);
    }
    out[3] = exp_code as u8;
    Ok(out)
}

fn decode_new_rle_scanline(
    reader: &mut HdrReader<'_>,
    width: usize,
    scanline: &mut [u8],
) -> Result<(), HdrError> {
    for channel in 0..4 {
        let mut written = 0_usize;
        while written < width {
            let code = reader.read_u8()?;
            if code == 0 {
                return Err(HdrError::InvalidRle);
            }
            if code > 128 {
                let count = usize::from(code - 128);
                let value = reader.read_u8()?;
                if written + count > width {
                    return Err(HdrError::RleLengthMismatch);
                }
                for _ in 0..count {
                    scanline[written * 4 + channel] = value;
                    written += 1;
                }
            } else {
                let count = usize::from(code);
                if written + count > width {
                    return Err(HdrError::RleLengthMismatch);
                }
                let bytes = reader.read_slice(count)?;
                for (offset, &value) in bytes.iter().enumerate() {
                    scanline[(written + offset) * 4 + channel] = value;
                }
                written += count;
            }
        }
    }
    Ok(())
}

/// Decode an old-format/flat scanline.
///
/// A literal pixel is four RGBE bytes. A pixel `(1, 1, 1, n)` is a repeat marker:
/// it repeats the previous pixel `n << rshift` times, with consecutive markers
/// forming a little-endian multi-byte count (`rshift` steps by 8, up to 4 bytes).
/// A repeat marker at the start of a scanline, a shift beyond 24 bits, and a repeat
/// that would overrun the scanline width are rejected.
fn decode_old_scanline(
    reader: &mut HdrReader<'_>,
    width: usize,
    scanline: &mut [u8],
) -> Result<(), HdrError> {
    let mut written = 0_usize;
    let mut rshift = 0_u32;
    let mut last_pixel = [0_u8; 4];
    let mut has_last = false;
    while written < width {
        let pixel = reader.read_rgbe()?;
        if pixel[0] == 1 && pixel[1] == 1 && pixel[2] == 1 {
            if !has_last || rshift > 24 {
                return Err(HdrError::InvalidRle);
            }
            let count = u64::from(pixel[3]) << rshift;
            if count > (width - written) as u64 {
                return Err(HdrError::RleLengthMismatch);
            }
            let count = count as usize;
            for _ in 0..count {
                scanline[written * 4..written * 4 + 4].copy_from_slice(&last_pixel);
                written += 1;
            }
            rshift += 8;
        } else {
            scanline[written * 4..written * 4 + 4].copy_from_slice(&pixel);
            written += 1;
            last_pixel = pixel;
            has_last = true;
            rshift = 0;
        }
    }
    Ok(())
}

fn decode_hdr_scanline(
    reader: &mut HdrReader<'_>,
    width: usize,
    scanline: &mut [u8],
) -> Result<(), HdrError> {
    if width >= 8 {
        if reader.remaining() < 4 {
            return Err(HdrError::Truncated);
        }
        let header = &reader.data[reader.pos..reader.pos + 4];
        if header[0] == 2 && header[1] == 2 && header[2] & 0x80 == 0 {
            let length = (usize::from(header[2]) << 8) | usize::from(header[3]);
            if length != width {
                return Err(HdrError::RleLengthMismatch);
            }
            reader.pos += 4;
            return decode_new_rle_scanline(reader, width, scanline);
        }
    }
    decode_old_scanline(reader, width, scanline)
}

/// Decode Radiance HDR (`.hdr`, RGBE) data into a linear floating-point [`HdrImage`].
///
/// Supported header magic is `#?RADIANCE` or `#?RGBE`; header lines may include
/// comments (`#`) and unknown fields (such as `EXPOSURE=`), but `FORMAT=32-bit_rle_rgbe`
/// is required exactly once before the terminating blank line. `FORMAT=32-bit_rle_xyze`
/// and other formats return [`HdrError::UnsupportedFormat`]. Supported resolution lines
/// are all four sign variants of `±Y H ±X W` with `Y` first and `X` second; `+Y` and/or
/// `-X` are flipped into canonical top-to-bottom, left-to-right scanline order. Any
/// other axis order returns [`HdrError::UnsupportedOrientation`]. CRLF line endings are
/// accepted. New RLE is used for widths 8..=32767; narrower scanlines and scanlines
/// without the `2 2 hi lo` marker use the flat/old-RLE fallback. Trailing bytes after
/// the final scanline are rejected with [`HdrError::TrailingData`].
pub fn decode_hdr(bytes: &[u8]) -> Result<HdrImage, HdrError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(HdrError::LimitExceeded);
    }
    let mut offset = 0_usize;
    let magic = read_hdr_line(bytes, &mut offset, MAX_HDR_HEADER_BYTES)?;
    if magic != b"#?RADIANCE" && magic != b"#?RGBE" {
        return Err(HdrError::InvalidMagic);
    }
    let mut saw_format = false;
    loop {
        let line = read_hdr_line(bytes, &mut offset, MAX_HDR_HEADER_BYTES)?;
        if line.is_empty() {
            break;
        }
        if line[0] == b'#' {
            continue;
        }
        if let Some(value) = line.strip_prefix(b"FORMAT=") {
            if saw_format {
                return Err(HdrError::InvalidHeader);
            }
            if value != b"32-bit_rle_rgbe" {
                return Err(HdrError::UnsupportedFormat);
            }
            saw_format = true;
        }
    }
    if !saw_format {
        return Err(HdrError::InvalidHeader);
    }
    let resolution_line = read_hdr_line(bytes, &mut offset, MAX_HDR_HEADER_BYTES)?;
    if resolution_line.is_empty() {
        return Err(HdrError::InvalidResolution);
    }
    let resolution = parse_hdr_resolution(resolution_line)?;
    let width = resolution.width as usize;
    let height = resolution.height as usize;
    let pixel_count = validate_hdr_dimensions(resolution.width, resolution.height)?;
    let mut pixels = vec![[0.0_f32; 3]; pixel_count];
    let mut scanline = vec![0_u8; width * 4];
    let mut reader = HdrReader {
        data: bytes,
        pos: offset,
    };
    for source_y in 0..height {
        decode_hdr_scanline(&mut reader, width, &mut scanline)?;
        let destination_y = if resolution.flip_y {
            height - 1 - source_y
        } else {
            source_y
        };
        for source_x in 0..width {
            let destination_x = if resolution.flip_x {
                width - 1 - source_x
            } else {
                source_x
            };
            let base = source_x * 4;
            let rgbe = [
                scanline[base],
                scanline[base + 1],
                scanline[base + 2],
                scanline[base + 3],
            ];
            pixels[destination_y * width + destination_x] = rgbe_to_linear(rgbe);
        }
    }
    if reader.remaining() != 0 {
        return Err(HdrError::TrailingData);
    }
    Ok(HdrImage {
        width: resolution.width,
        height: resolution.height,
        pixels,
    })
}

fn encode_rle_component(data: &[u8], out: &mut Vec<u8>) {
    let mut index = 0_usize;
    while index < data.len() {
        let value = data[index];
        let mut run = 1_usize;
        while index + run < data.len() && run < 127 && data[index + run] == value {
            run += 1;
        }
        if run >= 3 {
            out.push((128 + run) as u8);
            out.push(value);
            index += run;
        } else {
            let mut end = index;
            while end < data.len() && end - index < 128 {
                if end > index
                    && end + 2 < data.len()
                    && data[end] == data[end + 1]
                    && data[end + 1] == data[end + 2]
                {
                    break;
                }
                end += 1;
            }
            let count = end - index;
            out.push(count as u8);
            out.extend_from_slice(&data[index..end]);
            index = end;
        }
    }
}

fn encode_rle_scanline(out: &mut Vec<u8>, width: usize, row: &[[u8; 4]], channel: &mut Vec<u8>) {
    out.push(2);
    out.push(2);
    out.push((width >> 8) as u8);
    out.push((width & 0xff) as u8);
    for component in 0..4 {
        channel.clear();
        for pixel in row {
            channel.push(pixel[component]);
        }
        encode_rle_component(channel, out);
    }
}

/// Encode a linear [`HdrImage`] as deterministic Radiance HDR (RGBE).
///
/// The emitted header is exactly
/// `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y <height> +X <width>\n` followed by
/// top-to-bottom scanlines. Scanlines of width 8..=32767 use the standard new RLE
/// format; narrower scanlines (width < 8) are written flat as 4-byte RGBE pixels.
/// Nonzero pixels are normalized with the maximum mantissa in `128..=255` (unless
/// clamped to the minimum exponent), so flat scanlines never contain literal
/// `(1, 1, 1, n)` repeat markers. All RGB components must be finite and non-negative;
/// values above the RGBE maximum saturate, and values below [`RGBE_MIN_VALUE`]
/// quantize to zero. The output is deterministic for equal input.
pub fn encode_hdr(image: &HdrImage) -> Result<Vec<u8>, HdrError> {
    let pixel_count = validate_hdr_image(image)?;
    let header = format!(
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n",
        image.height, image.width
    );
    let estimated = pixel_count
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(header.len()))
        .ok_or(HdrError::LimitExceeded)?;
    if estimated > MAX_INPUT_BYTES {
        return Err(HdrError::LimitExceeded);
    }
    let width = image.width as usize;
    let mut out = Vec::with_capacity(estimated);
    out.extend_from_slice(header.as_bytes());
    let mut row_rgbe = vec![[0_u8; 4]; width];
    let mut channel = Vec::with_capacity(width);
    for row in image.pixels.chunks_exact(width) {
        for (slot, &pixel) in row_rgbe.iter_mut().zip(row.iter()) {
            *slot = linear_to_rgbe(pixel)?;
        }
        if width >= 8 {
            encode_rle_scanline(&mut out, width, &row_rgbe, &mut channel);
        } else {
            for pixel in &row_rgbe {
                out.extend_from_slice(pixel);
            }
        }
    }
    Ok(out)
}

/// Encode an HDR image and write it as a `.hdr` file.
pub fn save_hdr(path: impl AsRef<Path>, image: &HdrImage) -> Result<(), HdrError> {
    let bytes = encode_hdr(image)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Load and decode a Radiance HDR file, enforcing the input byte limit.
pub fn load_hdr(path: impl AsRef<Path>) -> Result<HdrImage, HdrError> {
    let path = path.as_ref();
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_INPUT_BYTES as u64 {
        return Err(HdrError::LimitExceeded);
    }
    let bytes = fs::read(path)?;
    decode_hdr(&bytes)
}

/// Decode HDR bytes and tone-map them to an RGBA8 preview texture using `exposure`.
///
/// The tone-mapping formula and exposure contract are documented on
/// [`HdrImage::to_ldr_texture`].
pub fn decode_hdr_to_rgba8(bytes: &[u8], exposure: f32) -> Result<TextureAsset, HdrError> {
    let image = decode_hdr(bytes)?;
    image.to_ldr_texture(exposure)
}

// ---------------------------------------------------------------------------
// OpenEXR (scanline, NONE/RLE, HALF/FLOAT)
// ---------------------------------------------------------------------------

const EXR_MAGIC: u32 = 20_000_630;
const EXR_VERSION: u8 = 2;
const EXR_MAX_SCANLINE_BLOCK_BYTES: usize = 64 * 1024 * 1024;

/// Errors produced by `OpenEXR` decoding, encoding, and loading.
#[derive(Debug)]
pub enum ExrError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// EXR bytes, header, or chunk structure is invalid.
    InvalidFormat,
    /// EXR feature is valid but unsupported by this codec (ZIP/PIZ/tiled/multipart/etc.).
    UnsupportedFormat,
    /// Image dimensions or byte sizes exceed limits.
    LimitExceeded,
    /// Pixel values are not finite (NaN/Inf) where finite values are required.
    NonFiniteValue,
}

impl fmt::Display for ExrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "EXR I/O error: {error}"),
            Self::InvalidFormat => f.write_str("invalid EXR data"),
            Self::UnsupportedFormat => f.write_str("unsupported EXR variant"),
            Self::LimitExceeded => f.write_str("EXR exceeds limits"),
            Self::NonFiniteValue => f.write_str("EXR contains non-finite pixel value"),
        }
    }
}

impl std::error::Error for ExrError {}

impl From<std::io::Error> for ExrError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// `OpenEXR` scanline compression supported by this codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrCompression {
    /// No compression.
    None,
    /// `OpenEXR` RLE compression.
    Rle,
}

impl ExrCompression {
    fn from_u8(value: u8) -> Result<Self, ExrError> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Rle),
            2..=9 => Err(ExrError::UnsupportedFormat),
            _ => Err(ExrError::InvalidFormat),
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Rle => 1,
        }
    }
}

/// `OpenEXR` channel pixel type supported by this codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrPixelType {
    /// IEEE 754 binary16.
    Half,
    /// IEEE 754 binary32.
    Float,
}

impl ExrPixelType {
    fn from_i32(value: i32) -> Result<Self, ExrError> {
        match value {
            1 => Ok(Self::Half),
            2 => Ok(Self::Float),
            0 => Err(ExrError::UnsupportedFormat), // UINT
            _ => Err(ExrError::InvalidFormat),
        }
    }

    fn as_i32(self) -> i32 {
        match self {
            Self::Half => 1,
            Self::Float => 2,
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Float => 4,
        }
    }
}

/// Options for [`encode_exr_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrEncodeOptions {
    /// Scanline compression.
    pub compression: ExrCompression,
    /// Pixel type for stored channels.
    pub pixel_type: ExrPixelType,
}

impl Default for ExrEncodeOptions {
    fn default() -> Self {
        Self {
            compression: ExrCompression::None,
            pixel_type: ExrPixelType::Half,
        }
    }
}

/// Decoded `OpenEXR` image as linear RGBA f32 pixels.
///
/// Channels R, G, B are required in the source. A is optional (defaults to 1.0).
/// Values are finite f32 and may be negative (EXR supports signed HDR values).
/// Pixel order is row-major, top-to-bottom relative to data window minimum.
#[derive(Clone, Debug, PartialEq)]
pub struct ExrImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major linear RGBA pixels.
    pub rgba_f32: Vec<[f32; 4]>,
}

impl ExrImage {
    fn validate_dimensions(width: u32, height: u32) -> Result<usize, ExrError> {
        if width == 0 || height == 0 {
            return Err(ExrError::InvalidFormat);
        }
        if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
            return Err(ExrError::LimitExceeded);
        }
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or(ExrError::LimitExceeded)?;
        let bytes = pixels.checked_mul(16).ok_or(ExrError::LimitExceeded)?;
        if bytes > MAX_DECODED_BYTES {
            return Err(ExrError::LimitExceeded);
        }
        Ok(pixels)
    }

    /// Converts to an RGBA8 [`TextureAsset`] with simple exposure and Reinhard tone mapping.
    ///
    /// Negative values are clamped to 0. Alpha is clamped to [0, 1].
    pub fn to_ldr_texture(&self, exposure: f32) -> Result<TextureAsset, ExrError> {
        if !exposure.is_finite() || exposure < 0.0 {
            return Err(ExrError::InvalidFormat);
        }
        let pixels = Self::validate_dimensions(self.width, self.height)?;
        if self.rgba_f32.len() != pixels {
            return Err(ExrError::InvalidFormat);
        }
        let mut rgba8 = Vec::with_capacity(pixels.checked_mul(4).ok_or(ExrError::LimitExceeded)?);
        for px in &self.rgba_f32 {
            for (idx, &channel) in px.iter().enumerate() {
                if !channel.is_finite() {
                    return Err(ExrError::NonFiniteValue);
                }
                let mapped = if idx == 3 {
                    channel.clamp(0.0, 1.0)
                } else {
                    let v = (channel * exposure).max(0.0);
                    v / (1.0 + v)
                };
                let byte = (mapped * 255.0).round().clamp(0.0, 255.0) as u8;
                rgba8.push(byte);
            }
        }
        TextureAsset::new(self.width, self.height, rgba8).map_err(|_| ExrError::LimitExceeded)
    }
}

/// Decodes an `OpenEXR` scanline image (NONE/RLE, HALF/FLOAT, RGBA channels).
pub fn decode_exr(bytes: &[u8]) -> Result<ExrImage, ExrError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(ExrError::LimitExceeded);
    }
    let mut cursor = Cursor::new(bytes);
    let magic = cursor.read_u32_le().ok_or(ExrError::InvalidFormat)?;
    if magic != EXR_MAGIC {
        return Err(ExrError::InvalidFormat);
    }
    let version_and_flags = cursor.read_u32_le().ok_or(ExrError::InvalidFormat)?;
    let version = (version_and_flags & 0xFF) as u8;
    let flags = version_and_flags >> 8;
    if version != EXR_VERSION {
        return Err(ExrError::UnsupportedFormat);
    }
    // flags: tiled(0x200), long names(0x400), deep(0x800), multipart(0x1000)
    if (flags & 0x0000_1F00) != 0 {
        return Err(ExrError::UnsupportedFormat);
    }
    // other unknown flags: reject to be strict.
    if (flags & !0x0000_1F00) != 0 {
        return Err(ExrError::UnsupportedFormat);
    }

    let header = parse_exr_header(&mut cursor)?;
    let (min_x, min_y, max_x, max_y) = (
        header.data_window[0],
        header.data_window[1],
        header.data_window[2],
        header.data_window[3],
    );
    if min_x > max_x || min_y > max_y {
        return Err(ExrError::InvalidFormat);
    }
    let width_i64 = i64::from(max_x) - i64::from(min_x) + 1;
    let height_i64 = i64::from(max_y) - i64::from(min_y) + 1;
    if width_i64 <= 0
        || height_i64 <= 0
        || width_i64 > i64::from(u32::MAX)
        || height_i64 > i64::from(u32::MAX)
    {
        return Err(ExrError::InvalidFormat);
    }
    let width = width_i64 as u32;
    let height = height_i64 as u32;
    let pixel_count = ExrImage::validate_dimensions(width, height)?;
    let width_usize = usize::try_from(width).map_err(|_| ExrError::LimitExceeded)?;
    let height_usize = usize::try_from(height).map_err(|_| ExrError::LimitExceeded)?;
    let layout = ExrLayout {
        min_y,
        max_y,
        height,
        width_usize,
        height_usize,
        pixel_count,
    };
    let channel_map = exr_channel_map(&header.channels)?;

    let mut offsets = Vec::with_capacity(layout.height_usize);
    for _ in 0..layout.height_usize {
        let off = cursor.read_u64_le().ok_or(ExrError::InvalidFormat)?;
        offsets.push(off);
    }

    let out = decode_exr_scanlines(bytes, &offsets, &header, &channel_map, &layout)?;

    Ok(ExrImage {
        width,
        height,
        rgba_f32: out,
    })
}

struct ExrHeader {
    channels: Vec<ExrChannel>,
    compression: ExrCompression,
    data_window: [i32; 4],
    line_order: u8,
}

struct ExrLayout {
    min_y: i32,
    max_y: i32,
    height: u32,
    width_usize: usize,
    height_usize: usize,
    pixel_count: usize,
}

fn parse_exr_header(cursor: &mut Cursor<'_>) -> Result<ExrHeader, ExrError> {
    let mut channels: Option<Vec<ExrChannel>> = None;
    let mut compression: Option<ExrCompression> = None;
    let mut data_window: Option<[i32; 4]> = None;
    let mut display_window: Option<[i32; 4]> = None;
    let mut line_order: Option<u8> = None;

    loop {
        let name = cursor.read_cstring().ok_or(ExrError::InvalidFormat)?;
        if name.is_empty() {
            break;
        }
        let type_name = cursor.read_cstring().ok_or(ExrError::InvalidFormat)?;
        let size = cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?;
        if size < 0 {
            return Err(ExrError::InvalidFormat);
        }
        let size_usize = usize::try_from(size).map_err(|_| ExrError::InvalidFormat)?;
        let payload = cursor
            .read_bytes(size_usize)
            .ok_or(ExrError::InvalidFormat)?;
        match (name.as_str(), type_name.as_str()) {
            ("channels", "chlist") => {
                if channels.is_some() {
                    return Err(ExrError::InvalidFormat);
                }
                channels = Some(parse_exr_channels(payload)?);
            }
            ("compression", "compression") => {
                if compression.is_some() || payload.len() != 1 {
                    return Err(ExrError::InvalidFormat);
                }
                compression = Some(ExrCompression::from_u8(payload[0])?);
            }
            ("dataWindow", "box2i") => {
                if data_window.is_some() || payload.len() != 16 {
                    return Err(ExrError::InvalidFormat);
                }
                data_window = Some(parse_box2i(payload)?);
            }
            ("displayWindow", "box2i") => {
                if display_window.is_some() || payload.len() != 16 {
                    return Err(ExrError::InvalidFormat);
                }
                display_window = Some(parse_box2i(payload)?);
            }
            ("lineOrder", "lineOrder") => {
                if line_order.is_some() || payload.len() != 1 {
                    return Err(ExrError::InvalidFormat);
                }
                let order = payload[0];
                if order > 2 {
                    return Err(ExrError::InvalidFormat);
                }
                line_order = Some(order);
            }
            ("pixelAspectRatio" | "screenWindowWidth", "float") if payload.len() != 4 => {
                return Err(ExrError::InvalidFormat);
            }
            ("screenWindowCenter", "v2f") if payload.len() != 8 => {
                return Err(ExrError::InvalidFormat);
            }
            _ => {
                // Unknown attributes are skipped by declared size (already consumed).
            }
        }
    }

    let channels = channels.ok_or(ExrError::InvalidFormat)?;
    let compression = compression.ok_or(ExrError::InvalidFormat)?;
    let data_window = data_window.ok_or(ExrError::InvalidFormat)?;
    let _display_window = display_window.ok_or(ExrError::InvalidFormat)?;
    let line_order = line_order.ok_or(ExrError::InvalidFormat)?;
    if line_order == 2 {
        return Err(ExrError::UnsupportedFormat); // random Y
    }
    if channels.is_empty() {
        return Err(ExrError::InvalidFormat);
    }
    Ok(ExrHeader {
        channels,
        compression,
        data_window,
        line_order,
    })
}

fn exr_channel_map(channels: &[ExrChannel]) -> Result<Vec<(usize, ChannelSlot)>, ExrError> {
    let mut has_r = false;
    let mut has_g = false;
    let mut has_b = false;
    let mut channel_map: Vec<(usize, ChannelSlot)> = Vec::new();
    for (index, ch) in channels.iter().enumerate() {
        if ch.x_sampling != 1 || ch.y_sampling != 1 {
            return Err(ExrError::UnsupportedFormat);
        }
        match ch.name.as_str() {
            "R" => {
                has_r = true;
                channel_map.push((index, ChannelSlot::R));
            }
            "G" => {
                has_g = true;
                channel_map.push((index, ChannelSlot::G));
            }
            "B" => {
                has_b = true;
                channel_map.push((index, ChannelSlot::B));
            }
            "A" => {
                channel_map.push((index, ChannelSlot::A));
            }
            _ => {
                // Ignore unknown channels but decode/skip their bytes.
            }
        }
    }
    if !has_r || !has_g || !has_b {
        return Err(ExrError::InvalidFormat);
    }
    Ok(channel_map)
}

fn decode_exr_scanlines(
    bytes: &[u8],
    offsets: &[u64],
    header: &ExrHeader,
    channel_map: &[(usize, ChannelSlot)],
    layout: &ExrLayout,
) -> Result<Vec<[f32; 4]>, ExrError> {
    let mut out = vec![[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]; layout.pixel_count];
    let expected_unpacked = exr_scanline_unpacked_size(&header.channels, layout.width_usize)?;

    for (block_index, offset) in offsets.iter().enumerate() {
        let off = usize::try_from(*offset).map_err(|_| ExrError::InvalidFormat)?;
        if off >= bytes.len() {
            return Err(ExrError::InvalidFormat);
        }
        let mut block_cursor = Cursor::new(&bytes[off..]);
        let y = block_cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?;
        let packed_size = block_cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?;
        if packed_size < 0 {
            return Err(ExrError::InvalidFormat);
        }
        let packed_size_usize =
            usize::try_from(packed_size).map_err(|_| ExrError::InvalidFormat)?;
        if packed_size_usize > EXR_MAX_SCANLINE_BLOCK_BYTES {
            return Err(ExrError::LimitExceeded);
        }
        let packed = block_cursor
            .read_bytes(packed_size_usize)
            .ok_or(ExrError::InvalidFormat)?;

        let row_index = match header.line_order {
            0 => {
                let rel = i64::from(y) - i64::from(layout.min_y);
                if rel < 0 || rel >= i64::from(layout.height) {
                    return Err(ExrError::InvalidFormat);
                }
                usize::try_from(rel).map_err(|_| ExrError::InvalidFormat)?
            }
            1 => {
                let rel = i64::from(layout.max_y) - i64::from(y);
                if rel < 0 || rel >= i64::from(layout.height) {
                    return Err(ExrError::InvalidFormat);
                }
                usize::try_from(rel).map_err(|_| ExrError::InvalidFormat)?
            }
            _ => return Err(ExrError::UnsupportedFormat),
        };
        if row_index != block_index {
            return Err(ExrError::InvalidFormat);
        }

        let unpacked = match header.compression {
            ExrCompression::None => {
                if packed_size_usize != expected_unpacked {
                    return Err(ExrError::InvalidFormat);
                }
                packed.to_vec()
            }
            ExrCompression::Rle => {
                if packed_size_usize == expected_unpacked {
                    packed.to_vec()
                } else {
                    exr_rle_decompress(packed, expected_unpacked)?
                }
            }
        };
        if unpacked.len() != expected_unpacked {
            return Err(ExrError::InvalidFormat);
        }

        let mut channel_cursor = Cursor::new(&unpacked);
        for (ch_index, ch) in header.channels.iter().enumerate() {
            let sample_bytes = ch.pixel_type.byte_size();
            let row_bytes = layout
                .width_usize
                .checked_mul(sample_bytes)
                .ok_or(ExrError::LimitExceeded)?;
            let row_data = channel_cursor
                .read_bytes(row_bytes)
                .ok_or(ExrError::InvalidFormat)?;
            let slot = channel_map
                .iter()
                .find(|(idx, _)| *idx == ch_index)
                .map(|(_, s)| *s);
            let Some(slot) = slot else {
                continue;
            };
            decode_exr_channel_row(
                row_data,
                layout.width_usize,
                ch.pixel_type,
                slot,
                row_index,
                &mut out,
            )?;
        }
        if channel_cursor.remaining() != 0 {
            return Err(ExrError::InvalidFormat);
        }
    }

    Ok(out)
}

/// Encodes an RGBA f32 image as `OpenEXR` scanline (default: HALF, NONE).
pub fn encode_exr(image: &ExrImage) -> Result<Vec<u8>, ExrError> {
    encode_exr_with_options(image, ExrEncodeOptions::default())
}

/// Encodes an RGBA f32 image as `OpenEXR` scanline with options.
pub fn encode_exr_with_options(
    image: &ExrImage,
    options: ExrEncodeOptions,
) -> Result<Vec<u8>, ExrError> {
    let pixels = ExrImage::validate_dimensions(image.width, image.height)?;
    if image.rgba_f32.len() != pixels {
        return Err(ExrError::InvalidFormat);
    }
    for px in &image.rgba_f32 {
        for &v in px {
            if !v.is_finite() {
                return Err(ExrError::NonFiniteValue);
            }
        }
    }

    let width = image.width;
    let height = image.height;
    let width_usize = usize::try_from(width).map_err(|_| ExrError::LimitExceeded)?;
    let height_usize = usize::try_from(height).map_err(|_| ExrError::LimitExceeded)?;

    let mut out = build_exr_header(width, height, options);
    let offset_table_pos = out.len();
    out.resize(out.len() + height_usize * 8, 0);

    let mut offsets = Vec::with_capacity(height_usize);
    let sample_bytes = options.pixel_type.byte_size();
    let row_bytes = width_usize
        .checked_mul(sample_bytes)
        .ok_or(ExrError::LimitExceeded)?;
    let unpacked_size = row_bytes.checked_mul(4).ok_or(ExrError::LimitExceeded)?;
    if unpacked_size > EXR_MAX_SCANLINE_BLOCK_BYTES {
        return Err(ExrError::LimitExceeded);
    }

    for y in 0..height_usize {
        let offset = out.len() as u64;
        offsets.push(offset);
        let mut unpacked = Vec::with_capacity(unpacked_size);
        // channel order: A, B, G, R
        for channel_slot in [3_usize, 2, 1, 0] {
            for x in 0..width_usize {
                let px = image.rgba_f32[y * width_usize + x][channel_slot];
                match options.pixel_type {
                    ExrPixelType::Half => {
                        let half = f32_to_f16(px)?;
                        unpacked.extend_from_slice(&half.to_le_bytes());
                    }
                    ExrPixelType::Float => {
                        unpacked.extend_from_slice(&px.to_le_bytes());
                    }
                }
            }
        }
        debug_assert_eq!(unpacked.len(), unpacked_size);
        let packed = match options.compression {
            ExrCompression::None => unpacked,
            ExrCompression::Rle => {
                let compressed = exr_rle_compress(&unpacked);
                if compressed.len() < unpacked.len() {
                    compressed
                } else {
                    unpacked
                }
            }
        };
        let y_i32 = i32::try_from(y).map_err(|_| ExrError::LimitExceeded)?;
        out.extend_from_slice(&y_i32.to_le_bytes());
        let packed_len_i32 = i32::try_from(packed.len()).map_err(|_| ExrError::LimitExceeded)?;
        out.extend_from_slice(&packed_len_i32.to_le_bytes());
        out.extend_from_slice(&packed);
    }

    for (i, off) in offsets.iter().enumerate() {
        let pos = offset_table_pos + i * 8;
        out[pos..pos + 8].copy_from_slice(&off.to_le_bytes());
    }

    Ok(out)
}

fn build_exr_header(width: u32, height: u32, options: ExrEncodeOptions) -> Vec<u8> {
    // Channels in alphabetical order as required by `OpenEXR`: A, B, G, R.
    let channels = [
        ("A", options.pixel_type),
        ("B", options.pixel_type),
        ("G", options.pixel_type),
        ("R", options.pixel_type),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(&EXR_MAGIC.to_le_bytes());
    let version_and_flags: u32 = u32::from(EXR_VERSION);
    out.extend_from_slice(&version_and_flags.to_le_bytes());

    let mut chlist = Vec::new();
    for (name, pixel_type) in channels {
        chlist.extend_from_slice(name.as_bytes());
        chlist.push(0);
        chlist.extend_from_slice(&pixel_type.as_i32().to_le_bytes());
        chlist.push(0); // pLinear
        chlist.extend_from_slice(&[0, 0, 0]); // reserved
        chlist.extend_from_slice(&1_i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1_i32.to_le_bytes()); // ySampling
    }
    chlist.push(0);
    push_exr_attribute(&mut out, "channels", "chlist", &chlist);
    push_exr_attribute(
        &mut out,
        "compression",
        "compression",
        &[options.compression.as_u8()],
    );

    let data_window = [0_i32, 0_i32, width as i32 - 1, height as i32 - 1];
    let mut box_bytes = Vec::with_capacity(16);
    for v in data_window {
        box_bytes.extend_from_slice(&v.to_le_bytes());
    }
    push_exr_attribute(&mut out, "dataWindow", "box2i", &box_bytes);
    push_exr_attribute(&mut out, "displayWindow", "box2i", &box_bytes);
    push_exr_attribute(&mut out, "lineOrder", "lineOrder", &[0_u8]); // increasing Y
    push_exr_attribute(
        &mut out,
        "pixelAspectRatio",
        "float",
        &1.0_f32.to_le_bytes(),
    );
    let mut center = Vec::with_capacity(8);
    center.extend_from_slice(&0.0_f32.to_le_bytes());
    center.extend_from_slice(&0.0_f32.to_le_bytes());
    push_exr_attribute(&mut out, "screenWindowCenter", "v2f", &center);
    push_exr_attribute(
        &mut out,
        "screenWindowWidth",
        "float",
        &1.0_f32.to_le_bytes(),
    );
    out.push(0); // end of header
    out
}

/// Loads an `OpenEXR` image from a file.
pub fn load_exr(path: impl AsRef<Path>) -> Result<ExrImage, ExrError> {
    let path = path.as_ref();
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_INPUT_BYTES as u64 {
        return Err(ExrError::LimitExceeded);
    }
    let bytes = fs::read(path)?;
    decode_exr(&bytes)
}

/// Saves an `OpenEXR` image to a file.
pub fn save_exr(path: impl AsRef<Path>, image: &ExrImage) -> Result<(), ExrError> {
    let bytes = encode_exr(image)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Decodes an `OpenEXR` file into an LDR RGBA8 texture using exposure/tone mapping.
pub fn decode_exr_to_rgba8(bytes: &[u8], exposure: f32) -> Result<TextureAsset, ExrError> {
    let image = decode_exr(bytes)?;
    image.to_ldr_texture(exposure)
}

#[derive(Debug, Clone)]
struct ExrChannel {
    name: String,
    pixel_type: ExrPixelType,
    x_sampling: i32,
    y_sampling: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelSlot {
    R,
    G,
    B,
    A,
}

#[derive(Debug, Clone)]
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u32_le(&mut self) -> Option<u32> {
        let b = self.read_bytes(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32_le(&mut self) -> Option<i32> {
        let b = self.read_bytes(4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Option<u64> {
        let b = self.read_bytes(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_cstring(&mut self) -> Option<String> {
        let rel = self.bytes.get(self.pos..)?.iter().position(|&b| b == 0)?;
        let s = self.bytes.get(self.pos..self.pos + rel)?;
        let text = std::str::from_utf8(s).ok()?.to_owned();
        self.pos += rel + 1;
        Some(text)
    }
}

fn parse_box2i(payload: &[u8]) -> Result<[i32; 4], ExrError> {
    if payload.len() != 16 {
        return Err(ExrError::InvalidFormat);
    }
    Ok([
        i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]),
        i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]),
        i32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]),
        i32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]),
    ])
}

fn parse_exr_channels(payload: &[u8]) -> Result<Vec<ExrChannel>, ExrError> {
    let mut cursor = Cursor::new(payload);
    let mut out = Vec::new();
    loop {
        let name = cursor.read_cstring().ok_or(ExrError::InvalidFormat)?;
        if name.is_empty() {
            break;
        }
        if name.len() > 255 {
            return Err(ExrError::InvalidFormat);
        }
        let pixel_type =
            ExrPixelType::from_i32(cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?)?;
        let _p_linear = cursor.read_bytes(1).ok_or(ExrError::InvalidFormat)?[0];
        let _reserved = cursor.read_bytes(3).ok_or(ExrError::InvalidFormat)?;
        let x_sampling = cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?;
        let y_sampling = cursor.read_i32_le().ok_or(ExrError::InvalidFormat)?;
        if x_sampling <= 0 || y_sampling <= 0 {
            return Err(ExrError::InvalidFormat);
        }
        if out.iter().any(|c: &ExrChannel| c.name == name) {
            return Err(ExrError::InvalidFormat);
        }
        out.push(ExrChannel {
            name,
            pixel_type,
            x_sampling,
            y_sampling,
        });
        if out.len() > 64 {
            return Err(ExrError::UnsupportedFormat);
        }
    }
    if cursor.remaining() != 0 {
        return Err(ExrError::InvalidFormat);
    }
    for pair in out.windows(2) {
        if pair[0].name.as_bytes() > pair[1].name.as_bytes() {
            return Err(ExrError::InvalidFormat);
        }
    }
    Ok(out)
}

fn exr_scanline_unpacked_size(channels: &[ExrChannel], width: usize) -> Result<usize, ExrError> {
    let mut total: usize = 0;
    for ch in channels {
        let row = width
            .checked_mul(ch.pixel_type.byte_size())
            .ok_or(ExrError::LimitExceeded)?;
        total = total.checked_add(row).ok_or(ExrError::LimitExceeded)?;
    }
    if total > EXR_MAX_SCANLINE_BLOCK_BYTES {
        return Err(ExrError::LimitExceeded);
    }
    Ok(total)
}

fn decode_exr_channel_row(
    row_data: &[u8],
    width: usize,
    pixel_type: ExrPixelType,
    slot: ChannelSlot,
    row_index: usize,
    out: &mut [[f32; 4]],
) -> Result<(), ExrError> {
    match pixel_type {
        ExrPixelType::Half => {
            if row_data.len() != width * 2 {
                return Err(ExrError::InvalidFormat);
            }
            for x in 0..width {
                let half = u16::from_le_bytes([row_data[x * 2], row_data[x * 2 + 1]]);
                let value = f16_to_f32(half);
                if !value.is_finite() {
                    return Err(ExrError::NonFiniteValue);
                }
                let idx = row_index * width + x;
                let px = out.get_mut(idx).ok_or(ExrError::InvalidFormat)?;
                match slot {
                    ChannelSlot::R => px[0] = value,
                    ChannelSlot::G => px[1] = value,
                    ChannelSlot::B => px[2] = value,
                    ChannelSlot::A => px[3] = value,
                }
            }
        }
        ExrPixelType::Float => {
            if row_data.len() != width * 4 {
                return Err(ExrError::InvalidFormat);
            }
            for x in 0..width {
                let o = x * 4;
                let value = f32::from_le_bytes([
                    row_data[o],
                    row_data[o + 1],
                    row_data[o + 2],
                    row_data[o + 3],
                ]);
                if !value.is_finite() {
                    return Err(ExrError::NonFiniteValue);
                }
                let idx = row_index * width + x;
                let px = out.get_mut(idx).ok_or(ExrError::InvalidFormat)?;
                match slot {
                    ChannelSlot::R => px[0] = value,
                    ChannelSlot::G => px[1] = value,
                    ChannelSlot::B => px[2] = value,
                    ChannelSlot::A => px[3] = value,
                }
            }
        }
    }
    Ok(())
}

fn push_exr_attribute(out: &mut Vec<u8>, name: &str, type_name: &str, payload: &[u8]) {
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.extend_from_slice(type_name.as_bytes());
    out.push(0);
    let size = i32::try_from(payload.len()).unwrap_or(i32::MAX);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(payload);
}

fn exr_rle_compress(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    // Predictor: p[0] = x[0], p[i] = x[i] - x[i-1] + 128 (mod 256)
    let mut predicted = Vec::with_capacity(input.len());
    predicted.push(input[0]);
    let mut prev = i32::from(input[0]);
    for &b in input.iter().skip(1) {
        let cur = i32::from(b);
        let d = cur - prev + 128;
        predicted.push((d & 0xFF) as u8);
        prev = cur;
    }
    // Reorder: bytes at even indices first, then odd indices.
    let mut reordered = vec![0_u8; predicted.len()];
    let half = (predicted.len() + 1) / 2;
    let mut even = 0_usize;
    let mut odd = half;
    for (i, &b) in predicted.iter().enumerate() {
        if i % 2 == 0 {
            reordered[even] = b;
            even += 1;
        } else {
            reordered[odd] = b;
            odd += 1;
        }
    }
    // RLE encode (OpenEXR-style): -127..-1 => run of next byte (1-count) times, 0..127 => copy count+1 literals.
    let mut out = Vec::with_capacity(reordered.len());
    let mut i = 0_usize;
    while i < reordered.len() {
        let run_value = reordered[i];
        let mut run_len = 1_usize;
        while i + run_len < reordered.len() && reordered[i + run_len] == run_value && run_len < 128
        {
            run_len += 1;
        }
        if run_len >= 3 {
            let count = (1_i16 - run_len as i16) as i8 as u8;
            out.push(count);
            out.push(run_value);
            i += run_len;
            continue;
        }
        let mut lit_len = 1_usize;
        while i + lit_len < reordered.len() && lit_len < 128 {
            let v = reordered[i + lit_len];
            let mut next_run = 1_usize;
            while i + lit_len + next_run < reordered.len()
                && reordered[i + lit_len + next_run] == v
                && next_run < 3
            {
                next_run += 1;
            }
            if next_run >= 3 {
                break;
            }
            lit_len += 1;
        }
        out.push((lit_len - 1) as u8);
        out.extend_from_slice(&reordered[i..i + lit_len]);
        i += lit_len;
    }
    out
}

fn exr_rle_decompress(input: &[u8], expected_size: usize) -> Result<Vec<u8>, ExrError> {
    if expected_size > EXR_MAX_SCANLINE_BLOCK_BYTES {
        return Err(ExrError::LimitExceeded);
    }
    let mut reordered = Vec::with_capacity(expected_size);
    let mut i = 0_usize;
    while i < input.len() {
        let count = i32::from(input[i] as i8);
        i += 1;
        if count < 0 {
            let run_len = (1 - count) as usize;
            if i >= input.len() {
                return Err(ExrError::InvalidFormat);
            }
            let value = input[i];
            i += 1;
            if reordered
                .len()
                .checked_add(run_len)
                .ok_or(ExrError::LimitExceeded)?
                > expected_size
            {
                return Err(ExrError::InvalidFormat);
            }
            reordered.extend(std::iter::repeat(value).take(run_len));
        } else {
            let lit_len = (count as usize) + 1;
            if i.checked_add(lit_len).ok_or(ExrError::InvalidFormat)? > input.len() {
                return Err(ExrError::InvalidFormat);
            }
            if reordered
                .len()
                .checked_add(lit_len)
                .ok_or(ExrError::LimitExceeded)?
                > expected_size
            {
                return Err(ExrError::InvalidFormat);
            }
            reordered.extend_from_slice(&input[i..i + lit_len]);
            i += lit_len;
        }
    }
    if reordered.len() != expected_size {
        return Err(ExrError::InvalidFormat);
    }
    // Reorder inverse: first half = even indices, second half = odd indices.
    let mut predicted = vec![0_u8; expected_size];
    let half = (expected_size + 1) / 2;
    let (even_part, odd_part) = reordered.split_at(half);
    let mut ei = 0_usize;
    let mut oi = 0_usize;
    for idx in 0..expected_size {
        if idx % 2 == 0 {
            predicted[idx] = *even_part.get(ei).ok_or(ExrError::InvalidFormat)?;
            ei += 1;
        } else {
            predicted[idx] = *odd_part.get(oi).ok_or(ExrError::InvalidFormat)?;
            oi += 1;
        }
    }
    // Predictor inverse: x[0]=p[0], x[i] = p[i] + x[i-1] - 128 (mod 256)
    let mut out = Vec::with_capacity(expected_size);
    if expected_size == 0 {
        return Ok(out);
    }
    let mut prev = i32::from(predicted[0]);
    out.push(predicted[0]);
    for &b in predicted.iter().skip(1) {
        let cur = (i32::from(b) + prev - 128) & 0xFF;
        out.push(cur as u8);
        prev = cur;
    }
    Ok(out)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits: u32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp32 = ((e + 127) as u32) & 0xFF;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        let mant32 = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x4000_0000
        };
        (sign << 31) | (0xFF << 23) | mant32
    } else {
        let exp32 = exp as i32 - 15 + 127;
        (sign << 31) | (((exp32 as u32) & 0xFF) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn f32_to_f16(value: f32) -> Result<u16, ExrError> {
    if !value.is_finite() {
        return Err(ExrError::NonFiniteValue);
    }
    let bits = value.to_bits();
    let sign = ((bits >> 31) & 0x1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    if exp == 0 {
        // f32 zero/subnormal -> f16 zero (flush-to-zero for simplicity).
        return Ok(sign << 15);
    }

    let unbiased = exp - 127;
    if unbiased < -24 {
        return Ok(sign << 15);
    }
    if unbiased < -14 {
        // f16 subnormal
        let shift = (-14 - unbiased) as u32;
        let mant_full = mant | 0x80_0000;
        let total_shift = 13 + shift;
        let half_mant = mant_full >> total_shift;
        let round_bit = (mant_full >> (total_shift - 1)) & 1;
        let rest_mask = (1_u32 << (total_shift - 1)) - 1;
        let rest = mant_full & rest_mask;
        let mut m = half_mant as u16;
        if round_bit == 1 && (rest != 0 || (m & 1) == 1) {
            m += 1;
        }
        if m >= 0x0400 {
            return Ok((sign << 15) | (1 << 10));
        }
        return Ok((sign << 15) | m);
    }

    if unbiased > 15 {
        // Overflow: clamp to max finite half (65504). This keeps EXR finite and
        // avoids emitting Inf which the decoder rejects as NonFiniteValue.
        return Ok((sign << 15) | (0x1E << 10) | 0x03FF);
    }

    let half_exp = ((unbiased + 15) as u16) & 0x1F;
    let half_mant = mant >> 13;
    let round_bit = (mant >> 12) & 1;
    let rest = mant & 0x0FFF;
    let mut m = half_mant as u16;
    let mut e = half_exp;
    if round_bit == 1 && (rest != 0 || (m & 1) == 1) {
        m += 1;
        if m == 0x0400 {
            m = 0;
            e += 1;
            if e >= 31 {
                return Ok((sign << 15) | (0x1E << 10) | 0x03FF);
            }
        }
    }
    Ok((sign << 15) | (e << 10) | (m & 0x03FF))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::AssetManager;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(65_535).collect()
        };
        for (index, chunk) in chunks.iter().enumerate() {
            let last = index + 1 == chunks.len();
            out.push(u8::from(last));
            let length = u16::try_from(chunk.len()).expect("chunk fits stored block");
            out.extend_from_slice(&length.to_le_bytes());
            out.extend_from_slice(&(!length).to_le_bytes());
            out.extend_from_slice(chunk);
        }
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(&kind);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn build_png(
        width: u32,
        height: u32,
        color_type: u8,
        bit_depth: u8,
        interlace: u8,
        palette: Option<&[u8]>,
        transparency: Option<&[u8]>,
        raw: &[u8],
    ) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, interlace]);
        png_chunk(&mut out, *b"IHDR", &ihdr);
        if let Some(palette) = palette {
            png_chunk(&mut out, *b"PLTE", palette);
        }
        if let Some(transparency) = transparency {
            png_chunk(&mut out, *b"tRNS", transparency);
        }
        png_chunk(&mut out, *b"IDAT", &zlib_stored(raw));
        png_chunk(&mut out, *b"IEND", &[]);
        out
    }

    #[test]
    fn decodes_rgba_png_with_sub_filter() {
        let raw = vec![
            0, 10, 20, 30, 255, 15, 25, 35, 255, // filter None
            1, 10, 20, 30, 255, 5, 5, 5, 0, // filter Sub
        ];
        let bytes = build_png(2, 2, 6, 8, 0, None, None, &raw);
        let texture = decode_png(&bytes).unwrap();
        assert_eq!((texture.width, texture.height), (2, 2));
        assert_eq!(
            texture.rgba8,
            vec![10, 20, 30, 255, 15, 25, 35, 255, 10, 20, 30, 255, 15, 25, 35, 255]
        );
    }

    #[test]
    fn decodes_indexed_png_with_palette_and_alpha() {
        let raw = vec![0, 0, 1]; // one scanline, two palette indices
        let bytes = build_png(
            2,
            1,
            3,
            8,
            0,
            Some(&[255, 0, 0, 0, 255, 0]),
            Some(&[128]),
            &raw,
        );
        let texture = decode_png(&bytes).unwrap();
        assert_eq!(texture.rgba8, vec![255, 0, 0, 128, 0, 255, 0, 255]);
    }

    #[test]
    fn decodes_low_bit_depth_palette_and_grayscale_png() {
        let indexed = build_png(
            3,
            1,
            3,
            4,
            0,
            Some(&[255, 0, 0, 0, 255, 0, 0, 0, 255]),
            Some(&[128]),
            &[0, 0x12, 0x00],
        );
        assert_eq!(
            decode_png(&indexed).unwrap().rgba8,
            vec![0, 255, 0, 255, 0, 0, 255, 255, 255, 0, 0, 128]
        );
        let gray1 = build_png(4, 1, 0, 1, 0, None, None, &[0, 0xa0]);
        assert_eq!(
            decode_png(&gray1).unwrap().rgba8,
            vec![255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255]
        );
        let gray2 = build_png(2, 1, 0, 2, 0, None, None, &[0, 0x70]);
        assert_eq!(
            decode_png(&gray2).unwrap().rgba8,
            vec![85, 85, 85, 255, 255, 255, 255, 255]
        );
    }

    #[test]
    fn decodes_grayscale_alpha_and_rgb_png() {
        let gray = build_png(2, 1, 4, 8, 0, None, None, &[0, 10, 200, 20, 50]);
        assert_eq!(
            decode_png(&gray).unwrap().rgba8,
            vec![10, 10, 10, 200, 20, 20, 20, 50]
        );
        let rgb = build_png(1, 1, 2, 8, 0, None, None, &[0, 1, 2, 3]);
        assert_eq!(decode_png(&rgb).unwrap().rgba8, vec![1, 2, 3, 255]);
    }

    struct BitWriter {
        bytes: Vec<u8>,
        current: u8,
        count: u8,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                current: 0,
                count: 0,
            }
        }
        fn bit(&mut self, value: bool) {
            if value {
                self.current |= 1 << self.count;
            }
            self.count += 1;
            if self.count == 8 {
                self.bytes.push(self.current);
                self.current = 0;
                self.count = 0;
            }
        }
        fn code(&mut self, value: u32, bits: u32) {
            for shift in (0..bits).rev() {
                self.bit((value >> shift) & 1 == 1);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.count > 0 {
                self.bytes.push(self.current);
            }
            self.bytes
        }
    }

    #[test]
    fn decodes_png_with_fixed_huffman_deflate() {
        // Raw scanline: filter 0, RGBA pixel (1,2,3,4) -> 5 literal bytes.
        let mut writer = BitWriter::new();
        writer.bit(true); // BFINAL
        writer.bit(true); // BTYPE fixed (LSB-first: 01)
        writer.bit(false);
        for symbol in [0_u32, 1, 2, 3, 4, 256] {
            if symbol <= 143 {
                writer.code(0x30 + symbol, 8);
            } else {
                writer.code(symbol - 256, 7);
            }
        }
        let deflate = writer.finish();
        let raw = [0_u8, 1, 2, 3, 4];
        let mut zlib = vec![0x78, 0x01];
        zlib.extend_from_slice(&deflate);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png_chunk(&mut png, *b"IHDR", &ihdr);
        png_chunk(&mut png, *b"IDAT", &zlib);
        png_chunk(&mut png, *b"IEND", &[]);
        let texture = decode_png(&png).unwrap();
        assert_eq!(texture.rgba8, vec![1, 2, 3, 4]);
    }

    #[test]
    fn decodes_png_with_dynamic_huffman_deflate() {
        // zlib stream generated by Python zlib level 9 for a 4x4 filter-0 RGBA ramp:
        // pixel(x, y) = (x*17, y*53, (x+y)*29, 255). It uses a dynamic Huffman block.
        const IDAT: [u8; 67] = [
            0x78, 0xda, 0x0d, 0xc8, 0x31, 0x15, 0x00, 0x31, 0x08, 0x44, 0xc1, 0xb5, 0x80, 0x80,
            0x34, 0x58, 0xe0, 0xd1, 0xc4, 0x08, 0x1e, 0xa8, 0x63, 0x24, 0x0a, 0x70, 0x70, 0x16,
            0xff, 0x65, 0xca, 0x91, 0x24, 0x4c, 0x0b, 0xd7, 0x26, 0x54, 0x48, 0xb9, 0xb0, 0xdc,
            0x78, 0x16, 0x91, 0xe7, 0x45, 0x6f, 0xac, 0x0b, 0xef, 0x43, 0xf4, 0x7d, 0x31, 0x85,
            0xcd, 0xc1, 0xe7, 0x12, 0xf3, 0xf1, 0x03, 0x25, 0x49, 0x1b, 0xf1,
        ];
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&4_u32.to_be_bytes());
        ihdr.extend_from_slice(&4_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png_chunk(&mut png, *b"IHDR", &ihdr);
        png_chunk(&mut png, *b"IDAT", &IDAT);
        png_chunk(&mut png, *b"IEND", &[]);
        let texture = decode_png(&png).unwrap();
        let mut expected = Vec::new();
        for y in 0..4_u32 {
            for x in 0..4_u32 {
                expected.extend_from_slice(&[
                    (x * 17) as u8,
                    (y * 53) as u8,
                    ((x + y) * 29) as u8,
                    255,
                ]);
            }
        }
        assert_eq!((texture.width, texture.height), (4, 4));
        assert_eq!(texture.rgba8, expected);
    }

    #[test]
    fn rejects_corrupt_or_unsupported_png() {
        let bytes = build_png(1, 1, 6, 8, 0, None, None, &[0, 1, 2, 3, 4]);
        let mut corrupt = bytes.clone();
        // Flip a byte inside the IDAT payload; CRC must fail.
        corrupt[40] ^= 0xff;
        assert!(matches!(
            decode_png(&corrupt),
            Err(ImageError::InvalidFormat)
        ));
        let sixteen_bit = build_png(1, 1, 6, 16, 0, None, None, &[0, 1, 2, 3, 4]);
        assert!(matches!(
            decode_png(&sixteen_bit),
            Err(ImageError::UnsupportedFormat)
        ));
        let interlaced = build_png(1, 1, 6, 8, 1, None, None, &[0, 1, 2, 3, 4]);
        assert!(matches!(
            decode_png(&interlaced),
            Err(ImageError::UnsupportedFormat)
        ));
        let mut bad_zlib = bytes.clone();
        // Corrupt the zlib CMF byte in IDAT and repair its chunk CRC so zlib validation
        // rejects the stream rather than the chunk check.
        let idat_data_start = 8 + 25 + 8; // signature + IHDR chunk + IDAT length/type
        bad_zlib[idat_data_start] = 0x00;
        let idat_type_start = idat_data_start - 4;
        let (idat_len_start, _) = (idat_type_start - 4, idat_type_start);
        let idat_len = u32::from_be_bytes(
            bad_zlib[idat_len_start..idat_len_start + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let data_end = idat_type_start + 4 + idat_len;
        let repaired = crc32(&bad_zlib[idat_type_start..data_end]);
        bad_zlib[data_end..data_end + 4].copy_from_slice(&repaired.to_be_bytes());
        assert!(matches!(
            decode_png(&bad_zlib),
            Err(ImageError::UnsupportedFormat | ImageError::InvalidFormat)
        ));
    }

    fn build_bmp24(
        width: i32,
        height: i32,
        top_down: bool,
        rows_top_first: &[&[[u8; 3]]],
    ) -> Vec<u8> {
        let width_usize = width.unsigned_abs() as usize;
        let height_usize = height.unsigned_abs() as usize;
        let row_bytes = width_usize * 3;
        let stride = (row_bytes + 3) & !3;
        let pixel_offset = 54_usize;
        let image_size = stride * height_usize;
        let mut out = vec![0_u8; pixel_offset + image_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&((pixel_offset + image_size) as u32).to_le_bytes());
        out[10..14].copy_from_slice(&(pixel_offset as u32).to_le_bytes());
        out[14..18].copy_from_slice(&40_u32.to_le_bytes());
        out[18..22].copy_from_slice(&width.to_le_bytes());
        out[22..26].copy_from_slice(&height.to_le_bytes());
        out[26..28].copy_from_slice(&1_u16.to_le_bytes());
        out[28..30].copy_from_slice(&24_u16.to_le_bytes());
        out[34..38].copy_from_slice(&(image_size as u32).to_le_bytes());
        for (row_index, row) in rows_top_first.iter().enumerate() {
            let source_y = if top_down {
                row_index
            } else {
                height_usize - 1 - row_index
            };
            let start = pixel_offset + source_y * stride;
            for (x, pixel) in row.iter().enumerate() {
                out[start + x * 3] = pixel[2];
                out[start + x * 3 + 1] = pixel[1];
                out[start + x * 3 + 2] = pixel[0];
            }
        }
        out
    }

    #[test]
    fn decodes_bmp_bottom_up_with_row_padding_and_top_down() {
        let rows: [&[[u8; 3]]; 2] = [&[[255, 0, 0], [0, 255, 0]], &[[0, 0, 255], [255, 255, 255]]];
        let bottom_up = build_bmp24(2, 2, false, &rows);
        let expected = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        assert_eq!(decode_bmp(&bottom_up).unwrap().rgba8, expected);
        let top_down = build_bmp24(2, -2, true, &rows);
        assert_eq!(decode_bmp(&top_down).unwrap().rgba8, expected);
        let odd = build_bmp24(1, 1, true, &[&[[10, 20, 30]]]);
        assert_eq!(decode_bmp(&odd).unwrap().rgba8, vec![10, 20, 30, 255]);
        assert!(matches!(decode_bmp(b"BM"), Err(ImageError::InvalidFormat)));
    }

    fn build_tga(
        width: u16,
        height: u16,
        image_type: u8,
        depth: u8,
        descriptor: u8,
        data: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0_u8; 18];
        out[2] = image_type;
        out[12..14].copy_from_slice(&width.to_le_bytes());
        out[14..16].copy_from_slice(&height.to_le_bytes());
        out[16] = depth;
        out[17] = descriptor;
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn decodes_uncompressed_and_rle_tga_with_origins() {
        let pixels = [
            0, 0, 255, // BGR -> red
            255, 0, 0, // BGR -> blue
            0, 255, 0, // BGR -> green
            255, 255, 255, // BGR -> white
        ];
        let tga = build_tga(2, 2, 2, 24, 0x20, &pixels);
        assert_eq!(
            decode_tga(&tga).unwrap().rgba8,
            vec![255, 0, 0, 255, 0, 0, 255, 255, 0, 255, 0, 255, 255, 255, 255, 255]
        );
        let bottom_left = build_tga(2, 2, 2, 24, 0x00, &pixels);
        assert_eq!(
            decode_tga(&bottom_left).unwrap().rgba8,
            vec![0, 255, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 0, 255, 255]
        );
        // RLE packet: two identical BGRA pixels (0x81 = run of 2).
        let rle = build_tga(2, 1, 10, 32, 0x20, &[0x81, 10, 20, 30, 40]);
        assert_eq!(
            decode_tga(&rle).unwrap().rgba8,
            vec![30, 20, 10, 40, 30, 20, 10, 40]
        );
        assert!(matches!(
            decode_tga(&build_tga(2, 1, 10, 32, 0x20, &[0x82, 1, 2, 3, 4])),
            Err(ImageError::InvalidFormat)
        ));
    }

    #[test]
    fn png_encoder_round_trips_rgba_and_multiple_stored_blocks() {
        let texture = TextureAsset::new(
            2,
            2,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        )
        .unwrap();
        let encoded = encode_png(&texture).unwrap();
        assert!(encoded.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(decode_png(&encoded).unwrap(), texture);

        let width = 200_u32;
        let height = 100_u32;
        let pixels: Vec<u8> = (0..width * height * 4)
            .map(|index| (index % 251) as u8)
            .collect();
        let large = TextureAsset::new(width, height, pixels).unwrap();
        let encoded = encode_png(&large).unwrap();
        assert_eq!(decode_png(&encoded).unwrap(), large);
    }

    #[test]
    fn image_detection_loading_and_asset_manager_integration() {
        let png = build_png(1, 1, 6, 8, 0, None, None, &[0, 9, 8, 7, 6]);
        assert_eq!(decode_image(&png).unwrap().rgba8, vec![9, 8, 7, 6]);
        let bmp = build_bmp24(1, 1, true, &[&[[1, 2, 3]]]);
        assert_eq!(decode_image(&bmp).unwrap().rgba8, vec![1, 2, 3, 255]);
        assert!(matches!(
            decode_image(b"not an image"),
            Err(ImageError::UnsupportedFormat)
        ));

        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "threetone-image-test-{}-{id}.png",
            std::process::id()
        ));
        fs::write(&path, png).unwrap();
        assert_eq!(load_image(&path).unwrap().rgba8, vec![9, 8, 7, 6]);
        let manager = AssetManager::new();
        let first = manager.load_texture_image(&path).unwrap();
        let second = manager.load_texture_image(&path).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(first.rgba8, vec![9, 8, 7, 6]);
        let _ = fs::remove_file(&path);
        assert!(matches!(
            manager.load_texture_image(&path),
            Err(crate::assets::AssetError::Io(_) | crate::assets::AssetError::Image(_))
        ));
    }

    #[test]
    fn decodes_png_low_bitdepth_and_palette_cases() {
        // 1-bit grayscale: pixels 1,0 => white,black
        let gray1 = build_png(2, 1, 0, 1, 0, None, None, &[0, 0b1000_0000]);
        assert_eq!(
            decode_png(&gray1).unwrap().rgba8,
            vec![255, 255, 255, 255, 0, 0, 0, 255]
        );

        // 2-bit grayscale: values 0,1,2,3
        let gray2 = build_png(4, 1, 0, 2, 0, None, None, &[0, 0b00_01_10_11]);
        assert_eq!(
            decode_png(&gray2).unwrap().rgba8,
            vec![0, 0, 0, 255, 85, 85, 85, 255, 170, 170, 170, 255, 255, 255, 255, 255]
        );

        // 4-bit indexed palette with tRNS
        let palette = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let indexed4 = build_png(2, 1, 3, 4, 0, Some(&palette), Some(&[128, 255]), &[0, 0x01]);
        assert_eq!(
            decode_png(&indexed4).unwrap().rgba8,
            vec![255, 0, 0, 128, 0, 255, 0, 255]
        );
    }

    #[test]
    fn rejects_truncated_corrupted_and_invalid_png_inputs() {
        let png = build_png(1, 1, 6, 8, 0, None, None, &[1, 2, 3, 4]);
        // truncated
        assert!(matches!(
            decode_png(&png[..png.len() - 2]),
            Err(ImageError::InvalidFormat)
        ));
        // bad CRC
        let mut bad_crc = png.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert!(matches!(
            decode_png(&bad_crc),
            Err(ImageError::InvalidFormat)
        ));
        // missing IEND
        let mut no_iend = Vec::new();
        no_iend.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png_chunk(
            &mut no_iend,
            *b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0],
        );
        let idat = zlib_stored(&[0, 1, 2, 3, 4]);
        png_chunk(&mut no_iend, *b"IDAT", &idat);
        assert!(matches!(
            decode_png(&no_iend),
            Err(ImageError::InvalidFormat)
        ));

        // indexed with out-of-range palette index
        let palette = vec![0, 0, 0];
        let bad_index = build_png(1, 1, 3, 8, 0, Some(&palette), None, &[1]);
        assert!(matches!(
            decode_png(&bad_index),
            Err(ImageError::InvalidFormat)
        ));

        // invalid tRNS length for RGB
        let mut bad_trns = Vec::new();
        bad_trns.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png_chunk(
            &mut bad_trns,
            *b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0],
        );
        png_chunk(&mut bad_trns, *b"tRNS", &[0, 0]);
        png_chunk(&mut bad_trns, *b"IDAT", &zlib_stored(&[0, 1, 2, 3]));
        png_chunk(&mut bad_trns, *b"IEND", &[]);
        assert!(matches!(
            decode_png(&bad_trns),
            Err(ImageError::InvalidFormat)
        ));
    }

    #[test]
    fn enforces_png_bmp_tga_boundaries_and_invalid_inputs() {
        // zero dimension
        let zero = build_png(0, 1, 6, 8, 0, None, None, &[]);
        assert!(matches!(decode_png(&zero), Err(ImageError::InvalidFormat)));

        // oversize dimension
        let over = build_png(MAX_IMAGE_DIMENSION + 1, 1, 6, 8, 0, None, None, &[]);
        assert!(matches!(decode_png(&over), Err(ImageError::LimitExceeded)));

        // corrupted BMP
        let mut bmp = build_bmp24(1, 1, true, &[&[[1, 2, 3]]]);
        bmp[0] = b'X';
        assert!(matches!(decode_bmp(&bmp), Err(ImageError::InvalidFormat)));

        // truncated TGA
        let mut tga = vec![0_u8; 18];
        tga[2] = 2;
        tga[12] = 1;
        tga[14] = 1;
        tga[16] = 24;
        tga[17] = 0x20;
        tga.extend_from_slice(&[1, 2]); // truncated pixel
        assert!(matches!(decode_tga(&tga), Err(ImageError::InvalidFormat)));

        // invalid TGA color map / type
        let mut bad_tga = vec![0_u8; 18];
        bad_tga[1] = 1;
        bad_tga[2] = 2;
        bad_tga[12] = 1;
        bad_tga[14] = 1;
        bad_tga[16] = 24;
        assert!(matches!(
            decode_tga(&bad_tga),
            Err(ImageError::UnsupportedFormat)
        ));
    }

    #[test]
    fn decode_benchmark_smoke_is_deterministic() {
        let png = build_png(
            2,
            2,
            6,
            8,
            0,
            None,
            None,
            &[
                0, 10, 20, 30, 255, 40, 50, 60, 255, 0, 70, 80, 90, 255, 100, 110, 120, 255,
            ],
        );
        let expected = decode_png(&png).unwrap();
        for _ in 0..64 {
            let got = decode_png(&png).unwrap();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn png_round_trip_rgba_rgb_gray_grayalpha_indexed() {
        let rgba = TextureAsset::new(
            2,
            2,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 128,
            ],
        )
        .unwrap();
        let enc = encode_png(&rgba).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec, rgba);

        let rgb = TextureAsset::new(2, 1, vec![10, 20, 30, 255, 40, 50, 60, 255]).unwrap();
        let enc = encode_png_rgb8(&rgb).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec.rgba8, rgb.rgba8);

        let gray = TextureAsset::new(
            2,
            2,
            vec![
                0, 0, 0, 255, 85, 85, 85, 255, 170, 170, 170, 255, 255, 255, 255, 255,
            ],
        )
        .unwrap();
        let enc = encode_png_gray8(&gray).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec.rgba8, gray.rgba8);

        let ga = TextureAsset::new(2, 1, vec![10, 10, 10, 20, 200, 200, 200, 255]).unwrap();
        let enc = encode_png_gray_alpha8(&ga).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec.rgba8, ga.rgba8);

        let idx = TextureAsset::new(
            4,
            1,
            vec![
                255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 255, 0, 0, 255,
            ],
        )
        .unwrap();
        let enc = encode_png_indexed(&idx, 8).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec.rgba8, idx.rgba8);
    }

    #[test]
    fn png_round_trip_low_bit_depth_gray_and_indexed() {
        let gray1 = TextureAsset::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
        let dec = decode_png(&encode_png_gray(&gray1, 1).unwrap()).unwrap();
        assert_eq!(dec.rgba8, gray1.rgba8);

        let gray2 = TextureAsset::new(
            4,
            1,
            vec![
                0, 0, 0, 255, 85, 85, 85, 255, 170, 170, 170, 255, 255, 255, 255, 255,
            ],
        )
        .unwrap();
        let dec = decode_png(&encode_png_gray(&gray2, 2).unwrap()).unwrap();
        assert_eq!(dec.rgba8, gray2.rgba8);

        let gray4 = TextureAsset::new(2, 1, vec![17, 17, 17, 255, 238, 238, 238, 255]).unwrap();
        let dec = decode_png(&encode_png_gray(&gray4, 4).unwrap()).unwrap();
        assert_eq!(dec.rgba8, gray4.rgba8);

        let idx1 = TextureAsset::new(2, 1, vec![10, 20, 30, 255, 40, 50, 60, 255]).unwrap();
        let dec = decode_png(&encode_png_indexed(&idx1, 1).unwrap()).unwrap();
        assert_eq!(dec.rgba8, idx1.rgba8);

        let idx4 = TextureAsset::new(
            4,
            1,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 0, 128],
        )
        .unwrap();
        let enc = encode_png_indexed(&idx4, 4).unwrap();
        let dec = decode_png(&enc).unwrap();
        assert_eq!(dec.rgba8, idx4.rgba8);
    }

    #[test]
    fn png_encode_rejects_invalid_inputs() {
        let rgba = TextureAsset::new(1, 1, vec![1, 2, 3, 4]).unwrap();
        assert!(matches!(
            encode_png_gray(&rgba, 3),
            Err(ImageError::UnsupportedFormat)
        ));
        assert!(matches!(
            encode_png_indexed(&rgba, 3),
            Err(ImageError::UnsupportedFormat)
        ));

        let not_gray = TextureAsset::new(1, 1, vec![1, 2, 3, 255]).unwrap();
        assert!(matches!(
            encode_png_gray8(&not_gray),
            Err(ImageError::UnsupportedFormat)
        ));
        assert!(matches!(
            encode_png_gray_alpha8(&not_gray),
            Err(ImageError::UnsupportedFormat)
        ));

        let not_opaque = TextureAsset::new(1, 1, vec![1, 1, 1, 128]).unwrap();
        assert!(matches!(
            encode_png_rgb8(&not_opaque),
            Err(ImageError::UnsupportedFormat)
        ));
        assert!(matches!(
            encode_png_gray8(&not_opaque),
            Err(ImageError::UnsupportedFormat)
        ));

        // too many colors for 1-bit indexed
        let many = TextureAsset::new(3, 1, vec![1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255]).unwrap();
        assert!(matches!(
            encode_png_indexed(&many, 1),
            Err(ImageError::UnsupportedFormat)
        ));
    }

    #[test]
    fn png_encode_benchmark_smoke_deterministic() {
        let tex = TextureAsset::new(16, 16, [7, 8, 9, 255].repeat(256)).unwrap();
        let a = encode_png(&tex).unwrap();
        let b = encode_png(&tex).unwrap();
        assert_eq!(a, b);
        let decoded = decode_png(&a).unwrap();
        assert_eq!(decoded.rgba8, tex.rgba8);
    }

    #[test]
    fn png_decode_benchmark_smoke_deterministic() {
        let tex = TextureAsset::new(8, 8, [11, 22, 33, 255].repeat(64)).unwrap();
        let bytes = encode_png(&tex).unwrap();
        let mut fold: u64 = 0;
        for _ in 0..64 {
            let decoded = decode_png(&bytes).unwrap();
            fold = fold.wrapping_add(decoded.rgba8.len() as u64);
            fold = fold.wrapping_add(u64::from(decoded.rgba8[0]));
            fold = fold.wrapping_add(u64::from(*decoded.rgba8.last().unwrap_or(&0)));
        }
        let expected = (64_u64) * ((8_u64 * 8_u64 * 4_u64) + 11_u64 + 255_u64);
        assert_eq!(fold, expected);
    }

    #[test]
    fn rejects_png_empty_nonfinal_stored_block() {
        // zlib header + one empty non-final stored block + final empty stored block + adler32
        let mut zlib = vec![0x78, 0x01];
        // BFINAL=0, BTYPE=00, align to byte already at byte boundary
        zlib.push(0x00);
        zlib.extend_from_slice(&0_u16.to_le_bytes());
        zlib.extend_from_slice(&(!0_u16).to_le_bytes());
        // final empty stored block
        zlib.push(0x01);
        zlib.extend_from_slice(&0_u16.to_le_bytes());
        zlib.extend_from_slice(&(!0_u16).to_le_bytes());
        zlib.extend_from_slice(&adler32(&[]).to_be_bytes());
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png_chunk(&mut png, *b"IHDR", &ihdr);
        png_chunk(&mut png, *b"IDAT", &zlib);
        png_chunk(&mut png, *b"IEND", &[]);
        assert!(matches!(decode_png(&png), Err(ImageError::InvalidFormat)));
    }

    #[test]
    fn decodes_rgb_png_with_trns_transparency() {
        // 1x2 RGB: first pixel is transparent key (1,2,3), second is opaque.
        let raw = vec![0, 1, 2, 3, 0, 4, 5, 6];
        let bytes = build_png(1, 2, 2, 8, 0, None, Some(&[0, 1, 0, 2, 0, 3]), &raw);
        let texture = decode_png(&bytes).unwrap();
        assert_eq!(texture.rgba8, vec![1, 2, 3, 0, 4, 5, 6, 255]);
    }

    #[test]
    fn rejects_png_plte_for_grayscale() {
        let raw = vec![0, 10];
        let bytes = build_png(1, 1, 0, 8, 0, Some(&[0, 0, 0]), None, &raw);
        assert!(matches!(decode_png(&bytes), Err(ImageError::InvalidFormat)));
    }

    #[test]
    fn rejects_tga_invalid_descriptor_and_truncated() {
        let mut tga = vec![0_u8; 18 + 4];
        tga[2] = 2;
        tga[12] = 1;
        tga[14] = 1;
        tga[16] = 32;
        tga[17] = 0x28; // top-origin + 8 alpha bits: valid
        tga[18..22].copy_from_slice(&[0, 0, 255, 255]);
        assert_eq!(decode_tga(&tga).unwrap().rgba8, vec![255, 0, 0, 255]);

        let mut bad = tga.clone();
        bad[17] = 0xC0; // reserved bits set
        assert!(matches!(
            decode_tga(&bad),
            Err(ImageError::UnsupportedFormat)
        ));

        let mut bad_alpha = tga.clone();
        bad_alpha[17] = 0x24; // 4 alpha attribute bits for 32-bit image
        assert!(matches!(
            decode_tga(&bad_alpha),
            Err(ImageError::UnsupportedFormat)
        ));

        let mut truncated = tga.clone();
        truncated.truncate(18); // valid header, missing pixel payload
        assert!(matches!(
            decode_tga(&truncated),
            Err(ImageError::InvalidFormat)
        ));
    }

    #[test]
    fn rejects_bmp_invalid_layout() {
        let mut bmp = vec![0_u8; 54 + 4];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54_u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40_u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1_i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1_i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1_u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&32_u16.to_le_bytes());
        bmp[30..34].copy_from_slice(&0_u32.to_le_bytes());
        bmp[54..58].copy_from_slice(&[255, 0, 0, 255]);
        assert_eq!(decode_bmp(&bmp).unwrap().rgba8, vec![0, 0, 255, 255]);

        let mut bad_offset = bmp.clone();
        bad_offset[10..14].copy_from_slice(&10_u32.to_le_bytes());
        assert!(matches!(
            decode_bmp(&bad_offset),
            Err(ImageError::InvalidFormat)
        ));

        let mut bad_compression = bmp.clone();
        bad_compression[30..34].copy_from_slice(&1_u32.to_le_bytes());
        assert!(matches!(
            decode_bmp(&bad_compression),
            Err(ImageError::UnsupportedFormat)
        ));

        let mut truncated = bmp.clone();
        truncated.truncate(57);
        assert!(matches!(
            decode_bmp(&truncated),
            Err(ImageError::InvalidFormat)
        ));
    }

    fn sample_exr_image() -> ExrImage {
        ExrImage {
            width: 2,
            height: 2,
            rgba_f32: vec![
                [0.0, 0.25, 0.5, 1.0],
                [1.0, 2.0, -0.5, 0.5],
                [0.000_061_035_156, 100.0, 65504.0, 1.0], // subnormal-ish/large
                [-1.0, 0.0, 0.001, 0.0],
            ],
        }
    }

    fn assert_exr_close(a: &ExrImage, b: &ExrImage, tol: f32) {
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.rgba_f32.len(), b.rgba_f32.len());
        for (pa, pb) in a.rgba_f32.iter().zip(b.rgba_f32.iter()) {
            for i in 0..4 {
                let da = pa[i];
                let db = pb[i];
                let diff = (da - db).abs();
                assert!(
                    diff <= tol,
                    "mismatch at channel {i}: {da} vs {db} (diff {diff}, tol {tol})"
                );
            }
        }
    }

    #[test]
    fn exr_roundtrip_none_half_and_float() {
        let image = sample_exr_image();
        let half = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::None,
                pixel_type: ExrPixelType::Half,
            },
        )
        .unwrap();
        let decoded_half = decode_exr(&half).unwrap();
        // HALF has limited precision; allow small tolerance.
        assert_exr_close(&image, &decoded_half, 0.02);

        let float_bytes = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::None,
                pixel_type: ExrPixelType::Float,
            },
        )
        .unwrap();
        let decoded_float = decode_exr(&float_bytes).unwrap();
        assert_exr_close(&image, &decoded_float, 0.000_001);
    }

    #[test]
    fn exr_roundtrip_rle_half_and_float() {
        let image = sample_exr_image();
        let half = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::Rle,
                pixel_type: ExrPixelType::Half,
            },
        )
        .unwrap();
        let decoded_half = decode_exr(&half).unwrap();
        assert_exr_close(&image, &decoded_half, 0.02);

        let float_bytes = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::Rle,
                pixel_type: ExrPixelType::Float,
            },
        )
        .unwrap();
        let decoded_float = decode_exr(&float_bytes).unwrap();
        assert_exr_close(&image, &decoded_float, 0.000_001);
    }

    #[test]
    fn exr_roundtrip_negative_and_hdr_float() {
        let image = ExrImage {
            width: 1,
            height: 1,
            rgba_f32: vec![[-2.0, 0.0, 1000.0, 1.0]],
        };
        let bytes = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::Rle,
                pixel_type: ExrPixelType::Float,
            },
        )
        .unwrap();
        let decoded = decode_exr(&bytes).unwrap();
        assert_eq!(decoded.rgba_f32[0], [-2.0, 0.0, 1000.0, 1.0]);
    }

    #[test]
    fn exr_decode_manual_minimal_none_float() {
        // Minimal 1x1 EXR, NONE, FLOAT, channels A,B,G,R, dataWindow (0,0)-(0,0)
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&20_000_630_u32.to_le_bytes()); // magic
        bytes.extend_from_slice(&2_u32.to_le_bytes()); // version
                                                       // channels
        let mut ch = Vec::new();
        for name in ["A", "B", "G", "R"] {
            ch.extend_from_slice(name.as_bytes());
            ch.push(0);
            ch.extend_from_slice(&2_i32.to_le_bytes()); // FLOAT
            ch.push(0);
            ch.extend_from_slice(&[0, 0, 0]);
            ch.extend_from_slice(&1_i32.to_le_bytes());
            ch.extend_from_slice(&1_i32.to_le_bytes());
        }
        ch.push(0);
        bytes.extend_from_slice(b"channels\0chlist\0");
        bytes.extend_from_slice(&(ch.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&ch);
        // compression
        bytes.extend_from_slice(b"compression\0compression\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        // dataWindow
        bytes.extend_from_slice(b"dataWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [0_i32, 0, 0, 0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // displayWindow
        bytes.extend_from_slice(b"displayWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [0_i32, 0, 0, 0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // lineOrder
        bytes.extend_from_slice(b"lineOrder\0lineOrder\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        // pixelAspectRatio
        bytes.extend_from_slice(b"pixelAspectRatio\0float\0");
        bytes.extend_from_slice(&4_i32.to_le_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        // screenWindowCenter
        bytes.extend_from_slice(b"screenWindowCenter\0v2f\0");
        bytes.extend_from_slice(&8_i32.to_le_bytes());
        bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        // screenWindowWidth
        bytes.extend_from_slice(b"screenWindowWidth\0float\0");
        bytes.extend_from_slice(&4_i32.to_le_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        // end header
        bytes.push(0);
        // offset table (1 entry), will point to scanline
        let offset_pos = bytes.len();
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        let scanline_pos = bytes.len() as u64;
        bytes[offset_pos..offset_pos + 8].copy_from_slice(&scanline_pos.to_le_bytes());
        // scanline: y, packed_size, data (A,B,G,R floats)
        bytes.extend_from_slice(&0_i32.to_le_bytes());
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // A
        bytes.extend_from_slice(&0.25_f32.to_le_bytes()); // B
        bytes.extend_from_slice(&0.5_f32.to_le_bytes()); // G
        bytes.extend_from_slice(&0.125_f32.to_le_bytes()); // R

        let img = decode_exr(&bytes).unwrap();
        assert_eq!(img.width, 1);
        assert_eq!(img.height, 1);
        assert_eq!(img.rgba_f32[0], [0.125, 0.5, 0.25, 1.0]);
    }

    #[test]
    fn exr_decode_rle_roundtrip_manual_values() {
        // Ensure our RLE actually compresses/decompresses (repetitive data).
        let mut image = ExrImage {
            width: 8,
            height: 2,
            rgba_f32: vec![[0.0, 0.0, 0.0, 1.0]; 16],
        };
        image.rgba_f32[3] = [1.0, 0.0, 0.0, 1.0];
        image.rgba_f32[9] = [0.0, 2.0, 0.0, 0.5];
        let bytes = encode_exr_with_options(
            &image,
            ExrEncodeOptions {
                compression: ExrCompression::Rle,
                pixel_type: ExrPixelType::Float,
            },
        )
        .unwrap();
        let decoded = decode_exr(&bytes).unwrap();
        assert_exr_close(&image, &decoded, 0.000_001);
    }

    #[test]
    fn exr_supports_non_zero_data_window_origin() {
        // Build by encoding normal image then patching header windows and y coords is tricky;
        // instead construct manually.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&20_000_630_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        // channels RGB float
        let mut ch = Vec::new();
        for name in ["B", "G", "R"] {
            ch.extend_from_slice(name.as_bytes());
            ch.push(0);
            ch.extend_from_slice(&2_i32.to_le_bytes());
            ch.push(0);
            ch.extend_from_slice(&[0, 0, 0]);
            ch.extend_from_slice(&1_i32.to_le_bytes());
            ch.extend_from_slice(&1_i32.to_le_bytes());
        }
        ch.push(0);
        bytes.extend_from_slice(b"channels\0chlist\0");
        bytes.extend_from_slice(&(ch.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&ch);
        bytes.extend_from_slice(b"compression\0compression\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(b"dataWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [10_i32, 5, 10, 5] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(b"displayWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [0_i32, 0, 20, 20] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(b"lineOrder\0lineOrder\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(b"pixelAspectRatio\0float\0");
        bytes.extend_from_slice(&4_i32.to_le_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        bytes.extend_from_slice(b"screenWindowCenter\0v2f\0");
        bytes.extend_from_slice(&8_i32.to_le_bytes());
        bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        bytes.extend_from_slice(b"screenWindowWidth\0float\0");
        bytes.extend_from_slice(&4_i32.to_le_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        bytes.push(0);
        let offset_pos = bytes.len();
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        let scanline_pos = bytes.len() as u64;
        bytes[offset_pos..offset_pos + 8].copy_from_slice(&scanline_pos.to_le_bytes());
        bytes.extend_from_slice(&5_i32.to_le_bytes()); // y = min_y
        bytes.extend_from_slice(&12_i32.to_le_bytes()); // 3 channels * 4 bytes
        bytes.extend_from_slice(&3.0_f32.to_le_bytes()); // B
        bytes.extend_from_slice(&2.0_f32.to_le_bytes()); // G
        bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // R
        let img = decode_exr(&bytes).unwrap();
        assert_eq!(img.width, 1);
        assert_eq!(img.height, 1);
        assert_eq!(img.rgba_f32[0], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn exr_rejects_bad_magic_version_and_compression() {
        let image = sample_exr_image();
        let mut bytes = encode_exr(&image).unwrap();
        bytes[0] ^= 0xFF;
        assert!(matches!(decode_exr(&bytes), Err(ExrError::InvalidFormat)));

        let mut bytes = encode_exr(&image).unwrap();
        bytes[4] = 99; // bad version
        assert!(matches!(
            decode_exr(&bytes),
            Err(ExrError::UnsupportedFormat)
        ));

        // unsupported compression (ZIP=3) by patching compression attribute payload
        let mut bytes = encode_exr(&image).unwrap();
        // find "compression\0compression\0" then size+payload
        let needle = b"compression\0compression\0";
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let payload_pos = pos + needle.len() + 4; // i32 size
        bytes[payload_pos] = 3;
        assert!(matches!(
            decode_exr(&bytes),
            Err(ExrError::UnsupportedFormat)
        ));

        let mut bytes2 = encode_exr(&image).unwrap();
        let pos = bytes2
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let payload_pos = pos + needle.len() + 4;
        bytes2[payload_pos] = 4; // PIZ
        assert!(matches!(
            decode_exr(&bytes2),
            Err(ExrError::UnsupportedFormat)
        ));

        let mut bytes3 = encode_exr(&image).unwrap();
        let pos = bytes3
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let payload_pos = pos + needle.len() + 4;
        bytes3[payload_pos] = 8; // DWAA
        assert!(matches!(
            decode_exr(&bytes3),
            Err(ExrError::UnsupportedFormat)
        ));
    }

    #[test]
    fn exr_rejects_missing_rgb_channels() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&20_000_630_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        // channels only R
        let mut ch = Vec::new();
        ch.extend_from_slice(b"R");
        ch.push(0);
        ch.extend_from_slice(&2_i32.to_le_bytes());
        ch.push(0);
        ch.extend_from_slice(&[0, 0, 0]);
        ch.extend_from_slice(&1_i32.to_le_bytes());
        ch.extend_from_slice(&1_i32.to_le_bytes());
        ch.push(0);
        bytes.extend_from_slice(b"channels\0chlist\0");
        bytes.extend_from_slice(&(ch.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&ch);
        bytes.extend_from_slice(b"compression\0compression\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(b"dataWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [0_i32, 0, 0, 0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(b"displayWindow\0box2i\0");
        bytes.extend_from_slice(&16_i32.to_le_bytes());
        for v in [0_i32, 0, 0, 0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(b"lineOrder\0lineOrder\0");
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.push(0);
        bytes.push(0);
        // no offset table / scanlines needed, should fail earlier
        assert!(matches!(decode_exr(&bytes), Err(ExrError::InvalidFormat)));
    }

    #[test]
    fn exr_rejects_invalid_data_window_and_limits() {
        let image = sample_exr_image();
        let mut bytes = encode_exr(&image).unwrap();
        let needle = b"dataWindow\0box2i\0";
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let payload_pos = pos + needle.len() + 4;
        // set min_x > max_x
        bytes[payload_pos..payload_pos + 4].copy_from_slice(&10_i32.to_le_bytes());
        bytes[payload_pos + 8..payload_pos + 12].copy_from_slice(&0_i32.to_le_bytes());
        assert!(matches!(decode_exr(&bytes), Err(ExrError::InvalidFormat)));

        // oversized dimension
        let mut bytes = encode_exr(&image).unwrap();
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let payload_pos = pos + needle.len() + 4;
        bytes[payload_pos + 8..payload_pos + 12].copy_from_slice(&20000_i32.to_le_bytes());
        assert!(matches!(decode_exr(&bytes), Err(ExrError::LimitExceeded)));
    }

    #[test]
    fn exr_rejects_truncated_and_bad_offsets() {
        let image = sample_exr_image();
        let bytes = encode_exr(&image).unwrap();
        assert!(matches!(
            decode_exr(&bytes[..bytes.len() - 2]),
            Err(ExrError::InvalidFormat)
        ));

        let mut bad = bytes.clone();
        // corrupt first offset (inside offset table, after header). Find end of header by scanning for 0 byte at attribute boundary is complex;
        // easier: corrupt last 8 bytes of offset table by setting huge offset.
        // offset table starts at fixed location for our encoder: after header end marker.
        // find first scanline offset position by reading u64 from known place: locate by scanning for y=0 i32 at scanline start is not reliable.
        // Instead corrupt bytes near end: truncate one byte from packed data.
        bad.pop();
        assert!(matches!(decode_exr(&bad), Err(ExrError::InvalidFormat)));

        // bad offset out of bounds
        let mut bad2 = bytes.clone();
        // find offset table by reparsing minimal: locate "screenWindowWidth" attribute and then end marker + 4+4 bytes
        let needle = b"screenWindowWidth\0float\0";
        let pos = bad2
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        // payload: name+type+size(4)+payload(4)+endmarker(1)
        let offset_table = pos + needle.len() + 4 + 4 + 1;
        bad2[offset_table..offset_table + 8].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        assert!(matches!(decode_exr(&bad2), Err(ExrError::InvalidFormat)));
    }

    #[test]
    fn exr_rejects_nan_inf_on_encode_and_decode() {
        let mut image = sample_exr_image();
        image.rgba_f32[0][0] = f32::NAN;
        let err = encode_exr(&image).unwrap_err();
        assert!(matches!(err, ExrError::NonFiniteValue));

        image.rgba_f32[0][0] = f32::INFINITY;
        let err = encode_exr(&image).unwrap_err();
        assert!(matches!(err, ExrError::NonFiniteValue));

        // decode NaN in float payload
        let mut ok = ExrImage {
            width: 1,
            height: 1,
            rgba_f32: vec![[0.0, 0.0, 0.0, 1.0]],
        };
        let mut bytes = encode_exr_with_options(
            &ok,
            ExrEncodeOptions {
                compression: ExrCompression::None,
                pixel_type: ExrPixelType::Float,
            },
        )
        .unwrap();
        // patch first float sample in scanline payload to NaN
        // find end of file - last 16 bytes are pixel data (4 channels * 4 bytes) for 1x1
        let n = bytes.len();
        let nan = f32::NAN.to_bits().to_le_bytes();
        bytes[n - 16..n - 12].copy_from_slice(&nan); // A channel first in our order
        let err = decode_exr(&bytes).unwrap_err();
        assert!(matches!(err, ExrError::NonFiniteValue));
        let _ = &mut ok;
    }

    #[test]
    fn exr_save_load_roundtrip_and_to_rgba8() {
        let image = sample_exr_image();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("threetone_exr_{nanos}.exr"));
        save_exr(&path, &image).unwrap();
        let loaded = load_exr(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_exr_close(&image, &loaded, 0.02);

        let ldr = decode_exr_to_rgba8(&encode_exr(&image).unwrap(), 1.0).unwrap();
        assert_eq!(ldr.width, 2);
        assert_eq!(ldr.height, 2);
        assert_eq!(ldr.rgba8.len(), 16);
    }

    fn hdr_document(resolution: &str, body: &[u8]) -> Vec<u8> {
        let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n{resolution}\n").into_bytes();
        out.extend_from_slice(body);
        out
    }

    fn hdr_reference_value(mantissa: u8, exponent: u8) -> f32 {
        if exponent == 0 {
            0.0
        } else {
            (f32::from(mantissa) / 256.0) * 2.0_f32.powi(i32::from(exponent) - 128)
        }
    }

    fn assert_hdr_close(original: &HdrImage, decoded: &HdrImage) {
        assert_eq!(
            (original.width, original.height),
            (decoded.width, decoded.height)
        );
        assert_eq!(original.pixels.len(), decoded.pixels.len());
        for (original_pixel, decoded_pixel) in original.pixels.iter().zip(decoded.pixels.iter()) {
            let max_component = original_pixel[0]
                .max(original_pixel[1])
                .max(original_pixel[2]);
            for channel in 0..3 {
                let tolerance = max_component * 0.004_1 + 1.0e-40;
                let difference = (original_pixel[channel] - decoded_pixel[channel]).abs();
                assert!(
                    difference <= tolerance,
                    "channel {channel}: original {} decoded {} difference {} tolerance {}",
                    original_pixel[channel],
                    decoded_pixel[channel],
                    difference,
                    tolerance
                );
                assert!(decoded_pixel[channel].is_finite());
                assert!(decoded_pixel[channel] >= 0.0);
            }
        }
    }

    #[test]
    fn hdr_rgbe_to_linear_reference_values() {
        assert_eq!(rgbe_to_linear([0, 0, 0, 0]), [0.0, 0.0, 0.0]);
        assert_eq!(rgbe_to_linear([255, 255, 255, 0]), [0.0, 0.0, 0.0]);
        assert_eq!(rgbe_to_linear([128, 0, 0, 129]), [1.0, 0.0, 0.0]);
        assert_eq!(rgbe_to_linear([128, 0, 0, 130]), [2.0, 0.0, 0.0]);
        assert_eq!(rgbe_to_linear([128, 0, 0, 128]), [0.5, 0.0, 0.0]);
        assert_eq!(rgbe_to_linear([128, 64, 32, 129]), [1.0, 0.5, 0.25]);

        let large = rgbe_to_linear([255, 255, 255, 255]);
        let expected_large = (255.0 / 256.0) * 2.0_f32.powi(127);
        for component in large {
            assert!(component.is_finite());
            assert!(component > 1.0e38);
            assert!((component - expected_large).abs() <= expected_large * 1.0e-6);
        }

        let minimum = rgbe_to_linear([1, 1, 1, 1]);
        assert!(RGBE_MIN_VALUE > 0.0 && RGBE_MIN_VALUE.is_finite());
        for component in minimum {
            assert!(component.is_finite() && component > 0.0);
            assert!((component - RGBE_MIN_VALUE).abs() <= RGBE_MIN_VALUE * 1.0e-5);
        }
    }

    #[test]
    fn hdr_linear_to_rgbe_canonical_and_clamped() {
        assert_eq!(linear_to_rgbe([0.0, 0.0, 0.0]).unwrap(), [0, 0, 0, 0]);
        assert_eq!(linear_to_rgbe([-0.0, 0.0, 0.0]).unwrap(), [0, 0, 0, 0]);
        assert_eq!(linear_to_rgbe([1.0, 0.0, 0.0]).unwrap(), [128, 0, 0, 129]);
        assert_eq!(
            linear_to_rgbe([0.5, 0.25, 0.125]).unwrap(),
            [128, 64, 32, 128]
        );
        assert_eq!(linear_to_rgbe([2.0, 0.0, 0.0]).unwrap(), [128, 0, 0, 130]);
        // Maximum mantissa rounds to 256: bump exponent and recompute mantissas.
        assert_eq!(
            linear_to_rgbe([255.5 / 256.0, 0.0, 0.0]).unwrap(),
            [128, 0, 0, 129]
        );
        // Saturation at the maximum RGBE exponent and mantissa.
        assert_eq!(
            linear_to_rgbe([f32::MAX, f32::MAX, f32::MAX]).unwrap(),
            [255, 255, 255, 255]
        );
        // Values below the minimum RGBE magnitude quantize to zero.
        assert_eq!(
            linear_to_rgbe([f32::from_bits(1), 0.0, 0.0]).unwrap(),
            [0, 0, 0, 0]
        );
        assert!(matches!(
            linear_to_rgbe([f32::NAN, 0.0, 0.0]),
            Err(HdrError::NonFiniteValue)
        ));
        assert!(matches!(
            linear_to_rgbe([0.0, f32::INFINITY, 0.0]),
            Err(HdrError::NonFiniteValue)
        ));
        assert!(matches!(
            linear_to_rgbe([0.0, -0.1, 0.0]),
            Err(HdrError::NegativeValue)
        ));
    }

    #[test]
    fn hdr_flat_decode_and_all_orientations() {
        let p00 = [128_u8, 0, 0, 129]; // (1, 0, 0)
        let p01 = [0_u8, 128, 0, 129]; // (0, 1, 0)
        let p10 = [0_u8, 0, 128, 129]; // (0, 0, 1)
        let p11 = [128_u8, 128, 128, 128]; // (0.5, 0.5, 0.5)
        let mut body = Vec::new();
        for pixel in [p00, p01, p10, p11] {
            body.extend_from_slice(&pixel);
        }
        let red = rgbe_to_linear(p00);
        let green = rgbe_to_linear(p01);
        let blue = rgbe_to_linear(p10);
        let gray = rgbe_to_linear(p11);

        let standard = decode_hdr(&hdr_document("-Y 2 +X 2", &body)).unwrap();
        assert_eq!((standard.width, standard.height), (2, 2));
        assert_eq!(standard.pixels, vec![red, green, blue, gray]);

        let flipped_y = decode_hdr(&hdr_document("+Y 2 +X 2", &body)).unwrap();
        assert_eq!(flipped_y.pixels, vec![blue, gray, red, green]);

        let flipped_x = decode_hdr(&hdr_document("-Y 2 -X 2", &body)).unwrap();
        assert_eq!(flipped_x.pixels, vec![green, red, gray, blue]);

        let flipped_both = decode_hdr(&hdr_document("+Y 2 -X 2", &body)).unwrap();
        assert_eq!(flipped_both.pixels, vec![gray, blue, green, red]);

        let tabs = decode_hdr(&hdr_document("-Y\t2   +X 2", &body)).unwrap();
        assert_eq!(tabs.pixels, vec![red, green, blue, gray]);
    }

    #[test]
    fn hdr_header_magic_comments_crlf_and_rgbe_magic() {
        let mut bytes = b"#?RGBE\r\n# leading comment\r\nFORMAT=32-bit_rle_rgbe\r\nEXPOSURE=2.0\r\n# trailing comment\r\n\r\n-Y 1 +X 1\r\n".to_vec();
        bytes.extend_from_slice(&[128, 0, 0, 129]);
        let image = decode_hdr(&bytes).unwrap();
        assert_eq!((image.width, image.height), (1, 1));
        assert_eq!(image.pixels, vec![[1.0, 0.0, 0.0]]);

        let mut lf_bytes = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n".to_vec();
        lf_bytes.extend_from_slice(&[0, 0, 0, 0]);
        assert_eq!(decode_hdr(&lf_bytes).unwrap().pixels, vec![[0.0; 3]]);
    }

    #[test]
    fn hdr_new_rle_decode_runs_literals_and_scanlines() {
        let mut body = Vec::new();
        // Row 0 header + four component planes: run, literals, literal+run, run+literal.
        body.extend_from_slice(&[2, 2, 0, 8]);
        body.extend_from_slice(&[136, 128]); // R: run 8 x 128
        body.extend_from_slice(&[8, 0, 1, 2, 3, 4, 5, 6, 7]); // G: literal 8
        body.extend_from_slice(&[3, 10, 20, 30, 133, 40]); // B: literal 3, run 5
        body.extend_from_slice(&[132, 129, 4, 130, 130, 130, 130]); // E: run 4, literal 4
                                                                    // Row 1: all-zero pixels via runs in every channel.
        body.extend_from_slice(&[2, 2, 0, 8]);
        for _ in 0..4 {
            body.extend_from_slice(&[136, 0]);
        }
        let image = decode_hdr(&hdr_document("-Y 2 +X 8", &body)).unwrap();
        assert_eq!((image.width, image.height), (8, 2));
        let expected_row = [
            [128, 0, 10, 129],
            [128, 1, 20, 129],
            [128, 2, 30, 129],
            [128, 3, 40, 129],
            [128, 4, 40, 130],
            [128, 5, 40, 130],
            [128, 6, 40, 130],
            [128, 7, 40, 130],
        ];
        for (x, rgbe) in expected_row.iter().enumerate() {
            let expected = [
                hdr_reference_value(rgbe[0], rgbe[3]),
                hdr_reference_value(rgbe[1], rgbe[3]),
                hdr_reference_value(rgbe[2], rgbe[3]),
            ];
            assert_eq!(image.pixels[x], expected);
            assert_eq!(image.pixels[8 + x], [0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn hdr_old_rle_and_flat_fallback() {
        // width 4 uses the old/flat path: literal, repeat 2, literal zero.
        let mut body = vec![128, 64, 32, 129, 1, 1, 1, 2, 0, 0, 0, 0];
        let image = decode_hdr(&hdr_document("-Y 1 +X 4", &body)).unwrap();
        let first = rgbe_to_linear([128, 64, 32, 129]);
        assert_eq!(image.pixels, vec![first, first, first, [0.0, 0.0, 0.0]]);

        // Multi-byte old RLE count: 43 + (1 << 8) = 299 repeats after one literal.
        body.clear();
        body.extend_from_slice(&[128, 0, 0, 129, 1, 1, 1, 43, 1, 1, 1, 1]);
        let image = decode_hdr(&hdr_document("-Y 1 +X 300", &body)).unwrap();
        assert_eq!(image.pixels.len(), 300);
        assert!(image.pixels.iter().all(|pixel| *pixel == [1.0, 0.0, 0.0]));

        // Flat width >= 8 without a new-RLE marker; third byte has the high bit set.
        let mut flat = vec![2, 2, 128, 129];
        for _ in 1..8 {
            flat.extend_from_slice(&[128, 0, 0, 129]);
        }
        let image = decode_hdr(&hdr_document("-Y 1 +X 8", &flat)).unwrap();
        assert_eq!(image.pixels[0], rgbe_to_linear([2, 2, 128, 129]));
        assert!(image.pixels[1..]
            .iter()
            .all(|pixel| *pixel == [1.0, 0.0, 0.0]));

        // Flat width >= 8 with a first byte that is not 2 (old path).
        let mut flat = vec![128, 10, 20, 129];
        for _ in 1..8 {
            flat.extend_from_slice(&[0, 0, 0, 0]);
        }
        let image = decode_hdr(&hdr_document("-Y 1 +X 8", &flat)).unwrap();
        assert_eq!(image.pixels[0], rgbe_to_linear([128, 10, 20, 129]));
        assert!(image.pixels[1..].iter().all(|pixel| *pixel == [0.0; 3]));
    }

    #[test]
    fn hdr_encode_header_size_and_determinism() {
        let image = HdrImage::new(2, 1, vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]).unwrap();
        let bytes = encode_hdr(&image).unwrap();
        let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n";
        assert_eq!(&bytes[..header.len()], header);
        assert_eq!(bytes.len(), header.len() + 8);
        assert_eq!(&bytes[header.len()..], &[128, 0, 0, 129, 0, 128, 0, 130]);
        assert_eq!(bytes, encode_hdr(&image).unwrap());
        let decoded = decode_hdr(&bytes).unwrap();
        assert_eq!(decoded.pixels, vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);

        // Width >= 8 uses deterministic new RLE; constant channels compress to runs.
        let wide = HdrImage::new(8, 1, vec![[1.0, 0.5, 0.25]; 8]).unwrap();
        let encoded = encode_hdr(&wide).unwrap();
        let wide_header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n";
        assert_eq!(&encoded[..wide_header.len()], wide_header);
        assert_eq!(
            &encoded[wide_header.len()..wide_header.len() + 4],
            &[2, 2, 0, 8]
        );
        assert_eq!(encoded.len(), wide_header.len() + 12);
        assert_eq!(encoded, encode_hdr(&wide).unwrap());
        assert_eq!(decode_hdr(&encoded).unwrap().pixels, wide.pixels);
    }

    #[test]
    fn hdr_round_trip_tolerance_includes_hdr_and_subnormal() {
        let samples = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.25, 0.125],
            [std::f32::consts::PI, 2.718_281_7, 1.618_034],
            [1000.0, 0.001, 65_504.0],
            [1.0e18, 1.0e-10, 0.0],
            [1.0e-20, 2.0e-20, 3.0e-20],
            [f32::from_bits(1), 0.0, 0.0],
        ];
        let wide = HdrImage::new(9, 1, samples.clone()).unwrap();
        let wide_decoded = decode_hdr(&encode_hdr(&wide).unwrap()).unwrap();
        assert_hdr_close(&wide, &wide_decoded);
        assert_eq!(wide_decoded.pixels[0], [0.0, 0.0, 0.0]);
        assert_eq!(wide_decoded.pixels[1], [1.0, 0.0, 0.0]);
        assert_eq!(wide_decoded.pixels[8], [0.0, 0.0, 0.0]);

        let narrow = HdrImage::new(3, 3, samples).unwrap();
        let narrow_decoded = decode_hdr(&encode_hdr(&narrow).unwrap()).unwrap();
        assert_hdr_close(&narrow, &narrow_decoded);
    }

    #[test]
    fn hdr_rejects_bad_header_format_and_resolution() {
        assert!(matches!(decode_hdr(b""), Err(HdrError::Truncated)));
        assert!(matches!(
            decode_hdr(b"#?NOTRADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\0\0\0\0"),
            Err(HdrError::InvalidMagic)
        ));
        assert!(matches!(
            decode_hdr(b"#?RADIANCE\n\n-Y 1 +X 1\n\0\0\0\0"),
            Err(HdrError::InvalidHeader)
        ));
        assert!(matches!(
            decode_hdr(
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\0\0\0\0"
            ),
            Err(HdrError::InvalidHeader)
        ));
        assert!(matches!(
            decode_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\0\0\0\0"),
            Err(HdrError::UnsupportedFormat)
        ));
        assert!(matches!(
            decode_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n-Y 1 +X 1\n\0\0\0\0"),
            Err(HdrError::Truncated)
        ));
        assert!(matches!(
            decode_hdr(b"#?RADIANCE"),
            Err(HdrError::Truncated)
        ));

        let bad_resolutions = [
            ("-Y 2 +X", HdrError::InvalidResolution),
            ("-Y -2 +X 2", HdrError::InvalidResolution),
            ("-Y 2 +X 2 extra", HdrError::InvalidResolution),
            ("+X 2 -Y 2", HdrError::UnsupportedOrientation),
            ("-Y 2 +Y 2", HdrError::UnsupportedOrientation),
            ("-Y 0 +X 2", HdrError::InvalidDimensions),
            ("-Y 2 +X 0", HdrError::InvalidDimensions),
            ("-Y 16385 +X 1", HdrError::LimitExceeded),
            ("-Y 16384 +X 2048", HdrError::LimitExceeded),
            ("-Y 99999999999999999999 +X 1", HdrError::LimitExceeded),
        ];
        for (resolution, expected) in bad_resolutions {
            let document = hdr_document(resolution, &[]);
            let result = decode_hdr(&document);
            assert!(
                matches!(result, Err(ref error) if std::mem::discriminant(error) == std::mem::discriminant(&expected)),
                "resolution {resolution} -> {result:?}"
            );
        }

        let empty_resolution = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n\n-Y 1 +X 1\n\0\0\0\0";
        assert!(matches!(
            decode_hdr(empty_resolution),
            Err(HdrError::InvalidResolution)
        ));

        let mut too_long = b"#?RADIANCE\n".to_vec();
        too_long.extend(std::iter::repeat(b'#').take(MAX_HDR_HEADER_BYTES));
        assert!(matches!(
            decode_hdr(&too_long),
            Err(HdrError::LimitExceeded)
        ));
    }

    #[test]
    fn hdr_rejects_truncated_rle_and_trailing_data() {
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 2 +X 2", &[128, 0, 0, 129])),
            Err(HdrError::Truncated)
        ));
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &[2, 2, 0])),
            Err(HdrError::Truncated)
        ));
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &[2, 2, 0, 7])),
            Err(HdrError::RleLengthMismatch)
        ));
        // Run of 9 bytes overruns an 8-pixel scanline.
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &[2, 2, 0, 8, 137, 0])),
            Err(HdrError::RleLengthMismatch)
        ));
        // Literal code 0 is invalid.
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &[2, 2, 0, 8, 0])),
            Err(HdrError::InvalidRle)
        ));
        // Truncated literal payload inside new RLE.
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &[2, 2, 0, 8, 8, 1, 2, 3])),
            Err(HdrError::Truncated)
        ));
        // Old RLE repeat at start of scanline.
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 4", &[1, 1, 1, 2])),
            Err(HdrError::InvalidRle)
        ));
        // Old RLE run overruns the scanline.
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 4", &[128, 0, 0, 129, 1, 1, 1, 10])),
            Err(HdrError::RleLengthMismatch)
        ));
        // Old RLE multi-byte count shifting past 32 bits.
        let mut shift_overflow = vec![128, 0, 0, 129];
        for _ in 0..4 {
            shift_overflow.extend_from_slice(&[1, 1, 1, 0]);
        }
        shift_overflow.extend_from_slice(&[1, 1, 1, 1]);
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 16", &shift_overflow)),
            Err(HdrError::InvalidRle)
        ));
        // Truncated old/flat pixel stream.
        let mut short_flat = vec![128, 0, 0, 129];
        short_flat.extend_from_slice(&[0, 0, 0]);
        assert!(matches!(
            decode_hdr(&hdr_document("-Y 1 +X 8", &short_flat)),
            Err(HdrError::Truncated)
        ));

        let image = HdrImage::new(1, 1, vec![[1.0, 0.5, 0.25]]).unwrap();
        let mut trailing = encode_hdr(&image).unwrap();
        trailing.push(0);
        assert!(matches!(decode_hdr(&trailing), Err(HdrError::TrailingData)));
    }

    #[test]
    fn hdr_validates_image_and_encode_inputs() {
        assert!(matches!(
            HdrImage::new(1, 1, vec![[f32::NAN, 0.0, 0.0]]),
            Err(HdrError::NonFiniteValue)
        ));
        assert!(matches!(
            HdrImage::new(1, 1, vec![[0.0, f32::INFINITY, 0.0]]),
            Err(HdrError::NonFiniteValue)
        ));
        assert!(matches!(
            HdrImage::new(1, 1, vec![[0.0, 0.0, -0.5]]),
            Err(HdrError::NegativeValue)
        ));
        assert!(matches!(
            HdrImage::new(2, 1, vec![[0.0, 0.0, 0.0]]),
            Err(HdrError::PixelCountMismatch)
        ));
        assert!(matches!(
            HdrImage::new(0, 1, Vec::new()),
            Err(HdrError::InvalidDimensions)
        ));
        assert!(matches!(
            HdrImage::new(1, 0, Vec::new()),
            Err(HdrError::InvalidDimensions)
        ));
        assert!(matches!(
            HdrImage::new(MAX_HDR_DIMENSION + 1, 1, Vec::new()),
            Err(HdrError::LimitExceeded)
        ));
        assert!(matches!(
            HdrImage::new(MAX_HDR_DIMENSION, 2048, Vec::new()),
            Err(HdrError::LimitExceeded)
        ));
        assert!(HdrImage::new(1, 1, vec![[-0.0, 0.0, 0.0]]).is_ok());

        let nan = HdrImage {
            width: 1,
            height: 1,
            pixels: vec![[f32::NAN, 0.0, 0.0]],
        };
        assert!(matches!(encode_hdr(&nan), Err(HdrError::NonFiniteValue)));
        let negative = HdrImage {
            width: 1,
            height: 1,
            pixels: vec![[0.0, -1.0, 0.0]],
        };
        assert!(matches!(
            encode_hdr(&negative),
            Err(HdrError::NegativeValue)
        ));
        let mismatch = HdrImage {
            width: 2,
            height: 2,
            pixels: vec![[0.0; 3]; 3],
        };
        assert!(matches!(
            encode_hdr(&mismatch),
            Err(HdrError::PixelCountMismatch)
        ));
        let zero_dimension = HdrImage {
            width: 0,
            height: 1,
            pixels: Vec::new(),
        };
        assert!(matches!(
            encode_hdr(&zero_dimension),
            Err(HdrError::InvalidDimensions)
        ));
        let oversized = HdrImage {
            width: MAX_HDR_DIMENSION,
            height: 2048,
            pixels: Vec::new(),
        };
        assert!(matches!(
            encode_hdr(&oversized),
            Err(HdrError::LimitExceeded)
        ));
    }

    #[test]
    fn hdr_tone_map_preview_and_save_load() {
        let image = HdrImage::new(2, 1, vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        let texture = image.to_ldr_texture(1.0).unwrap();
        assert_eq!((texture.width, texture.height), (2, 1));
        let expected_red = ((1.055 * 0.5_f32.powf(1.0 / 2.4) - 0.055) * 255.0 + 0.5).floor() as u8;
        assert_eq!(texture.rgba8, vec![expected_red, 0, 0, 255, 0, 0, 0, 255]);

        let black = image.to_ldr_texture(0.0).unwrap();
        assert_eq!(black.rgba8, vec![0, 0, 0, 255, 0, 0, 0, 255]);
        assert!(matches!(
            image.to_ldr_texture(-1.0),
            Err(HdrError::InvalidExposure)
        ));
        assert!(matches!(
            image.to_ldr_texture(f32::NAN),
            Err(HdrError::InvalidExposure)
        ));
        assert!(matches!(
            image.to_ldr_texture(f32::INFINITY),
            Err(HdrError::InvalidExposure)
        ));

        let bright = HdrImage::new(1, 1, vec![[1.0e38, 0.0, 0.0]]).unwrap();
        let saturated = bright.to_ldr_texture(1.0e38).unwrap();
        assert_eq!(saturated.rgba8, vec![255, 0, 0, 255]);

        let bad_pixel = HdrImage {
            width: 1,
            height: 1,
            pixels: vec![[f32::NAN, 0.0, 0.0]],
        };
        assert!(matches!(
            bad_pixel.to_ldr_texture(1.0),
            Err(HdrError::NonFiniteValue)
        ));
        let negative_pixel = HdrImage {
            width: 1,
            height: 1,
            pixels: vec![[-1.0, 0.0, 0.0]],
        };
        assert!(matches!(
            negative_pixel.to_ldr_texture(1.0),
            Err(HdrError::NegativeValue)
        ));

        let encoded = encode_hdr(&image).unwrap();
        assert_eq!(
            decode_hdr_to_rgba8(&encoded, 1.0).unwrap().rgba8,
            texture.rgba8
        );

        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "threetone-hdr-test-{}-{id}.hdr",
            std::process::id()
        ));
        save_hdr(&path, &image).unwrap();
        let loaded = load_hdr(&path).unwrap();
        assert_eq!(loaded, decode_hdr(&encoded).unwrap());
        let _ = fs::remove_file(&path);
        assert!(matches!(load_hdr(&path), Err(HdrError::Io(_))));
    }
}
