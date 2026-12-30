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

#[derive(Debug)]
pub enum ImageError {
    Io(std::io::Error),
    InvalidFormat,
    UnsupportedFormat,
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
    let mut offset = 8;
    while offset < bytes.len() && !state.saw_iend {
        if offset.checked_add(12).map_or(true, |end| end > bytes.len()) {
            return Err(ImageError::InvalidFormat);
        }
        let length = u32::from_be_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .map_err(|_| ImageError::InvalidFormat)?,
        ) as usize;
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
        let stored_crc = u32::from_be_bytes(
            bytes[data_end..data_end + 4]
                .try_into()
                .map_err(|_| ImageError::InvalidFormat)?,
        );
        if stored_crc != crc32(&bytes[offset + 4..data_end]) {
            return Err(ImageError::InvalidFormat);
        }
        parse_png_chunk(
            &bytes[offset + 4..offset + 8],
            &bytes[data_start..data_end],
            &mut state,
        )?;
        offset = data_end + 4;
    }
    if !state.saw_iend {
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
            if state.palette.is_some() || data.is_empty() || data.len() % 3 != 0 || data.len() > 768
            {
                return Err(ImageError::InvalidFormat);
            }
            state.palette = Some(
                data.chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2]])
                    .collect(),
            );
        }
        b"tRNS" => {
            if data.len() > 256 {
                return Err(ImageError::InvalidFormat);
            }
            state.transparency = data.to_vec();
        }
        b"IDAT" => {
            if state.header.is_none() {
                return Err(ImageError::InvalidFormat);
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
            if !data.is_empty() {
                return Err(ImageError::InvalidFormat);
            }
            state.saw_iend = true;
        }
        _ => {}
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
                    rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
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
    loop {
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
                    }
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
    let width = texture.width;
    let height = texture.height;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let expected = width_usize
        .checked_mul(height_usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ImageError::LimitExceeded)?;
    if expected != texture.rgba8.len() || expected > MAX_DECODED_BYTES {
        return Err(ImageError::LimitExceeded);
    }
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
    append_png_chunk(&mut out, *b"IHDR", &ihdr);
    append_png_chunk(&mut out, *b"IDAT", &compressed);
    append_png_chunk(&mut out, *b"IEND", &[]);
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

fn append_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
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

// ---------------------------------------------------------------------------
// BMP
// ---------------------------------------------------------------------------

pub fn decode_bmp(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
    if bytes.len() < 26 || !bytes.starts_with(b"BM") {
        return Err(ImageError::InvalidFormat);
    }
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
    let pixels = validate_dimensions(width_u32, height)?;
    let bytes_per_pixel = usize::from(bits_per_pixel / 8);
    let row_bytes = (width as usize)
        .checked_mul(bytes_per_pixel)
        .ok_or(ImageError::LimitExceeded)?;
    let stride = (row_bytes + 3) & !3;
    let required = height
        .try_into()
        .ok()
        .and_then(|h: usize| h.checked_mul(stride))
        .and_then(|n| n.checked_add(pixel_offset))
        .ok_or(ImageError::LimitExceeded)?;
    if required > bytes.len() || pixel_offset < 14 + dib_size {
        return Err(ImageError::InvalidFormat);
    }
    let mut rgba = vec![0_u8; pixels * 4];
    let rows = height as usize;
    for y in 0..rows {
        let source_y = if top_down { y } else { rows - 1 - y };
        let row =
            &bytes[pixel_offset + source_y * stride..pixel_offset + source_y * stride + row_bytes];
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

pub fn decode_tga(bytes: &[u8]) -> Result<TextureAsset, ImageError> {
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
    let channels = match (image_type, pixel_depth) {
        (2 | 10, 24) => 3,
        (2 | 10, 32) => 4,
        (3 | 11, 8) => 1,
        _ => return Err(ImageError::UnsupportedFormat),
    };
    let pixels = validate_dimensions(width, height)?;
    let start = 18_usize
        .checked_add(id_length)
        .ok_or(ImageError::LimitExceeded)?;
    if start > bytes.len() {
        return Err(ImageError::InvalidFormat);
    }
    let decoded = decode_tga_pixels(bytes, start, pixels, channels, image_type)?;
    let rgba = expand_tga_pixels(&decoded, width, height, channels, descriptor);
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
) -> Vec<u8> {
    let width_usize = width as usize;
    let height_usize = height as usize;
    let top_origin = descriptor & 0x20 != 0;
    let right_origin = descriptor & 0x10 != 0;
    let mut rgba = vec![0_u8; width_usize * height_usize * 4];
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
            let pixel = match channels {
                1 => {
                    let gray = decoded[source_index];
                    [gray, gray, gray, 255]
                }
                3 => [
                    decoded[source_index + 2],
                    decoded[source_index + 1],
                    decoded[source_index],
                    255,
                ],
                _ => [
                    decoded[source_index + 2],
                    decoded[source_index + 1],
                    decoded[source_index],
                    decoded[source_index + 3],
                ],
            };
            rgba[destination_index..destination_index + 4].copy_from_slice(&pixel);
        }
    }
    rgba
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
}
