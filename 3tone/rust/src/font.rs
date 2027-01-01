//! Dependency-free TrueType/OpenType (glyf) font loading and glyph rasterization.
//!
//! Supports sfnt TrueType outlines (simple and composite glyphs), Unicode `cmap`
//! formats 4 and 12, horizontal metrics, and quadratic contour flattening. Glyphs are
//! rasterized into 8-bit coverage masks using deterministic 4x4 supersampling with a
//! non-zero winding rule. CFF/OTTO fonts and variable font axes are rejected explicitly.
//!
//! # Determinism
//!
//! All parsing paths are deterministic: `BTreeMap`/`BTreeSet` guarantee stable
//! ordering for kern pairs, cmap subtables, and glyph-atlas placement. No
//! `Instant`/time-dependent code exists in this module.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::assets::{AssetError, TextureAsset};

const MAX_FONT_BYTES: usize = 64 * 1024 * 1024;
const MAX_GLYPH_POINTS: usize = 100_000;
const MAX_COMPOSITE_DEPTH: usize = 8;
const CURVE_STEPS: usize = 8;
const MAX_KERN_TABLES: usize = 64;
const MAX_KERN_PAIRS: usize = 100_000;
const MAX_COMPOSITE_COMPONENTS: usize = 1024;
const MAX_RASTER_DIM: u32 = 16_384;
const MAX_IMAGE_PIXELS: u64 = 16_777_216;
const MAX_RASTER_ORIGIN: f32 = 16_777_216.0;

#[derive(Debug)]
/// Errors produced by font parsing and rasterization.
pub enum FontError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// Font data or table is malformed.
    InvalidFormat,
    /// Font format or feature is unsupported.
    UnsupportedFormat,
    /// Required sfnt table is missing.
    MissingTable,
    /// Glyph is missing or has no outline.
    MissingGlyph,
    /// Font size or atlas dimension is invalid.
    InvalidSize,
    /// Atlas texture asset error.
    Asset(AssetError),
}
impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "ошибка ввода-вывода шрифта: {error}"),
            Self::InvalidFormat => f.write_str("недопустимые данные шрифта"),
            Self::UnsupportedFormat => {
                f.write_str("неподдерживаемый формат или возможность шрифта")
            }
            Self::MissingTable => f.write_str("в шрифте отсутствует обязательная таблица"),
            Self::MissingGlyph => f.write_str("глиф отсутствует или не имеет контура"),
            Self::InvalidSize => f.write_str("размер шрифта должен быть конечным и положительным"),
            Self::Asset(error) => write!(f, "ошибка текстуры шрифта: {error}"),
        }
    }
}
impl std::error::Error for FontError {}
impl From<std::io::Error> for FontError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<AssetError> for FontError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

#[derive(Clone, Copy, Debug)]
struct TableRecord {
    offset: usize,
    length: usize,
}

/// Parsed font with lazily parsed glyph outlines. The whole file is kept in memory so
/// glyph rasterization needs no filesystem access.
pub struct Font {
    data: Vec<u8>,
    tables: BTreeMap<[u8; 4], TableRecord>,
    units_per_em: u16,
    num_glyphs: u16,
    number_of_h_metrics: u16,
    index_to_loc_format: i16,
    cmap_offset: usize,
    cmap_format: u16,
    loca_offset: usize,
    glyf_offset: usize,
    hmtx_offset: usize,
    kern: BTreeMap<(u16, u16), i16>,
}
impl fmt::Debug for Font {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Font")
            .field("units_per_em", &self.units_per_em)
            .field("num_glyphs", &self.num_glyphs)
            .finish_non_exhaustive()
    }
}

impl Font {
    /// Parse and validate a TrueType/OpenType font from bytes.
    pub fn parse(data: Vec<u8>) -> Result<Self, FontError> {
        if data.len() > MAX_FONT_BYTES || data.len() < 12 {
            return Err(if data.len() > MAX_FONT_BYTES {
                FontError::UnsupportedFormat
            } else {
                FontError::InvalidFormat
            });
        }
        let version = read_u32(&data, 0)?;
        if version == 0x4f54_544f {
            return Err(FontError::UnsupportedFormat);
        }
        if version != 0x0001_0000 && version != 0x7472_7565 {
            return Err(FontError::UnsupportedFormat);
        }
        let num_tables = read_u16(&data, 4)? as usize;
        if num_tables == 0 {
            return Err(FontError::InvalidFormat);
        }
        let mut tables = BTreeMap::new();
        for index in 0..num_tables {
            let record = 12 + index * 16;
            let tag: [u8; 4] = data
                .get(record..record + 4)
                .ok_or(FontError::InvalidFormat)?
                .try_into()
                .map_err(|_| FontError::InvalidFormat)?;
            let offset = read_u32(&data, record + 8)? as usize;
            let length = read_u32(&data, record + 12)? as usize;
            if offset
                .checked_add(length)
                .map_or(true, |end| end > data.len())
            {
                return Err(FontError::InvalidFormat);
            }
            tables.insert(tag, TableRecord { offset, length });
        }
        let table = |tag: &[u8; 4]| tables.get(tag).copied().ok_or(FontError::MissingTable);
        let head = table(b"head")?;
        let hhea = table(b"hhea")?;
        let maxp = table(b"maxp")?;
        let hmtx = table(b"hmtx")?;
        let cmap = table(b"cmap")?;
        let loca = table(b"loca")?;
        let glyf = table(b"glyf")?;
        if head.length < 54 || hhea.length < 36 || maxp.length < 6 || cmap.length < 4 {
            return Err(FontError::InvalidFormat);
        }
        let units_per_em = read_u16(&data, head.offset + 18)?;
        if units_per_em == 0 {
            return Err(FontError::InvalidFormat);
        }
        let index_to_loc_format = read_i16(&data, head.offset + 50)?;
        if index_to_loc_format != 0 && index_to_loc_format != 1 {
            return Err(FontError::UnsupportedFormat);
        }
        let num_glyphs = read_u16(&data, maxp.offset + 4)?;
        if num_glyphs == 0 {
            return Err(FontError::InvalidFormat);
        }
        let number_of_h_metrics = read_u16(&data, hhea.offset + 34)?;
        if number_of_h_metrics == 0 || hmtx.length < usize::from(number_of_h_metrics) * 4 {
            return Err(FontError::InvalidFormat);
        }
        let (cmap_offset, cmap_format) = find_cmap_subtable(&data, cmap.offset, cmap.length)?;
        let loca_entry = if index_to_loc_format == 0 { 2 } else { 4 };
        let needed = (usize::from(num_glyphs) + 1)
            .checked_mul(loca_entry)
            .ok_or(FontError::InvalidFormat)?;
        if loca.length < needed {
            return Err(FontError::InvalidFormat);
        }
        let kern = match tables.get(b"kern").copied() {
            Some(record) => parse_kern(&data, record.offset, record.length)?,
            None => BTreeMap::new(),
        };
        Ok(Self {
            data,
            tables,
            units_per_em,
            num_glyphs,
            number_of_h_metrics,
            index_to_loc_format,
            cmap_offset,
            cmap_format,
            loca_offset: loca.offset,
            glyf_offset: glyf.offset,
            hmtx_offset: hmtx.offset,
            kern,
        })
    }

    /// Load and parse a font file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, FontError> {
        let metadata = fs::metadata(path.as_ref())?;
        if metadata.len() > MAX_FONT_BYTES as u64 {
            return Err(FontError::UnsupportedFormat);
        }
        Self::parse(fs::read(path)?)
    }

    #[must_use]
    /// Return the font units per em.
    pub const fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    #[must_use]
    /// Return the number of glyphs in the font.
    pub const fn glyph_count(&self) -> u16 {
        self.num_glyphs
    }

    #[must_use]
    /// Return the length in bytes of a named sfnt table.
    pub fn table_len(&self, tag: &[u8; 4]) -> Option<usize> {
        self.tables.get(tag).map(|record| record.length)
    }

    /// Map a Unicode scalar value to a glyph index; unmapped characters return `None`.
    #[must_use]
    pub fn glyph_index(&self, ch: char) -> Option<u16> {
        let code = u32::from(ch);
        let glyph = match self.cmap_format {
            4 => {
                if code > 0xffff {
                    return None;
                }
                self.lookup_cmap4(code as u16).ok()?
            }
            12 => self.lookup_cmap12(code).ok()?,
            _ => return None,
        };
        (glyph != 0 && glyph < self.num_glyphs).then_some(glyph)
    }

    /// Advance width in font units (scale by `pixel_height / units_per_em`).
    #[must_use]
    pub fn advance_width(&self, glyph: u16) -> u16 {
        if self.number_of_h_metrics == 0 || glyph >= self.num_glyphs {
            return 0;
        }
        let metric_index = usize::from(glyph.min(self.number_of_h_metrics - 1));
        let offset = self.hmtx_offset + metric_index * 4;
        read_u16(&self.data, offset).unwrap_or(0)
    }

    /// Horizontal kerning adjustment in font units for an adjacent glyph pair.
    ///
    /// Missing pairs return `0`. Only `kern` version 0 format 0 horizontal subtables are
    /// loaded; unsupported versions/formats are ignored.
    #[must_use]
    pub fn kerning(&self, left: u16, right: u16) -> i16 {
        self.kern.get(&(left, right)).copied().unwrap_or(0)
    }

    /// Horizontal kerning adjustment in pixels at `font_size` (em size).
    ///
    /// Returns `0.0` for non-finite, non-positive, or out-of-range sizes (the same
    /// `0 < font_size <= 1024` contract as rasterization).
    #[must_use]
    pub fn kerning_scaled(&self, left: u16, right: u16, font_size: f32) -> f32 {
        if !font_size.is_finite() || font_size <= 0.0 || font_size > 1024.0 {
            return 0.0;
        }
        let value = f32::from(self.kerning(left, right)) * font_size / f32::from(self.units_per_em);
        if value.is_finite() {
            value
        } else {
            0.0
        }
    }

    /// Rasterize a character into an alpha coverage mask at `pixel_height` (em size).
    pub fn rasterize(&self, ch: char, pixel_height: f32) -> Result<GlyphBitmap, FontError> {
        let glyph = self.glyph_index(ch).ok_or(FontError::MissingGlyph)?;
        self.rasterize_glyph(glyph, pixel_height)
    }

    /// Rasterize a glyph id into an alpha coverage mask at `pixel_height` (em size).
    pub fn rasterize_glyph(&self, glyph: u16, pixel_height: f32) -> Result<GlyphBitmap, FontError> {
        if !pixel_height.is_finite() || pixel_height <= 0.0 || pixel_height > 1024.0 {
            return Err(FontError::InvalidSize);
        }
        if glyph >= self.num_glyphs {
            return Err(FontError::MissingGlyph);
        }
        let scale = pixel_height / f32::from(self.units_per_em);
        let advance = f32::from(self.advance_width(glyph)) * scale;
        let points = self.glyph_points(glyph, 0)?;
        if points.is_empty() {
            return Ok(GlyphBitmap {
                width: 0,
                height: 0,
                left: 0,
                top: 0,
                advance,
                coverage: Vec::new(),
            });
        }
        rasterize_points(&points, scale, advance)
    }

    /// Render a single line of text into an RGBA8 texture using the given straight color.
    pub fn render_text(
        &self,
        text: &str,
        pixel_height: f32,
        color: [u8; 4],
    ) -> Result<TextureAsset, FontError> {
        if !pixel_height.is_finite() || pixel_height <= 0.0 || pixel_height > 1024.0 {
            return Err(FontError::InvalidSize);
        }
        let mut pen = 0.0_f32;
        let mut glyphs = Vec::new();
        let mut previous: Option<u16> = None;
        for ch in text.chars() {
            if matches!(ch, '\n' | '\r') {
                return Err(FontError::UnsupportedFormat);
            }
            if let Some(glyph) = self.glyph_index(ch) {
                if ch != ' ' {
                    if let Some(left) = previous {
                        pen += self.kerning_scaled(left, glyph, pixel_height);
                    }
                }
                let bitmap = self.rasterize_glyph(glyph, pixel_height)?;
                let origin = pen;
                pen += bitmap.advance;
                glyphs.push((origin, bitmap));
                previous = if ch == ' ' { None } else { Some(glyph) };
            } else {
                pen += pixel_height * 0.5;
                previous = None;
            }
        }
        let min_x = glyphs
            .iter()
            .map(|(origin, bitmap)| origin + bitmap.left as f32)
            .fold(f32::INFINITY, f32::min);
        let max_x = glyphs
            .iter()
            .map(|(origin, bitmap)| origin + bitmap.left as f32 + bitmap.width as f32)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = glyphs
            .iter()
            .map(|(_, bitmap)| bitmap.top - bitmap.height as i32)
            .min()
            .unwrap_or(0);
        let max_y = glyphs
            .iter()
            .map(|(_, bitmap)| bitmap.top)
            .max()
            .unwrap_or(0);
        let (left, width, height) = if glyphs.is_empty() {
            (0_i32, 1_u32, 1_u32)
        } else {
            if !min_x.is_finite() || !max_x.is_finite() {
                return Err(FontError::InvalidSize);
            }
            let left_f = min_x.floor();
            let right_f = max_x.ceil();
            let width_f = (right_f - left_f).max(1.0);
            if !left_f.is_finite()
                || !right_f.is_finite()
                || !width_f.is_finite()
                || left_f.abs() > MAX_RASTER_ORIGIN
                || right_f.abs() > MAX_RASTER_ORIGIN
                || width_f > MAX_RASTER_DIM as f32
            {
                return Err(FontError::InvalidSize);
            }
            let height_span = (i64::from(max_y) - i64::from(min_y)).max(1);
            if height_span > i64::from(MAX_RASTER_DIM) {
                return Err(FontError::InvalidSize);
            }
            (left_f as i32, width_f as u32, height_span as u32)
        };
        let pixels = u64::from(width) * u64::from(height);
        if pixels > MAX_IMAGE_PIXELS {
            return Err(FontError::InvalidSize);
        }
        let mut rgba = vec![0_u8; pixels as usize * 4];
        for (origin, bitmap) in &glyphs {
            let dest_x = (origin + bitmap.left as f32).round() as i32 - left;
            let dest_y = max_y - bitmap.top;
            for y in 0..bitmap.height as i32 {
                let ty = dest_y + y;
                if ty < 0 || ty >= height as i32 {
                    continue;
                }
                for x in 0..bitmap.width as i32 {
                    let tx = dest_x + x;
                    if tx < 0 || tx >= width as i32 {
                        continue;
                    }
                    let coverage = bitmap.coverage[(y * bitmap.width as i32 + x) as usize];
                    if coverage == 0 {
                        continue;
                    }
                    let alpha = ((u16::from(coverage) * u16::from(color[3])) / 255) as u8;
                    let offset = ((ty * width as i32 + tx) * 4) as usize;
                    rgba[offset] = color[0];
                    rgba[offset + 1] = color[1];
                    rgba[offset + 2] = color[2];
                    rgba[offset + 3] = alpha;
                }
            }
        }
        Ok(TextureAsset::new(width, height, rgba)?)
    }

    fn lookup_cmap4(&self, code: u16) -> Result<u16, FontError> {
        let base = self.cmap_offset;
        let seg_count_x2 = read_u16(&self.data, base + 6)?;
        if seg_count_x2 == 0 || seg_count_x2 % 2 != 0 {
            return Err(FontError::InvalidFormat);
        }
        let seg_count = usize::from(seg_count_x2 / 2);
        let end_codes = base + 14;
        let start_codes = end_codes + seg_count * 2 + 2;
        let deltas = start_codes + seg_count * 2;
        let range_offsets = deltas + seg_count * 2;
        for segment in 0..seg_count {
            let end = read_u16(&self.data, end_codes + segment * 2)?;
            if code > end {
                continue;
            }
            let start = read_u16(&self.data, start_codes + segment * 2)?;
            if code < start {
                return Ok(0);
            }
            let delta = read_i16(&self.data, deltas + segment * 2)?;
            let range_offset = read_u16(&self.data, range_offsets + segment * 2)?;
            if range_offset == 0 {
                return Ok(code.wrapping_add(delta as u16));
            }
            let glyph_pos = range_offsets
                + segment * 2
                + usize::from(range_offset)
                + usize::from(code - start) * 2;
            let glyph = read_u16(&self.data, glyph_pos)?;
            if glyph == 0 {
                return Ok(0);
            }
            return Ok(glyph.wrapping_add(delta as u16));
        }
        Ok(0)
    }

    fn lookup_cmap12(&self, code: u32) -> Result<u16, FontError> {
        let base = self.cmap_offset;
        let groups = read_u32(&self.data, base + 12)? as usize;
        let mut low = 0_usize;
        let mut high = groups;
        while low < high {
            let mid = low + (high - low) / 2;
            let record = base
                .checked_add(16)
                .and_then(|value| {
                    mid.checked_mul(12)
                        .and_then(|offset| value.checked_add(offset))
                })
                .ok_or(FontError::InvalidFormat)?;
            let start = read_u32(&self.data, record)?;
            let end = read_u32(&self.data, record + 4)?;
            if code < start {
                high = mid;
            } else if code > end {
                low = mid + 1;
            } else {
                let glyph = read_u32(&self.data, record + 8)?
                    .checked_add(code - start)
                    .ok_or(FontError::InvalidFormat)?;
                return u16::try_from(glyph).map_err(|_| FontError::InvalidFormat);
            }
        }
        Ok(0)
    }

    fn glyph_points(&self, glyph: u16, depth: usize) -> Result<Vec<GlyphPoint>, FontError> {
        if depth > MAX_COMPOSITE_DEPTH {
            return Err(FontError::InvalidFormat);
        }
        let (start, end) = self.glyph_range(glyph)?;
        if start == end {
            return Ok(Vec::new());
        }
        if start > end {
            return Err(FontError::InvalidFormat);
        }
        let absolute_start = self
            .glyf_offset
            .checked_add(start)
            .ok_or(FontError::InvalidFormat)?;
        let absolute_end = self
            .glyf_offset
            .checked_add(end)
            .ok_or(FontError::InvalidFormat)?;
        let data = self
            .data
            .get(absolute_start..absolute_end)
            .ok_or(FontError::InvalidFormat)?;
        if data.len() < 10 {
            return Err(FontError::InvalidFormat);
        }
        let contours = read_i16(data, 0)?;
        if contours >= 0 {
            parse_simple_glyph(data, contours as usize)
        } else {
            self.parse_composite_glyph(data, depth)
        }
    }

    fn glyph_range(&self, glyph: u16) -> Result<(usize, usize), FontError> {
        let entry = usize::from(glyph);
        let read_offset = |index: usize| -> Result<usize, FontError> {
            let position =
                self.loca_offset + index * if self.index_to_loc_format == 0 { 2 } else { 4 };
            if self.index_to_loc_format == 0 {
                Ok(usize::from(read_u16(&self.data, position)?) * 2)
            } else {
                Ok(read_u32(&self.data, position)? as usize)
            }
        };
        Ok((read_offset(entry)?, read_offset(entry + 1)?))
    }

    fn parse_composite_glyph(
        &self,
        data: &[u8],
        depth: usize,
    ) -> Result<Vec<GlyphPoint>, FontError> {
        let mut offset = 10;
        let mut components = 0_usize;
        let mut result = Vec::new();
        loop {
            components = components.checked_add(1).ok_or(FontError::InvalidFormat)?;
            if components > MAX_COMPOSITE_COMPONENTS {
                return Err(FontError::InvalidFormat);
            }
            let flags = read_u16(data, offset)?;
            let glyph = read_u16(data, offset + 2)?;
            offset += 4;
            if flags & 0x0002 == 0 {
                return Err(FontError::UnsupportedFormat);
            }
            let (dx, dy) = if flags & 0x0001 != 0 {
                let x = read_i16(data, offset)?;
                let y = read_i16(data, offset + 2)?;
                offset += 4;
                (x, y)
            } else {
                let x = i16::from(*data.get(offset).ok_or(FontError::InvalidFormat)?);
                let y = i16::from(*data.get(offset + 1).ok_or(FontError::InvalidFormat)?);
                offset += 2;
                (x, y)
            };
            let (scale_x, scale_y, skew) = if flags & 0x0008 != 0 {
                let s = read_f2dot14(data, offset)?;
                offset += 2;
                (s, s, 0.0)
            } else if flags & 0x0040 != 0 {
                let sx = read_f2dot14(data, offset)?;
                let sy = read_f2dot14(data, offset + 2)?;
                offset += 4;
                (sx, sy, 0.0)
            } else if flags & 0x0080 != 0 {
                let sx = read_f2dot14(data, offset)?;
                let skew = read_f2dot14(data, offset + 2)?;
                let skew_y = read_f2dot14(data, offset + 4)?;
                let sy = read_f2dot14(data, offset + 6)?;
                offset += 8;
                (sx, sy, skew + skew_y)
            } else {
                (1.0, 1.0, 0.0)
            };
            let child = self.glyph_points(glyph, depth + 1)?;
            if result
                .len()
                .checked_add(child.len())
                .map_or(true, |total| total > MAX_GLYPH_POINTS)
            {
                return Err(FontError::InvalidFormat);
            }
            for point in child {
                if is_contour_sentinel(&point) {
                    result.push(point);
                    continue;
                }
                let x = point.x as f32 * scale_x + point.y as f32 * skew + f32::from(dx);
                let y = point.y as f32 * scale_y + f32::from(dy);
                result.push(GlyphPoint {
                    x: x.round() as i32,
                    y: y.round() as i32,
                    on_curve: point.on_curve,
                });
            }
            if flags & 0x0020 == 0 {
                break;
            }
        }
        Ok(result)
    }
}

/// One packed glyph rectangle inside a [`FontAtlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasGlyph {
    /// Character mapped to this glyph.
    pub ch: char,
    /// Left pixel coordinate in the atlas.
    pub x: u32,
    /// Top pixel coordinate in the atlas.
    pub y: u32,
    /// Glyph bitmap width in pixels.
    pub width: u32,
    /// Glyph bitmap height in pixels.
    pub height: u32,
    /// Horizontal offset from pen position in pixels.
    pub left: i32,
    /// Vertical offset above baseline in pixels.
    pub top: i32,
    /// Advance width in pixels.
    pub advance: f32,
}

/// Packed single-page atlas of rendered glyph coverage masks. The texture is RGBA8
/// with white RGB and coverage in the alpha channel so it can be tinted when drawn.
#[derive(Clone, Debug)]
pub struct FontAtlas {
    /// Font size in pixels used to render the atlas.
    pub font_size: f32,
    /// Atlas width in pixels.
    pub width: u32,
    /// Atlas height in pixels.
    pub height: u32,
    /// Glyph metrics keyed by character.
    pub glyphs: BTreeMap<char, AtlasGlyph>,
    /// RGBA8 atlas texture with coverage in alpha.
    pub texture: TextureAsset,
}

struct AtlasPlacement {
    ch: char,
    x: u32,
    y: u32,
    bitmap: GlyphBitmap,
}

impl Font {
    /// Rasterize and shelf-pack the requested characters into one RGBA8 atlas page.
    ///
    /// Characters are deduplicated and packed in Unicode order for deterministic output.
    /// Space-like empty glyphs still contribute advance metrics with a zero-size rect.
    pub fn build_atlas(
        &self,
        font_size: f32,
        chars: &str,
        max_width: u32,
    ) -> Result<FontAtlas, FontError> {
        if !font_size.is_finite() || font_size <= 0.0 || font_size > 1024.0 {
            return Err(FontError::InvalidSize);
        }
        if max_width == 0 || max_width > 4096 {
            return Err(FontError::InvalidSize);
        }
        let mut unique = std::collections::BTreeSet::new();
        for ch in chars.chars() {
            if !matches!(ch, '\n' | '\r') {
                unique.insert(ch);
            }
        }
        let mut placements = Vec::new();
        let mut cursor_x = 0_u32;
        let mut cursor_y = 0_u32;
        let mut row_height = 0_u32;
        let mut used_width = 0_u32;
        for ch in unique {
            let glyph = self.glyph_index(ch).ok_or(FontError::MissingGlyph)?;
            let bitmap = self.rasterize_glyph(glyph, font_size)?;
            if bitmap.width > max_width {
                return Err(FontError::InvalidSize);
            }
            let w = bitmap.width;
            let h = bitmap.height;
            if cursor_x > 0 && cursor_x + w > max_width {
                cursor_x = 0;
                cursor_y = cursor_y
                    .checked_add(row_height + 1)
                    .ok_or(FontError::InvalidSize)?;
                row_height = 0;
            }
            if w > 0 && h > 0 {
                let next_width = cursor_x.saturating_add(w);
                used_width = used_width.max(next_width);
                row_height = row_height.max(h);
                placements.push(AtlasPlacement {
                    ch,
                    x: cursor_x,
                    y: cursor_y,
                    bitmap,
                });
                cursor_x = cursor_x.checked_add(w + 1).ok_or(FontError::InvalidSize)?;
            } else {
                placements.push(AtlasPlacement {
                    ch,
                    x: cursor_x,
                    y: cursor_y,
                    bitmap,
                });
            }
        }
        let height = cursor_y
            .checked_add(row_height)
            .ok_or(FontError::InvalidSize)?
            .max(1);
        let width = used_width.max(1);
        if width > 4096 || height > 4096 || u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS
        {
            return Err(FontError::InvalidSize);
        }
        let mut rgba = vec![0_u8; (u64::from(width) * u64::from(height) * 4) as usize];
        let mut glyphs = BTreeMap::new();
        for placement in placements {
            let bitmap = placement.bitmap;
            for y in 0..bitmap.height {
                for x in 0..bitmap.width {
                    let coverage = bitmap.coverage[(y * bitmap.width + x) as usize];
                    if coverage == 0 {
                        continue;
                    }
                    let offset = (((placement.y + y) * width + placement.x + x) * 4) as usize;
                    rgba[offset] = 255;
                    rgba[offset + 1] = 255;
                    rgba[offset + 2] = 255;
                    rgba[offset + 3] = coverage;
                }
            }
            glyphs.insert(
                placement.ch,
                AtlasGlyph {
                    ch: placement.ch,
                    x: placement.x,
                    y: placement.y,
                    width: bitmap.width,
                    height: bitmap.height,
                    left: bitmap.left,
                    top: bitmap.top,
                    advance: bitmap.advance,
                },
            );
        }
        let texture = TextureAsset::new(width, height, rgba)?;
        Ok(FontAtlas {
            font_size,
            width,
            height,
            glyphs,
            texture,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct GlyphPoint {
    x: i32,
    y: i32,
    on_curve: bool,
}

#[derive(Clone, Copy, Debug)]
struct ContourPoint {
    x: f32,
    y: f32,
    on_curve: bool,
}

/// Rasterized glyph coverage bitmap (`coverage` is row-major alpha, top-down).
#[derive(Clone, Debug, PartialEq)]
pub struct GlyphBitmap {
    /// Bitmap width in pixels.
    pub width: u32,
    /// Bitmap height in pixels.
    pub height: u32,
    /// Horizontal offset of the left bitmap edge from the pen position, in pixels.
    pub left: i32,
    /// Vertical offset of the top bitmap edge above the baseline, in pixels.
    pub top: i32,
    /// Advance width in pixels.
    pub advance: f32,
    /// Row-major alpha coverage mask, top-down.
    pub coverage: Vec<u8>,
}
impl GlyphBitmap {
    /// Expand the coverage mask into straight-alpha RGBA8 pixels with the given colour.
    #[must_use]
    pub fn to_rgba(&self, color: [u8; 4]) -> Vec<u8> {
        let mut rgba = Vec::with_capacity(self.coverage.len() * 4);
        for &coverage in &self.coverage {
            let alpha = ((u16::from(coverage) * u16::from(color[3])) / 255) as u8;
            rgba.extend_from_slice(&[color[0], color[1], color[2], alpha]);
        }
        rgba
    }
}

fn read_simple_glyph_axis(
    data: &[u8],
    flags: &[u8],
    mut offset: usize,
    short_flag: u8,
    same_or_positive_flag: u8,
) -> Result<(Vec<i32>, usize), FontError> {
    let mut coordinate = 0_i32;
    let mut values = Vec::with_capacity(flags.len());
    for &flag in flags {
        let delta = if flag & short_flag != 0 {
            let value = i32::from(*data.get(offset).ok_or(FontError::InvalidFormat)?);
            offset += 1;
            if flag & same_or_positive_flag != 0 {
                value
            } else {
                -value
            }
        } else if flag & same_or_positive_flag != 0 {
            0
        } else {
            let value = i32::from(read_i16(data, offset)?);
            offset += 2;
            value
        };
        coordinate = coordinate
            .checked_add(delta)
            .ok_or(FontError::InvalidFormat)?;
        values.push(coordinate);
    }
    Ok((values, offset))
}

fn parse_simple_glyph(data: &[u8], contours: usize) -> Result<Vec<GlyphPoint>, FontError> {
    if contours == 0 {
        return Ok(Vec::new());
    }
    let mut offset = 10;
    let mut end_points = Vec::with_capacity(contours);
    let mut previous_end = None;
    for _ in 0..contours {
        let end = usize::from(read_u16(data, offset)?);
        if matches!(previous_end, Some(previous) if end <= previous) {
            return Err(FontError::InvalidFormat);
        }
        previous_end = Some(end);
        end_points.push(end);
        offset += 2;
    }
    let point_count = end_points
        .last()
        .copied()
        .ok_or(FontError::InvalidFormat)?
        .checked_add(1)
        .ok_or(FontError::InvalidFormat)?;
    if point_count > MAX_GLYPH_POINTS {
        return Err(FontError::InvalidFormat);
    }
    let instruction_length = usize::from(read_u16(data, offset)?);
    offset = offset
        .checked_add(2)
        .and_then(|value| value.checked_add(instruction_length))
        .ok_or(FontError::InvalidFormat)?;
    if offset > data.len() {
        return Err(FontError::InvalidFormat);
    }
    let mut flags = Vec::with_capacity(point_count);
    while flags.len() < point_count {
        let flag = *data.get(offset).ok_or(FontError::InvalidFormat)?;
        offset += 1;
        flags.push(flag);
        if flag & 0x08 != 0 {
            let repeat = usize::from(*data.get(offset).ok_or(FontError::InvalidFormat)?);
            offset += 1;
            if flags.len() + repeat > point_count {
                return Err(FontError::InvalidFormat);
            }
            for _ in 0..repeat {
                flags.push(flag);
            }
        }
    }
    let (xs, offset) = read_simple_glyph_axis(data, &flags, offset, 0x02, 0x10)?;
    let (ys, _) = read_simple_glyph_axis(data, &flags, offset, 0x04, 0x20)?;
    let mut points = Vec::with_capacity(point_count + contours);
    let mut contour = 0;
    for index in 0..point_count {
        points.push(GlyphPoint {
            x: xs[index],
            y: ys[index],
            on_curve: flags[index] & 0x01 != 0,
        });
        if index == end_points[contour] {
            points.push(contour_sentinel());
            contour += 1;
        }
    }
    Ok(points)
}

fn contour_sentinel() -> GlyphPoint {
    GlyphPoint {
        x: i32::MIN,
        y: i32::MIN,
        on_curve: false,
    }
}
fn is_contour_sentinel(point: &GlyphPoint) -> bool {
    point.x == i32::MIN && point.y == i32::MIN
}

struct FlatContours {
    edges: Vec<(f32, f32, f32, f32)>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

fn flatten_contours(points: &[GlyphPoint], scale: f32) -> FlatContours {
    let contours = split_contours(points);
    let mut flat = FlatContours {
        edges: Vec::new(),
        min_x: f32::INFINITY,
        max_x: f32::NEG_INFINITY,
        min_y: f32::INFINITY,
        max_y: f32::NEG_INFINITY,
    };
    for contour in contours {
        let expanded = insert_implied_points(contour);
        if expanded.len() < 2 {
            continue;
        }
        let start = expanded
            .iter()
            .position(|point| point.on_curve)
            .unwrap_or(0);
        let mut current = expanded[start];
        let count = expanded.len();
        let mut index = 0;
        while index < count {
            let next = expanded[(start + index + 1) % count];
            if next.on_curve {
                add_edge(&mut flat, current, next, scale);
                current = next;
                index += 1;
            } else {
                let after = expanded[(start + index + 2) % count];
                add_quadratic(&mut flat, current, next, after, scale);
                current = after;
                index += 2;
            }
        }
    }
    flat
}

fn split_contours(points: &[GlyphPoint]) -> Vec<Vec<ContourPoint>> {
    let mut contours = Vec::new();
    let mut current = Vec::new();
    for point in points {
        if is_contour_sentinel(point) {
            if !current.is_empty() {
                contours.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ContourPoint {
                x: point.x as f32,
                y: point.y as f32,
                on_curve: point.on_curve,
            });
        }
    }
    if !current.is_empty() {
        contours.push(current);
    }
    contours
}

fn insert_implied_points(contour: Vec<ContourPoint>) -> Vec<ContourPoint> {
    let count = contour.len();
    if count == 0 {
        return contour;
    }
    let mut expanded = Vec::with_capacity(count * 2);
    for index in 0..count {
        let point = contour[index];
        expanded.push(point);
        let next = contour[(index + 1) % count];
        if !point.on_curve && !next.on_curve {
            expanded.push(ContourPoint {
                x: (point.x + next.x) * 0.5,
                y: (point.y + next.y) * 0.5,
                on_curve: true,
            });
        }
    }
    expanded
}

fn add_edge(flat: &mut FlatContours, from: ContourPoint, to: ContourPoint, scale: f32) {
    let x0 = from.x * scale;
    let y0 = from.y * scale;
    let x1 = to.x * scale;
    let y1 = to.y * scale;
    flat.min_x = flat.min_x.min(x0).min(x1);
    flat.max_x = flat.max_x.max(x0).max(x1);
    flat.min_y = flat.min_y.min(y0).min(y1);
    flat.max_y = flat.max_y.max(y0).max(y1);
    flat.edges.push((x0, y0, x1, y1));
}

fn add_quadratic(
    flat: &mut FlatContours,
    from: ContourPoint,
    control: ContourPoint,
    to: ContourPoint,
    scale: f32,
) {
    let mut previous = ContourPoint {
        x: from.x,
        y: from.y,
        on_curve: true,
    };
    for step in 1..=CURVE_STEPS {
        let t = step as f32 / CURVE_STEPS as f32;
        let inverse = 1.0 - t;
        let x = inverse * inverse * from.x + 2.0 * inverse * t * control.x + t * t * to.x;
        let y = inverse * inverse * from.y + 2.0 * inverse * t * control.y + t * t * to.y;
        let next = ContourPoint {
            x,
            y,
            on_curve: true,
        };
        add_edge(flat, previous, next, scale);
        previous = next;
    }
}

fn rasterize_points(
    points: &[GlyphPoint],
    scale: f32,
    advance: f32,
) -> Result<GlyphBitmap, FontError> {
    let flat = flatten_contours(points, scale);
    if flat.edges.is_empty() {
        return Ok(GlyphBitmap {
            width: 0,
            height: 0,
            left: 0,
            top: 0,
            advance,
            coverage: Vec::new(),
        });
    }
    let left_f = flat.min_x.floor();
    let right_f = flat.max_x.ceil();
    let bottom_f = flat.min_y.floor();
    let top_f = flat.max_y.ceil();
    if !left_f.is_finite()
        || !right_f.is_finite()
        || !bottom_f.is_finite()
        || !top_f.is_finite()
        || !advance.is_finite()
        || left_f.abs() > MAX_RASTER_ORIGIN
        || right_f.abs() > MAX_RASTER_ORIGIN
        || bottom_f.abs() > MAX_RASTER_ORIGIN
        || top_f.abs() > MAX_RASTER_ORIGIN
    {
        return Err(FontError::InvalidSize);
    }
    let width_f = (right_f - left_f).max(1.0);
    let height_f = (top_f - bottom_f).max(1.0);
    if !width_f.is_finite()
        || !height_f.is_finite()
        || width_f > MAX_RASTER_DIM as f32
        || height_f > MAX_RASTER_DIM as f32
    {
        return Err(FontError::InvalidSize);
    }
    let left = left_f as i32;
    let top = top_f as i32;
    let width = width_f as u32;
    let height = height_f as u32;
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > MAX_IMAGE_PIXELS {
        return Err(FontError::InvalidSize);
    }
    let mut coverage = vec![0_u8; pixels as usize];
    let samples = 16_i32;
    for py in 0..height as i32 {
        for px in 0..width as i32 {
            let mut hits = 0_i32;
            for sy in 0..4 {
                let y = top as f32 - (py as f32 + (sy as f32 + 0.5) / 4.0);
                for sx in 0..4 {
                    let x = left as f32 + px as f32 + (sx as f32 + 0.5) / 4.0;
                    if inside(&flat.edges, x, y) {
                        hits += 1;
                    }
                }
            }
            coverage[(py as u32 * width + px as u32) as usize] =
                ((hits * 255 + samples / 2) / samples) as u8;
        }
    }
    Ok(GlyphBitmap {
        width,
        height,
        left,
        top,
        advance,
        coverage,
    })
}

fn inside(edges: &[(f32, f32, f32, f32)], x: f32, y: f32) -> bool {
    let mut winding = 0_i32;
    for &(x0, y0, x1, y1) in edges {
        if (y0 <= y) != (y1 <= y) {
            let intersection = x0 + (y - y0) * (x1 - x0) / (y1 - y0);
            if intersection > x {
                if y1 > y0 {
                    winding += 1;
                } else {
                    winding -= 1;
                }
            }
        }
    }
    winding != 0
}

fn find_cmap_subtable(data: &[u8], cmap: usize, length: usize) -> Result<(usize, u16), FontError> {
    let table_end = cmap.checked_add(length).ok_or(FontError::InvalidFormat)?;
    if table_end > data.len() || length < 4 {
        return Err(FontError::InvalidFormat);
    }
    let count = usize::from(read_u16(data, cmap + 2)?);
    let mut best: Option<(u8, usize, u16)> = None;
    for index in 0..count {
        let record = cmap
            .checked_add(4)
            .and_then(|value| {
                index
                    .checked_mul(8)
                    .and_then(|offset| value.checked_add(offset))
            })
            .ok_or(FontError::InvalidFormat)?;
        let record_end = record.checked_add(8).ok_or(FontError::InvalidFormat)?;
        if record_end > table_end {
            return Err(FontError::InvalidFormat);
        }
        let platform = read_u16(data, record)?;
        let encoding = read_u16(data, record + 2)?;
        let offset = read_u32(data, record + 4)? as usize;
        let subtable = cmap.checked_add(offset).ok_or(FontError::InvalidFormat)?;
        if subtable.checked_add(2).map_or(true, |end| end > table_end) {
            continue;
        }
        let format = read_u16(data, subtable)?;
        let priority = match (format, platform, encoding) {
            (12, 3, 10) | (12, 0, 4 | 6) => 4,
            (4, 3, 1) => 3,
            (12, _, _) | (4, 0, _) => 2,
            (4, _, _) => 1,
            _ => continue,
        };
        if best.map_or(true, |(best_priority, _, _)| priority > best_priority) {
            best = Some((priority, subtable, format));
        }
    }
    let (_, offset, format) = best.ok_or(FontError::UnsupportedFormat)?;
    match format {
        4 => {
            let header_end = offset.checked_add(14).ok_or(FontError::InvalidFormat)?;
            if header_end > table_end {
                return Err(FontError::InvalidFormat);
            }
            let declared = usize::from(read_u16(data, offset + 2)?);
            let seg_count_x2 = read_u16(data, offset + 6)?;
            if declared < 14 || seg_count_x2 == 0 || seg_count_x2 % 2 != 0 {
                return Err(FontError::InvalidFormat);
            }
            let seg_count = usize::from(seg_count_x2 / 2);
            let required = seg_count
                .checked_mul(8)
                .and_then(|value| value.checked_add(16))
                .ok_or(FontError::InvalidFormat)?;
            if declared < required
                || offset
                    .checked_add(declared)
                    .map_or(true, |end| end > table_end)
            {
                return Err(FontError::InvalidFormat);
            }
        }
        12 => {
            let header_end = offset.checked_add(16).ok_or(FontError::InvalidFormat)?;
            if header_end > table_end {
                return Err(FontError::InvalidFormat);
            }
            let declared = read_u32(data, offset + 4)? as usize;
            if declared < 16 {
                return Err(FontError::InvalidFormat);
            }
            let groups = read_u32(data, offset + 12)? as usize;
            let required = groups
                .checked_mul(12)
                .and_then(|value| value.checked_add(16))
                .ok_or(FontError::InvalidFormat)?;
            if declared < required
                || offset
                    .checked_add(declared)
                    .map_or(true, |end| end > table_end)
            {
                return Err(FontError::InvalidFormat);
            }
        }
        _ => return Err(FontError::UnsupportedFormat),
    }
    Ok((offset, format))
}

fn parse_kern(
    data: &[u8],
    offset: usize,
    length: usize,
) -> Result<BTreeMap<(u16, u16), i16>, FontError> {
    let table_end = offset.checked_add(length).ok_or(FontError::InvalidFormat)?;
    if table_end > data.len() || length < 4 {
        return Err(FontError::InvalidFormat);
    }
    let version = read_u16(data, offset)?;
    if version != 0 {
        return Ok(BTreeMap::new());
    }
    let num_tables = usize::from(read_u16(data, offset + 2)?);
    if num_tables > MAX_KERN_TABLES {
        return Err(FontError::InvalidFormat);
    }
    let mut pairs = BTreeMap::new();
    let mut cursor = offset.checked_add(4).ok_or(FontError::InvalidFormat)?;
    for _ in 0..num_tables {
        let header_end = cursor.checked_add(6).ok_or(FontError::InvalidFormat)?;
        if header_end > table_end {
            return Err(FontError::InvalidFormat);
        }
        let sub_length = usize::from(read_u16(data, cursor + 2)?);
        if sub_length < 6 {
            return Err(FontError::InvalidFormat);
        }
        let sub_end = cursor
            .checked_add(sub_length)
            .ok_or(FontError::InvalidFormat)?;
        if sub_end > table_end {
            return Err(FontError::InvalidFormat);
        }
        let coverage = read_u16(data, cursor + 4)?;
        let format = coverage >> 8;
        let horizontal = coverage & 0x0001 != 0;
        let unsupported = coverage & 0x0006 != 0;
        if format == 0 && horizontal && !unsupported {
            let body = header_end;
            let body_end = body.checked_add(8).ok_or(FontError::InvalidFormat)?;
            if body_end > sub_end {
                return Err(FontError::InvalidFormat);
            }
            let pair_count = usize::from(read_u16(data, body)?);
            let pair_bytes = pair_count.checked_mul(6).ok_or(FontError::InvalidFormat)?;
            let needed = body_end
                .checked_add(pair_bytes)
                .ok_or(FontError::InvalidFormat)?;
            if needed > sub_end {
                return Err(FontError::InvalidFormat);
            }
            if pairs
                .len()
                .checked_add(pair_count)
                .map_or(true, |total| total > MAX_KERN_PAIRS)
            {
                return Err(FontError::InvalidFormat);
            }
            let mut position = body_end;
            for _ in 0..pair_count {
                let left = read_u16(data, position)?;
                let right = read_u16(data, position + 2)?;
                let value = read_i16(data, position + 4)?;
                // Deterministic storage; a later subtable pair replaces an earlier one.
                pairs.insert((left, right), value);
                position += 6;
            }
        }
        cursor = sub_end;
    }
    Ok(pairs)
}

fn read_u16(data: &[u8], offset: usize) -> Result<u16, FontError> {
    let end = offset.checked_add(2).ok_or(FontError::InvalidFormat)?;
    let bytes = data.get(offset..end).ok_or(FontError::InvalidFormat)?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}
fn read_i16(data: &[u8], offset: usize) -> Result<i16, FontError> {
    Ok(read_u16(data, offset)? as i16)
}
fn read_u32(data: &[u8], offset: usize) -> Result<u32, FontError> {
    let end = offset.checked_add(4).ok_or(FontError::InvalidFormat)?;
    let bytes = data.get(offset..end).ok_or(FontError::InvalidFormat)?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}
fn read_f2dot14(data: &[u8], offset: usize) -> Result<f32, FontError> {
    Ok(f32::from(read_i16(data, offset)?) / 16_384.0)
}

#[cfg(test)]
pub(crate) mod test_support {
    pub(crate) fn push_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_be_bytes());
    }
    pub(crate) fn push_i16(out: &mut Vec<u8>, value: i16) {
        out.extend_from_slice(&value.to_be_bytes());
    }
    pub(crate) fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    /// Build a version 0 `kern` table with a single horizontal format 0 subtable.
    pub(crate) fn build_kern_format0(pairs: &[(u16, u16, i16)]) -> Vec<u8> {
        let sub_length =
            u16::try_from(14 + pairs.len() * 6).expect("synthetic kern subtable length fits u16");
        let pair_count = u16::try_from(pairs.len()).expect("synthetic kern pair count fits u16");
        let mut out = Vec::new();
        push_u16(&mut out, 0); // version
        push_u16(&mut out, 1); // nTables
        push_u16(&mut out, 0); // subtable version
        push_u16(&mut out, sub_length);
        push_u16(&mut out, 0x0001); // horizontal, format 0
        push_u16(&mut out, pair_count); // nPairs
        push_u16(&mut out, 0); // searchRange
        push_u16(&mut out, 0); // entrySelector
        push_u16(&mut out, 0); // rangeShift
        for &(left, right, value) in pairs {
            push_u16(&mut out, left);
            push_u16(&mut out, right);
            push_i16(&mut out, value);
        }
        out
    }

    /// Build a 4-glyph synthetic font mapping `' '`->3, `'A'`->1, `'V'`->2.
    /// Advances are 500/600/300/250 `FUnits` with 1000 units per em.
    pub(crate) fn build_font_with_kern(kern: Option<&[u8]>) -> Vec<u8> {
        let mut glyph = Vec::new();
        push_i16(&mut glyph, 1);
        push_i16(&mut glyph, 0);
        push_i16(&mut glyph, 0);
        push_i16(&mut glyph, 500);
        push_i16(&mut glyph, 1000);
        push_u16(&mut glyph, 3);
        push_u16(&mut glyph, 0);
        glyph.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        for delta in [0_i16, 500, 0, -500] {
            push_i16(&mut glyph, delta);
        }
        for delta in [0_i16, 0, 1000, 0] {
            push_i16(&mut glyph, delta);
        }
        let glyph_len = glyph.len() as u32;
        let mut glyf = glyph.clone();
        glyf.extend_from_slice(&glyph);

        let mut head = vec![0_u8; 54];
        head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
        head[50..52].copy_from_slice(&1_i16.to_be_bytes());

        let mut hhea = vec![0_u8; 36];
        hhea[34..36].copy_from_slice(&4_u16.to_be_bytes());

        let mut maxp = vec![0_u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000_u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&4_u16.to_be_bytes());

        let mut hmtx = Vec::new();
        for (advance, lsb) in [(500_u16, 0_i16), (600, 0), (300, 0), (250, 0)] {
            push_u16(&mut hmtx, advance);
            push_i16(&mut hmtx, lsb);
        }

        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0);
        push_u16(&mut cmap, 1);
        push_u16(&mut cmap, 3);
        push_u16(&mut cmap, 1);
        push_u32(&mut cmap, 12);
        push_u16(&mut cmap, 4);
        push_u16(&mut cmap, 48);
        push_u16(&mut cmap, 0);
        push_u16(&mut cmap, 8);
        push_u16(&mut cmap, 8);
        push_u16(&mut cmap, 2);
        push_u16(&mut cmap, 8);
        for code in [0x0020_u16, 0x0041, 0x0056, 0xffff] {
            push_u16(&mut cmap, code);
        }
        push_u16(&mut cmap, 0);
        for code in [0x0020_u16, 0x0041, 0x0056, 0xffff] {
            push_u16(&mut cmap, code);
        }
        for delta in [-29_i16, -64, -84, 1] {
            push_i16(&mut cmap, delta);
        }
        for _ in 0..4 {
            push_u16(&mut cmap, 0);
        }

        let mut loca = Vec::new();
        for offset in [0_u32, 0, glyph_len, glyph_len * 2, glyph_len * 2] {
            push_u32(&mut loca, offset);
        }

        let mut table_list: Vec<([u8; 4], Vec<u8>)> = vec![
            (*b"cmap", cmap),
            (*b"glyf", glyf),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ];
        if let Some(kern) = kern {
            table_list.push((*b"kern", kern.to_vec()));
            table_list.sort_by_key(|(tag, _)| *tag);
        }
        let mut out = Vec::new();
        push_u32(&mut out, 0x0001_0000);
        push_u16(&mut out, table_list.len() as u16);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        let mut offset = 12 + table_list.len() * 16;
        for (tag, data) in &table_list {
            out.extend_from_slice(tag);
            push_u32(&mut out, 0);
            push_u32(&mut out, offset as u32);
            push_u32(&mut out, data.len() as u32);
            offset += data.len();
        }
        for (_, data) in &table_list {
            out.extend_from_slice(data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{self, push_i16, push_u16, push_u32};
    use super::*;

    fn build_square_glyph() -> Vec<u8> {
        // On-curve square 0..500 x 0..1000.
        let mut glyph = Vec::new();
        push_i16(&mut glyph, 1); // numberOfContours
        push_i16(&mut glyph, 0); // xMin
        push_i16(&mut glyph, 0); // yMin
        push_i16(&mut glyph, 500); // xMax
        push_i16(&mut glyph, 1000); // yMax
        push_u16(&mut glyph, 3); // endPtsOfContours[0]
        push_u16(&mut glyph, 0); // instructionLength
        glyph.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]); // on-curve, long deltas
        for delta in [0_i16, 500, 0, -500] {
            push_i16(&mut glyph, delta);
        }
        for delta in [0_i16, 0, 1000, 0] {
            push_i16(&mut glyph, delta);
        }
        glyph
    }

    fn build_sfnt(table_list: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        push_u32(&mut out, 0x0001_0000);
        push_u16(&mut out, table_list.len() as u16);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        let mut offset = 12 + table_list.len() * 16;
        for (tag, data) in table_list {
            out.extend_from_slice(tag);
            push_u32(&mut out, 0);
            push_u32(&mut out, offset as u32);
            push_u32(&mut out, data.len() as u32);
            offset += data.len();
        }
        for (_, data) in table_list {
            out.extend_from_slice(data);
        }
        out
    }

    fn build_test_font() -> Vec<u8> {
        let glyph = build_square_glyph();

        let mut head = vec![0_u8; 54];
        push_u16(&mut head, 1000); // placeholder overwritten below
        head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
        head[50..52].copy_from_slice(&1_i16.to_be_bytes());

        let mut hhea = vec![0_u8; 36];
        hhea[34..36].copy_from_slice(&3_u16.to_be_bytes());

        let mut maxp = vec![0_u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000_u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&3_u16.to_be_bytes());

        let mut hmtx = Vec::new();
        for (advance, lsb) in [(500_u16, 0_i16), (600, 0), (300, 0)] {
            push_u16(&mut hmtx, advance);
            push_i16(&mut hmtx, lsb);
        }

        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0); // version
        push_u16(&mut cmap, 1); // numTables
        push_u16(&mut cmap, 3); // platform
        push_u16(&mut cmap, 1); // encoding
        push_u32(&mut cmap, 12); // subtable offset
        push_u16(&mut cmap, 4); // format
        push_u16(&mut cmap, 32); // length
        push_u16(&mut cmap, 0); // language
        push_u16(&mut cmap, 4); // segCountX2
        push_u16(&mut cmap, 4); // searchRange
        push_u16(&mut cmap, 1); // entrySelector
        push_u16(&mut cmap, 0); // rangeShift
        push_u16(&mut cmap, 0x0041); // endCode 'A'
        push_u16(&mut cmap, 0xffff); // endCode sentinel
        push_u16(&mut cmap, 0); // reservedPad
        push_u16(&mut cmap, 0x0041); // startCode 'A'
        push_u16(&mut cmap, 0xffff); // startCode sentinel
        push_i16(&mut cmap, -64); // idDelta: 1 - 65
        push_i16(&mut cmap, 1); // sentinel delta
        push_u16(&mut cmap, 0); // idRangeOffset
        push_u16(&mut cmap, 0);

        let mut loca = Vec::new();
        push_u32(&mut loca, 0);
        push_u32(&mut loca, 0);
        push_u32(&mut loca, glyph.len() as u32);
        push_u32(&mut loca, glyph.len() as u32);

        build_sfnt(&[
            (*b"cmap", cmap),
            (*b"glyf", glyph),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ])
    }

    fn build_cyrillic_test_font() -> Vec<u8> {
        // Synthetic format 12 font mapping Latin 'A' and the full Russian alphabet.
        // Glyph 1 is 'A', glyph 2 is 'Ё', glyphs 3..=34 are 'А'..='Я',
        // glyphs 35..=66 are 'а'..='я', glyph 67 is 'ё'. Every mapped glyph uses
        // the same 500x1000 square outline and a deterministic advance width.
        const GLYPH_COUNT: u16 = 68;
        let glyph = build_square_glyph();
        let glyph_len = glyph.len() as u32;
        let mut glyf = Vec::new();
        for _ in 1..GLYPH_COUNT {
            glyf.extend_from_slice(&glyph);
        }

        let mut head = vec![0_u8; 54];
        head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
        head[50..52].copy_from_slice(&1_i16.to_be_bytes()); // long loca offsets

        let mut hhea = vec![0_u8; 36];
        hhea[34..36].copy_from_slice(&GLYPH_COUNT.to_be_bytes());

        let mut maxp = vec![0_u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000_u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&GLYPH_COUNT.to_be_bytes());

        let mut hmtx = Vec::new();
        for glyph_id in 0..GLYPH_COUNT {
            let advance = 500 + (glyph_id % 8) * 10;
            push_u16(&mut hmtx, advance);
            push_i16(&mut hmtx, 0);
        }

        let groups: [(u32, u32, u32); 5] = [
            (0x0041, 0x0041, 1),  // 'A'
            (0x0401, 0x0401, 2),  // 'Ё'
            (0x0410, 0x042F, 3),  // 'А'..='Я' (32 glyphs)
            (0x0430, 0x044F, 35), // 'а'..='я' (32 glyphs)
            (0x0451, 0x0451, 67), // 'ё'
        ];
        let subtable_len = 16 + groups.len() * 12;
        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0); // version
        push_u16(&mut cmap, 1); // numTables
        push_u16(&mut cmap, 3); // Windows platform
        push_u16(&mut cmap, 10); // Unicode full repertoire
        push_u32(&mut cmap, 12); // subtable offset
        push_u16(&mut cmap, 12); // format
        push_u16(&mut cmap, 0); // reserved
        push_u32(&mut cmap, subtable_len as u32);
        push_u32(&mut cmap, 0); // language
        push_u32(&mut cmap, groups.len() as u32);
        for (start, end, start_glyph) in groups {
            push_u32(&mut cmap, start);
            push_u32(&mut cmap, end);
            push_u32(&mut cmap, start_glyph);
        }

        let mut loca = Vec::new();
        push_u32(&mut loca, 0); // glyph 0 starts empty
        for glyph_index in 0..u32::from(GLYPH_COUNT) {
            push_u32(&mut loca, glyph_index * glyph_len);
        }

        build_sfnt(&[
            (*b"cmap", cmap),
            (*b"glyf", glyf),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ])
    }

    #[test]
    fn parses_cmap_metrics_and_rasterizes_simple_glyph() {
        let font = Font::parse(build_test_font()).unwrap();
        assert_eq!(font.units_per_em(), 1000);
        assert_eq!(font.glyph_count(), 3);
        assert_eq!(font.glyph_index('A'), Some(1));
        assert_eq!(font.glyph_index('B'), None);
        assert_eq!(font.advance_width(1), 600);
        assert_eq!(font.advance_width(2), 300);

        let bitmap = font.rasterize('A', 100.0).unwrap();
        assert_eq!((bitmap.width, bitmap.height), (50, 100));
        assert_eq!((bitmap.left, bitmap.top), (0, 100));
        assert!((bitmap.advance - 60.0).abs() < 1.0e-4);
        assert_eq!(bitmap.coverage.len(), 5000);
        assert!(bitmap.coverage.iter().all(|&value| value == 255));
        let rgba = bitmap.to_rgba([255, 0, 0, 255]);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);

        let texture = font.render_text("AA", 100.0, [10, 20, 30, 200]).unwrap();
        assert_eq!((texture.width, texture.height), (110, 100));
        assert_eq!(&texture.rgba8[0..4], &[10, 20, 30, 200]);
        assert_eq!(texture.rgba8[3], 200);
        // The gap between the two 50px glyphs (pen advance 60px) stays transparent.
        assert_eq!(texture.rgba8[50 * 4], 0);
        assert_eq!(&texture.rgba8[60 * 4..60 * 4 + 4], &[10, 20, 30, 200]);
        assert!(matches!(
            font.rasterize('B', 100.0),
            Err(FontError::MissingGlyph)
        ));
        assert!(matches!(
            font.rasterize('A', 0.0),
            Err(FontError::InvalidSize)
        ));
    }

    #[test]
    fn rejects_malformed_fonts() {
        assert!(matches!(
            Font::parse(Vec::new()),
            Err(FontError::InvalidFormat)
        ));
        assert!(matches!(
            Font::parse(vec![0; 64]),
            Err(FontError::UnsupportedFormat)
        ));
        let mut truncated = build_test_font();
        truncated.truncate(truncated.len() - 4);
        assert!(matches!(
            Font::parse(truncated),
            Err(FontError::InvalidFormat)
        ));
        let mut otto = build_test_font();
        otto[0..4].copy_from_slice(b"OTTO");
        assert!(matches!(
            Font::parse(otto),
            Err(FontError::UnsupportedFormat)
        ));
    }

    #[test]
    fn builds_deterministic_glyph_atlas_when_font_available() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/fonts/arial.ttf");
        let Ok(data) = fs::read(&path) else {
            return;
        };
        let font = Font::parse(data).unwrap();
        let chars = "Hello World!";
        let first = font.build_atlas(24.0, chars, 96).unwrap();
        let second = font.build_atlas(24.0, chars, 96).unwrap();
        assert_eq!(first.width, second.width);
        assert_eq!(first.height, second.height);
        assert_eq!(first.texture, second.texture);
        assert_eq!(first.glyphs.len(), 9);
        assert!(first.width <= 96 && first.height <= 4096);
        assert!(first.texture.rgba8.chunks_exact(4).any(|p| p[3] > 0));
        for glyph in first.glyphs.values() {
            assert!(glyph.x + glyph.width <= first.width);
            assert!(glyph.y + glyph.height <= first.height);
            if glyph.width > 0 && glyph.height > 0 {
                let mut painted = false;
                for y in glyph.y..glyph.y + glyph.height {
                    for x in glyph.x..glyph.x + glyph.width {
                        let offset = ((y * first.width + x) * 4) as usize;
                        if first.texture.rgba8[offset + 3] > 0 {
                            assert_eq!(first.texture.rgba8[offset], 255);
                            painted = true;
                        }
                    }
                }
                assert!(painted, "glyph {:?} has no painted pixels", glyph.ch);
            }
        }
        assert!(matches!(
            font.build_atlas(0.0, "A", 96),
            Err(FontError::InvalidSize)
        ));
        assert!(matches!(
            font.build_atlas(24.0, "A", 0),
            Err(FontError::InvalidSize)
        ));
    }

    #[test]
    fn parses_bundled_font_when_available() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/fonts/arial.ttf");
        let Ok(data) = fs::read(&path) else {
            return;
        };
        let font = Font::parse(data).unwrap();
        assert!(font.units_per_em() > 0);
        assert!(font.glyph_count() > 100);
        let glyph = font.glyph_index('A').unwrap();
        let bitmap = font.rasterize_glyph(glyph, 48.0).unwrap();
        assert!(bitmap.width > 0 && bitmap.height > 0);
        assert!(bitmap.coverage.iter().any(|&value| value > 0));
        if let Some(composite) = font.glyph_index('é') {
            let bitmap = font.rasterize_glyph(composite, 48.0).unwrap();
            assert!(bitmap.width > 0 && bitmap.height > 0);
        }
    }

    #[test]
    fn parses_kern_format0_and_scales() {
        let kern = test_support::build_kern_format0(&[(1, 2, -100), (2, 2, 50)]);
        let font = Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap();
        assert_eq!(font.kerning(1, 2), -100);
        assert_eq!(font.kerning(2, 2), 50);
        assert_eq!(font.kerning(2, 1), 0);
        assert_eq!(font.kerning(999, 999), 0);
        let scaled = font.kerning_scaled(1, 2, 100.0);
        assert!((scaled + 10.0).abs() < 1.0e-4);
        let positive = font.kerning_scaled(2, 2, 200.0);
        assert!((positive - 10.0).abs() < 1.0e-4);
        assert_eq!(font.kerning_scaled(1, 2, 0.0), 0.0);
        assert_eq!(font.kerning_scaled(1, 2, -1.0), 0.0);
        assert_eq!(font.kerning_scaled(1, 2, f32::NAN), 0.0);
        assert_eq!(font.kerning_scaled(1, 2, f32::INFINITY), 0.0);
        assert_eq!(font.kerning_scaled(1, 2, 2000.0), 0.0);

        let plain = Font::parse(test_support::build_font_with_kern(None)).unwrap();
        assert!(plain.table_len(b"kern").is_none());
        assert_eq!(plain.kerning(1, 2), 0);
    }

    #[test]
    fn ignores_unsupported_kern_tables_and_subtables() {
        let base = test_support::build_kern_format0(&[(1, 2, -100)]);

        let mut version_one = base.clone();
        version_one[0..2].copy_from_slice(&1_u16.to_be_bytes());
        let font = Font::parse(test_support::build_font_with_kern(Some(&version_one))).unwrap();
        assert_eq!(font.kerning(1, 2), 0);

        let mut vertical = base.clone();
        vertical[8..10].copy_from_slice(&0x0000_u16.to_be_bytes());
        let font = Font::parse(test_support::build_font_with_kern(Some(&vertical))).unwrap();
        assert_eq!(font.kerning(1, 2), 0);

        let mut format_two = base.clone();
        format_two[8..10].copy_from_slice(&0x0201_u16.to_be_bytes());
        let font = Font::parse(test_support::build_font_with_kern(Some(&format_two))).unwrap();
        assert_eq!(font.kerning(1, 2), 0);

        let mut cross_stream = base;
        cross_stream[8..10].copy_from_slice(&0x0005_u16.to_be_bytes());
        let font = Font::parse(test_support::build_font_with_kern(Some(&cross_stream))).unwrap();
        assert_eq!(font.kerning(1, 2), 0);
    }

    #[test]
    fn rejects_malformed_kern_table() {
        let malformed: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![0, 0, 0, 1],
            vec![0, 0, 0, 65],
            vec![0, 0, 0, 1, 0, 0, 0, 5, 0, 1],
            vec![0, 0, 0, 1, 0, 0, 0, 20, 0, 1],
        ];
        for raw in malformed {
            assert!(
                matches!(
                    Font::parse(test_support::build_font_with_kern(Some(&raw))),
                    Err(FontError::InvalidFormat)
                ),
                "malformed kern should fail: {raw:?}"
            );
        }

        let mut bad_count = test_support::build_kern_format0(&[(1, 2, -100)]);
        bad_count[10..12].copy_from_slice(&5_u16.to_be_bytes());
        assert!(matches!(
            Font::parse(test_support::build_font_with_kern(Some(&bad_count))),
            Err(FontError::InvalidFormat)
        ));

        let mut truncated = test_support::build_kern_format0(&[(1, 2, -100)]);
        truncated.truncate(truncated.len() - 2);
        assert!(matches!(
            Font::parse(test_support::build_font_with_kern(Some(&truncated))),
            Err(FontError::InvalidFormat)
        ));
    }

    #[test]
    fn render_text_applies_kerning_and_resets_after_space() {
        let kern = test_support::build_kern_format0(&[(1, 2, -100)]);
        let font = Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap();
        let texture = font.render_text("AV", 100.0, [255, 255, 255, 255]).unwrap();
        assert_eq!((texture.width, texture.height), (100, 100));
        let spaced = font
            .render_text("A V", 100.0, [255, 255, 255, 255])
            .unwrap();
        assert_eq!((spaced.width, spaced.height), (135, 100));

        let plain = Font::parse(test_support::build_font_with_kern(None)).unwrap();
        let unkerned = plain
            .render_text("AV", 100.0, [255, 255, 255, 255])
            .unwrap();
        assert_eq!((unkerned.width, unkerned.height), (110, 100));
    }

    #[test]
    fn parsing_kerning_is_deterministic() {
        let kern = test_support::build_kern_format0(&[(2, 2, 50), (1, 2, -100), (1, 2, -75)]);
        let data = test_support::build_font_with_kern(Some(&kern));
        let first = Font::parse(data.clone()).unwrap();
        let second = Font::parse(data).unwrap();
        assert_eq!(first.kerning(1, 2), -75);
        for left in 0..4_u16 {
            for right in 0..4_u16 {
                assert_eq!(first.kerning(left, right), second.kerning(left, right));
            }
        }
    }

    fn load_cyrillic_test_font() -> Option<Font> {
        const CANDIDATES: [&str; 5] = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/DejaVuSans.ttf",
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ];
        for path in CANDIDATES {
            let Ok(font) = Font::from_file(path) else {
                continue;
            };
            if ['А', 'Я', 'Ё', 'ё', 'Ж', 'Щ']
                .into_iter()
                .all(|ch| font.glyph_index(ch).is_some())
            {
                return Some(font);
            }
        }
        None
    }

    #[test]
    fn maps_and_rasterizes_cyrillic_with_system_font_when_available() {
        let Some(font) = load_cyrillic_test_font() else {
            return;
        };
        let mut seen = std::collections::BTreeSet::new();
        for ch in ['А', 'Я', 'Ё', 'ё', 'Ж', 'Щ', 'й', 'ю', 'я'] {
            let glyph = font
                .glyph_index(ch)
                .unwrap_or_else(|| panic!("system font missing Cyrillic glyph {ch:?}"));
            assert_ne!(glyph, 0, "glyph id for {ch:?} must be nonzero");
            seen.insert(glyph);
            assert!(font.advance_width(glyph) > 0, "zero advance for {ch:?}");
            let bitmap = font.rasterize_glyph(glyph, 32.0).unwrap();
            assert!(bitmap.width > 0 && bitmap.height > 0, "blank {ch:?}");
            assert!(bitmap.coverage.iter().any(|&value| value > 0));
            assert!(bitmap.advance.is_finite() && bitmap.advance > 0.0);
        }
        assert!(
            seen.len() >= 8,
            "distinct Cyrillic letters must map to distinct glyphs"
        );
        // Representative UTF-8 string shapes, rasterizes and renders without panics.
        let text = "Привет, мир! Ёжик в тумане 123";
        let texture = font.render_text(text, 24.0, [240, 240, 240, 255]).unwrap();
        assert!(texture.width > 0 && texture.height > 0);
        assert!(texture.rgba8.chunks_exact(4).any(|pixel| pixel[3] > 0));
        let alphabet = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ";
        let atlas = font.build_atlas(24.0, alphabet, 512).unwrap();
        assert_eq!(atlas.glyphs.len(), 33);
        assert!(atlas
            .texture
            .rgba8
            .chunks_exact(4)
            .any(|pixel| pixel[3] > 0));
        for glyph in atlas.glyphs.values() {
            assert!(glyph.width > 0 && glyph.height > 0, "blank {}", glyph.ch);
            assert!(glyph.x + glyph.width <= atlas.width);
            assert!(glyph.y + glyph.height <= atlas.height);
        }
        let a = font.glyph_index('А').unwrap();
        let ya = font.glyph_index('Я').unwrap();
        assert!(font.kerning_scaled(a, ya, 24.0).is_finite());
    }

    #[test]
    fn synthetic_latin_only_font_reports_missing_cyrillic() {
        let font = Font::parse(build_test_font()).unwrap();
        for ch in ['А', 'я', 'Ё', 'ё'] {
            assert_eq!(font.glyph_index(ch), None);
            assert!(matches!(
                font.rasterize(ch, 24.0),
                Err(FontError::MissingGlyph)
            ));
        }
    }

    #[test]
    fn parses_arial_kerning_when_available() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/fonts/arial.ttf");
        let Ok(data) = fs::read(&path) else {
            return;
        };
        let font = Font::parse(data).unwrap();
        if font.table_len(b"kern").is_some() {
            let (Some(a), Some(v)) = (font.glyph_index('A'), font.glyph_index('V')) else {
                return;
            };
            let kern = font.kerning(a, v);
            assert!(kern <= 0, "expected Arial AV kerning <= 0, got {kern}");
            let scaled = font.kerning_scaled(a, v, 32.0);
            assert!(scaled.is_finite());
        }
    }

    #[test]
    fn synthetic_cyrillic_format12_font_maps_rasterizes_and_packs() {
        let font = Font::parse(build_cyrillic_test_font()).unwrap();
        assert_eq!(font.units_per_em(), 1000);
        assert_eq!(font.glyph_count(), 68);
        assert_eq!(font.glyph_index('A'), Some(1));
        assert_eq!(font.glyph_index('B'), None);
        assert_eq!(font.glyph_index('Ё'), Some(2));
        assert_eq!(font.glyph_index('А'), Some(3));
        assert_eq!(font.glyph_index('Я'), Some(34));
        assert_eq!(font.glyph_index('а'), Some(35));
        assert_eq!(font.glyph_index('я'), Some(66));
        assert_eq!(font.glyph_index('ё'), Some(67));
        assert_eq!(font.glyph_index('Ђ'), None);
        assert_eq!(font.advance_width(3), 530);
        assert_eq!(font.advance_width(34), 500 + (34 % 8) * 10);
        assert_eq!(font.advance_width(67), 530);

        let bitmap = font.rasterize('Ж', 100.0).unwrap();
        assert_eq!((bitmap.width, bitmap.height), (50, 100));
        assert_eq!((bitmap.left, bitmap.top), (0, 100));
        assert!((bitmap.advance - 51.0).abs() < 1.0e-4);
        assert!(bitmap.coverage.iter().all(|&value| value == 255));

        let texture = font
            .render_text("Привет, Ёжик!", 24.0, [240, 240, 240, 255])
            .unwrap();
        assert!(texture.width > 0 && texture.height > 0);
        assert!(texture.rgba8.chunks_exact(4).any(|pixel| pixel[3] > 0));

        let alphabet = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ";
        let first = font.build_atlas(24.0, alphabet, 512).unwrap();
        let second = font.build_atlas(24.0, alphabet, 512).unwrap();
        assert_eq!(first.glyphs.len(), 33);
        assert_eq!(first.width, second.width);
        assert_eq!(first.height, second.height);
        assert_eq!(first.glyphs, second.glyphs);
        assert_eq!(first.texture.rgba8, second.texture.rgba8);
        assert!(first
            .texture
            .rgba8
            .chunks_exact(4)
            .any(|pixel| pixel[3] > 0));
        for glyph in first.glyphs.values() {
            assert!(glyph.width > 0 && glyph.height > 0);
            assert!(glyph.x + glyph.width <= first.width);
            assert!(glyph.y + glyph.height <= first.height);
        }
        assert!(matches!(
            font.build_atlas(24.0, "ЖЂ", 512),
            Err(FontError::MissingGlyph)
        ));
        let a = font.glyph_index('А').unwrap();
        let ya = font.glyph_index('Я').unwrap();
        assert!(font.kerning_scaled(a, ya, 24.0).is_finite());
    }

    #[test]
    fn rejects_invalid_inputs_limits_and_malformed_glyphs() {
        let font = Font::parse(build_test_font()).unwrap();
        for size in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            1024.5,
            f32::MAX,
        ] {
            assert!(matches!(
                font.rasterize_glyph(1, size),
                Err(FontError::InvalidSize)
            ));
            assert!(matches!(
                font.render_text("A", size, [255; 4]),
                Err(FontError::InvalidSize)
            ));
            assert!(matches!(
                font.build_atlas(size, "A", 64),
                Err(FontError::InvalidSize)
            ));
            assert_eq!(font.kerning_scaled(1, 2, size), 0.0);
        }
        assert!(matches!(
            font.rasterize_glyph(font.glyph_count(), 12.0),
            Err(FontError::MissingGlyph)
        ));
        assert!(matches!(
            font.render_text("A\nA", 12.0, [255; 4]),
            Err(FontError::UnsupportedFormat)
        ));
        assert!(matches!(
            font.render_text("A\rA", 12.0, [255; 4]),
            Err(FontError::UnsupportedFormat)
        ));
        assert!(matches!(
            font.build_atlas(12.0, "A", 0),
            Err(FontError::InvalidSize)
        ));
        assert!(matches!(
            font.build_atlas(12.0, "A", 4097),
            Err(FontError::InvalidSize)
        ));
        assert!(matches!(
            font.build_atlas(12.0, "B", 64),
            Err(FontError::MissingGlyph)
        ));

        let probe = Font::parse(build_test_font()).unwrap();
        let mut zero_glyphs = build_test_font();
        let maxp_offset = probe.tables.get(b"maxp").unwrap().offset;
        zero_glyphs[maxp_offset + 4..maxp_offset + 6].copy_from_slice(&0_u16.to_be_bytes());
        assert!(matches!(
            Font::parse(zero_glyphs),
            Err(FontError::InvalidFormat)
        ));

        let mut bad_table = build_test_font();
        bad_table[12 + 8..12 + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        bad_table[12 + 12..12 + 16].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(matches!(
            Font::parse(bad_table),
            Err(FontError::InvalidFormat)
        ));

        let mut bad_cmap4 = build_test_font();
        let cmap_offset = probe.cmap_offset;
        bad_cmap4[cmap_offset + 6..cmap_offset + 8].copy_from_slice(&3_u16.to_be_bytes());
        assert!(matches!(
            Font::parse(bad_cmap4),
            Err(FontError::InvalidFormat)
        ));

        let cyrillic_probe = Font::parse(build_cyrillic_test_font()).unwrap();
        let mut bad_cmap12 = build_cyrillic_test_font();
        let cmap12_offset = cyrillic_probe.cmap_offset;
        bad_cmap12[cmap12_offset + 12..cmap12_offset + 16].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(matches!(
            Font::parse(bad_cmap12),
            Err(FontError::InvalidFormat)
        ));

        let glyph_offset = probe.glyf_offset;
        let mut huge_glyph = build_test_font();
        huge_glyph[glyph_offset + 20..glyph_offset + 22].copy_from_slice(&i16::MAX.to_be_bytes());
        huge_glyph[glyph_offset + 24..glyph_offset + 26].copy_from_slice(&i16::MIN.to_be_bytes());
        let huge_font = Font::parse(huge_glyph).unwrap();
        assert!(matches!(
            huge_font.rasterize('A', 1024.0),
            Err(FontError::InvalidSize)
        ));
        assert!(huge_font.rasterize('A', 100.0).is_ok());
    }

    #[test]
    fn benchmark_smoke_font_parse_raster_atlas_is_deterministic() {
        let data = build_cyrillic_test_font();
        let font = Font::parse(data.clone()).unwrap();
        let alphabet = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ";
        let expected_bitmap = font.rasterize('Я', 32.0).unwrap();
        let expected_atlas = font.build_atlas(24.0, alphabet, 512).unwrap();
        let mut fold = 0xcbf2_9ce4_8422_2325_u64;
        for _ in 0..16 {
            let parsed = Font::parse(data.clone()).unwrap();
            assert_eq!(parsed.glyph_count(), font.glyph_count());
            assert_eq!(parsed.glyph_index('Я'), font.glyph_index('Я'));
            let bitmap = parsed.rasterize('Я', 32.0).unwrap();
            assert_eq!(bitmap, expected_bitmap);
            let atlas = parsed.build_atlas(24.0, alphabet, 512).unwrap();
            assert_eq!(atlas.width, expected_atlas.width);
            assert_eq!(atlas.height, expected_atlas.height);
            assert_eq!(atlas.glyphs, expected_atlas.glyphs);
            assert_eq!(atlas.texture.rgba8, expected_atlas.texture.rgba8);
            for &value in &bitmap.coverage {
                fold = fold.rotate_left(5).wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(value);
            }
            for (index, &value) in atlas.texture.rgba8.iter().enumerate().step_by(97) {
                fold = fold.rotate_left(7) ^ u64::from(value).wrapping_add(index as u64);
            }
        }
        assert_ne!(fold, 0);
    }
}
