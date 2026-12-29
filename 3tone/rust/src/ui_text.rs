//! Deterministic UI text shaping into glyph quads for draw lists.
//!
//! This module is a **boundary format**: it converts [`Font`] mastering,
//! [`layout_text`] line breaking/kerning, and a packed [`FontAtlas`] into a
//! list of textured glyph quads in logical UI pixels (rect, normalized UV,
//! straight RGBA color). Internal UI geometry transformations, hit-testing,
//! clipping, and GA-based scene transforms live in `ui_core`/`ui_render`, not
//! here; this layer only emits the projected draw primitive boundary.
//!
//! # Coordinate and unit contract
//! - `font_size` and `max_width` in a [`TextShapeRequest`] are logical pixels.
//! - `dpi_scale` converts logical pixels to physical atlas/raster pixels:
//!   `pixel_size = font_size * dpi_scale`.
//! - [`TextQuad::rect`] is `[x, y, width, height]` in logical pixels with the
//!   origin at the top-left of the shaped text block. `y` matches
//!   [`render_text_layout`]: the quad top is `baseline_y - top`.
//! - [`TextQuad::uv`] is `[u0, v0, u1, v1]` normalized within `atlas`.
//! - [`ShapedText`] metrics (`width`, `height`, `line_height`) are logical
//!   pixels; [`FontAtlas::font_size`] is the physical pixel size.
//!
//! # Glyph policy
//! Missing characters and whitespace produce no quad: [`layout_text`] has
//! already accounted for their fallback/space advances, so dropping the quad
//! preserves spacing without padding the atlas with placeholder glyphs. A
//! character mapped to a zero-size glyph (for example a space outline) is
//! skipped for the same reason. A glyph that the font cannot rasterize or
//! pack into the atlas is a typed [`UiTextError::Font`] error, never a panic.
//!
//! # Complexity boundary
//! [`BasicTextShaper`] covers Latin/Cyrillic text using the built-in layout
//! and `kern` support. Complex shaping (bidi, ligatures, complex-script
//! reordering, OpenType substitutions) is intended to plug in later behind
//! the object-safe [`TextShaper`] facade without changing the UI draw-list
//! contract; this crate stays dependency-free.

use std::collections::BTreeSet;
use std::fmt;

use crate::font::{Font, FontAtlas, FontError};
use crate::ui::{layout_text, TextError};

/// Maximum number of Unicode scalar values accepted in a single request.
pub const MAX_TEXT_CHARS: usize = 16_384;
/// Maximum number of quads emitted by a single shaping call.
///
/// The current basic shaper emits at most one quad per character, so this is a
/// defense-in-depth cap for future shapers that may expand clusters into
/// multiple glyph quads.
pub const MAX_QUADS: usize = 65_536;
/// Minimum supported logical-to-physical DPI scale.
pub const MIN_DPI_SCALE: f32 = 0.25;
/// Maximum supported logical-to-physical DPI scale.
pub const MAX_DPI_SCALE: f32 = 8.0;
/// Maximum physical pixel em size accepted by rasterization.
pub const MAX_PIXEL_SIZE: f32 = 1024.0;
/// Maximum atlas page width accepted in [`TextShapeRequest::atlas_max_width`].
pub const MAX_ATLAS_WIDTH: u32 = 4_096;

/// Parameters for shaping one text block.
///
/// Fields are public for straightforward construction; validation happens in
/// [`TextShaper::shape`] so invalid requests return [`UiTextError`] instead of
/// panicking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextShapeRequest<'a> {
    /// UTF-8 text to shape. `\n` starts a new line; `\r` is ignored.
    pub text: &'a str,
    /// Logical font em size in pixels; must be finite and greater than zero.
    pub font_size: f32,
    /// Optional logical maximum line width in pixels for word wrapping.
    pub max_width: Option<f32>,
    /// Logical-to-physical pixel scale in `MIN_DPI_SCALE..=MAX_DPI_SCALE`.
    pub dpi_scale: f32,
    /// Straight (non-premultiplied) RGBA color copied into every quad.
    pub color: [u8; 4],
    /// Maximum atlas page width in physical pixels, `1..=MAX_ATLAS_WIDTH`.
    pub atlas_max_width: u32,
}

/// One textured glyph quad in logical UI pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextQuad {
    /// `[x, y, width, height]` in logical pixels, top-left origin.
    pub rect: [f32; 4],
    /// `[u0, v0, u1, v1]` normalized atlas coordinates in `[0, 1]`.
    pub uv: [f32; 4],
    /// Straight RGBA color from the shaping request.
    pub color: [u8; 4],
    /// Font glyph identifier, retained for debugging and cache keys.
    pub glyph: Option<u16>,
}

/// Result of shaping a [`TextShapeRequest`].
#[derive(Clone, Debug)]
pub struct ShapedText {
    /// Glyph quads in layout order (deterministic for identical requests).
    pub quads: Vec<TextQuad>,
    /// Packed atlas containing exactly the rasterized glyphs referenced above.
    pub atlas: FontAtlas,
    /// Layout width in logical pixels.
    pub width: f32,
    /// Layout height in logical pixels (`lines * line_height`).
    pub height: f32,
    /// Line height in logical pixels.
    pub line_height: f32,
    /// Number of laid-out lines (`0` for empty text).
    pub lines: usize,
    /// Logical font size copied from the request.
    pub font_size: f32,
    /// DPI scale copied from the request.
    pub dpi_scale: f32,
}

/// Typed failures of UI text shaping.
#[derive(Debug)]
pub enum UiTextError {
    /// Font atlas construction or glyph lookup failed.
    Font(FontError),
    /// Core text layout rejected the request or failed.
    Text(TextError),
    /// `font_size`, `max_width`, physical pixel size, or `atlas_max_width` is invalid.
    InvalidSize,
    /// `dpi_scale` is non-finite or outside `MIN_DPI_SCALE..=MAX_DPI_SCALE`.
    InvalidDpi,
    /// Text exceeds [`MAX_TEXT_CHARS`] characters (or its UTF-8 byte bound).
    TextTooLong,
    /// Shaping would emit more than [`MAX_QUADS`] quads.
    TooManyQuads,
    /// Computed quad geometry is non-finite or UV falls outside the atlas.
    InvalidGeometry,
}

impl fmt::Display for UiTextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Font(error) => write!(f, "UI text font error: {error}"),
            Self::Text(error) => write!(f, "UI text layout error: {error}"),
            Self::InvalidSize => f.write_str("UI text size, width, or atlas width is out of range"),
            Self::InvalidDpi => {
                write!(
                    f,
                    "UI text DPI scale must be finite and within {MIN_DPI_SCALE}..={MAX_DPI_SCALE}"
                )
            }
            Self::TextTooLong => {
                write!(f, "UI text exceeds the {MAX_TEXT_CHARS} character limit")
            }
            Self::TooManyQuads => write!(f, "UI text exceeds the {MAX_QUADS} quad limit"),
            Self::InvalidGeometry => {
                f.write_str("UI text produced non-finite geometry or UV outside the atlas")
            }
        }
    }
}

impl std::error::Error for UiTextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Font(error) => Some(error),
            Self::Text(error) => Some(error),
            Self::InvalidSize
            | Self::InvalidDpi
            | Self::TextTooLong
            | Self::TooManyQuads
            | Self::InvalidGeometry => None,
        }
    }
}

impl From<FontError> for UiTextError {
    fn from(value: FontError) -> Self {
        Self::Font(value)
    }
}

impl From<TextError> for UiTextError {
    fn from(value: TextError) -> Self {
        Self::Text(value)
    }
}

/// Object-safe facade for shaping text into glyph quads.
///
/// UI code depends only on this trait. [`BasicTextShaper`] is the current
/// built-in implementation for Latin/Cyrillic layout with `kern` kerning;
/// complex shaping (bidi, ligatures, complex scripts) can be added later as a
/// separate implementation without changing UI callers or the quad contract.
pub trait TextShaper {
    /// Shape `request` using `font`.
    fn shape(&self, font: &Font, request: &TextShapeRequest<'_>)
        -> Result<ShapedText, UiTextError>;
}

/// Default dependency-free text shaper using [`layout_text`] and [`FontAtlas`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BasicTextShaper;

impl BasicTextShaper {
    /// Construct a basic shaper.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TextShaper for BasicTextShaper {
    fn shape(
        &self,
        font: &Font,
        request: &TextShapeRequest<'_>,
    ) -> Result<ShapedText, UiTextError> {
        let pixel_size = validate_request(request)?;
        let max_width_px = request.max_width.map(|width| width * request.dpi_scale);
        let layout = layout_text(font, request.text, pixel_size, max_width_px)?;
        ensure_quad_limit(layout.glyphs.len())?;

        let mut unique = BTreeSet::new();
        for glyph in &layout.glyphs {
            if glyph.glyph.is_some() {
                unique.insert(glyph.ch);
            }
        }
        let atlas_chars: String = unique.into_iter().collect();
        let atlas = font.build_atlas(pixel_size, &atlas_chars, request.atlas_max_width)?;
        if atlas.width == 0 || atlas.height == 0 {
            return Err(UiTextError::Font(FontError::InvalidSize));
        }

        // Pre-reserve at most the glyph count to avoid reallocating for long text.
        let mut quads = Vec::with_capacity(layout.glyphs.len().min(MAX_QUADS));
        for glyph in &layout.glyphs {
            let Some(glyph_id) = glyph.glyph else {
                continue;
            };
            let atlas_glyph = atlas
                .glyphs
                .get(&glyph.ch)
                .ok_or(UiTextError::Font(FontError::MissingGlyph))?;
            if atlas_glyph.width == 0 || atlas_glyph.height == 0 {
                continue;
            }
            ensure_quad_limit(quads.len() + 1)?;
            let uv_right = atlas_glyph
                .x
                .checked_add(atlas_glyph.width)
                .ok_or(UiTextError::InvalidGeometry)?;
            let uv_bottom = atlas_glyph
                .y
                .checked_add(atlas_glyph.height)
                .ok_or(UiTextError::InvalidGeometry)?;
            let dpi = request.dpi_scale;
            let rect = [
                (glyph.x + atlas_glyph.left as f32) / dpi,
                (glyph.baseline_y - atlas_glyph.top as f32) / dpi,
                atlas_glyph.width as f32 / dpi,
                atlas_glyph.height as f32 / dpi,
            ];
            let atlas_width = atlas.width as f32;
            let atlas_height = atlas.height as f32;
            let uv = [
                atlas_glyph.x as f32 / atlas_width,
                atlas_glyph.y as f32 / atlas_height,
                uv_right as f32 / atlas_width,
                uv_bottom as f32 / atlas_height,
            ];
            validate_quad_geometry(rect, uv)?;
            quads.push(TextQuad {
                rect,
                uv,
                color: request.color,
                glyph: Some(glyph_id),
            });
        }

        let width = layout.width / request.dpi_scale;
        let height = layout.height / request.dpi_scale;
        let line_height = layout.line_height / request.dpi_scale;
        validate_metrics(width, height, line_height)?;
        Ok(ShapedText {
            quads,
            atlas,
            width,
            height,
            line_height,
            lines: layout.lines,
            font_size: request.font_size,
            dpi_scale: request.dpi_scale,
        })
    }
}

/// Convenience wrapper shaping text with [`BasicTextShaper`].
pub fn shape_text(font: &Font, request: &TextShapeRequest<'_>) -> Result<ShapedText, UiTextError> {
    BasicTextShaper::new().shape(font, request)
}

fn validate_request(request: &TextShapeRequest<'_>) -> Result<f32, UiTextError> {
    if !request.dpi_scale.is_finite()
        || !(MIN_DPI_SCALE..=MAX_DPI_SCALE).contains(&request.dpi_scale)
    {
        return Err(UiTextError::InvalidDpi);
    }
    if !request.font_size.is_finite() || request.font_size <= 0.0 {
        return Err(UiTextError::InvalidSize);
    }
    let pixel_size = request.font_size * request.dpi_scale;
    if !pixel_size.is_finite() || pixel_size <= 0.0 || pixel_size > MAX_PIXEL_SIZE {
        return Err(UiTextError::InvalidSize);
    }
    if let Some(max_width) = request.max_width {
        if !max_width.is_finite() || max_width <= 0.0 {
            return Err(UiTextError::InvalidSize);
        }
        let max_width_px = max_width * request.dpi_scale;
        if !max_width_px.is_finite() || max_width_px <= 0.0 {
            return Err(UiTextError::InvalidSize);
        }
    }
    if request.atlas_max_width == 0 || request.atlas_max_width > MAX_ATLAS_WIDTH {
        return Err(UiTextError::InvalidSize);
    }
    if request.text.len() > MAX_TEXT_CHARS * 4 {
        return Err(UiTextError::TextTooLong);
    }
    let mut chars = 0_usize;
    for _ in request.text.chars() {
        chars += 1;
        if chars > MAX_TEXT_CHARS {
            return Err(UiTextError::TextTooLong);
        }
    }
    Ok(pixel_size)
}

fn ensure_quad_limit(count: usize) -> Result<(), UiTextError> {
    if count > MAX_QUADS {
        Err(UiTextError::TooManyQuads)
    } else {
        Ok(())
    }
}

fn validate_quad_geometry(rect: [f32; 4], uv: [f32; 4]) -> Result<(), UiTextError> {
    if !rect.iter().all(|value| value.is_finite())
        || !uv.iter().all(|value| value.is_finite())
        || rect[2] <= 0.0
        || rect[3] <= 0.0
        || uv.iter().any(|value| !(0.0..=1.0).contains(value))
    {
        return Err(UiTextError::InvalidGeometry);
    }
    Ok(())
}

fn validate_metrics(width: f32, height: f32, line_height: f32) -> Result<(), UiTextError> {
    if !width.is_finite()
        || !height.is_finite()
        || !line_height.is_finite()
        || width < 0.0
        || height < 0.0
        || line_height <= 0.0
    {
        return Err(UiTextError::InvalidGeometry);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::test_support;
    use crate::ui::layout_text;

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1.0e-4,
            "expected {expected}, got {actual}"
        );
    }

    fn kerned_font() -> Font {
        let kern = test_support::build_kern_format0(&[(1, 2, -100), (2, 2, 50)]);
        Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap()
    }

    fn plain_font() -> Font {
        Font::parse(test_support::build_font_with_kern(None)).unwrap()
    }

    fn request(text: &str) -> TextShapeRequest<'_> {
        TextShapeRequest {
            text,
            font_size: 100.0,
            max_width: None,
            dpi_scale: 1.0,
            color: [255, 255, 255, 255],
            atlas_max_width: 256,
        }
    }

    fn assert_shaped_eq(first: &ShapedText, second: &ShapedText) {
        assert_eq!(first.quads, second.quads);
        assert_eq!(first.atlas.font_size, second.atlas.font_size);
        assert_eq!(first.atlas.width, second.atlas.width);
        assert_eq!(first.atlas.height, second.atlas.height);
        assert_eq!(first.atlas.glyphs, second.atlas.glyphs);
        assert_eq!(first.atlas.texture, second.atlas.texture);
        assert_eq!(first.width, second.width);
        assert_eq!(first.height, second.height);
        assert_eq!(first.line_height, second.line_height);
        assert_eq!(first.lines, second.lines);
        assert_eq!(first.font_size, second.font_size);
        assert_eq!(first.dpi_scale, second.dpi_scale);
    }

    #[test]
    fn shapes_kerning_positions_and_atlas_uv() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        assert_eq!(shaped.quads.len(), 2);
        assert_eq!(shaped.quads[0].glyph, Some(1));
        assert_eq!(shaped.quads[1].glyph, Some(2));
        assert_eq!(shaped.atlas.font_size, 100.0);
        assert_eq!(shaped.atlas.width, 101);
        assert_eq!(shaped.atlas.height, 100);

        approx(shaped.quads[0].rect[0], 0.0);
        approx(shaped.quads[0].rect[1], 0.0);
        approx(shaped.quads[0].rect[2], 50.0);
        approx(shaped.quads[0].rect[3], 100.0);
        approx(shaped.quads[1].rect[0], 50.0);
        approx(shaped.quads[1].rect[1], 0.0);
        approx(shaped.quads[1].rect[2], 50.0);
        approx(shaped.quads[1].rect[3], 100.0);
        approx(shaped.quads[0].uv[0], 0.0);
        approx(shaped.quads[0].uv[1], 0.0);
        approx(shaped.quads[0].uv[2], 50.0 / 101.0);
        approx(shaped.quads[0].uv[3], 1.0);
        approx(shaped.quads[1].uv[0], 51.0 / 101.0);
        approx(shaped.quads[1].uv[1], 0.0);
        approx(shaped.quads[1].uv[2], 1.0);
        approx(shaped.quads[1].uv[3], 1.0);

        let unkerned = shape_text(&plain_font(), &request("AV")).unwrap();
        approx(unkerned.quads[1].rect[0], 60.0);
        assert!(shaped.quads[1].rect[0] < unkerned.quads[1].rect[0]);
        approx(shaped.width, 80.0);
        approx(unkerned.width, 90.0);
    }

    #[test]
    fn space_produces_advance_without_quad() {
        let font = kerned_font();
        let spaced = shape_text(&font, &request("A V")).unwrap();
        assert_eq!(spaced.quads.len(), 2);
        assert_eq!(spaced.quads[0].glyph, Some(1));
        assert_eq!(spaced.quads[1].glyph, Some(2));
        approx(spaced.quads[1].rect[0], 85.0);
        assert!(spaced.atlas.glyphs.contains_key(&' '));
        let space = &spaced.atlas.glyphs[&' '];
        assert_eq!((space.width, space.height), (0, 0));

        let trailing = shape_text(&font, &request("AV ")).unwrap();
        assert_eq!(trailing.quads.len(), 2);
        let leading = shape_text(&font, &request(" AV")).unwrap();
        assert_eq!(leading.quads.len(), 2);
        approx(leading.quads[0].rect[0], 25.0);
    }

    #[test]
    fn multiline_offsets_each_line_by_line_height() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV\nAV")).unwrap();
        assert_eq!(shaped.lines, 2);
        assert_eq!(shaped.quads.len(), 4);
        approx(shaped.line_height, 120.0);
        approx(shaped.height, 240.0);
        approx(shaped.quads[0].rect[1], 0.0);
        approx(shaped.quads[1].rect[1], 0.0);
        approx(shaped.quads[1].rect[0], 50.0);
        approx(shaped.quads[2].rect[1], 120.0);
        approx(shaped.quads[2].rect[0], 0.0);
        approx(shaped.quads[3].rect[1], 120.0);
        approx(shaped.quads[3].rect[0], 50.0);
        assert_eq!(shaped.quads[2].glyph, Some(1));
        assert_eq!(shaped.quads[3].glyph, Some(2));
    }

    #[test]
    fn dpi_scales_atlas_but_preserves_logical_geometry() {
        let font = kerned_font();
        let logical = shape_text(&font, &request("AV")).unwrap();
        let mut high_dpi_request = request("AV");
        high_dpi_request.dpi_scale = 2.0;
        let high_dpi = shape_text(&font, &high_dpi_request).unwrap();

        assert_eq!(high_dpi.atlas.font_size, 200.0);
        assert_eq!(high_dpi.atlas.width, 201);
        assert_eq!(high_dpi.atlas.height, 200);
        assert_eq!(high_dpi.font_size, 100.0);
        assert_eq!(high_dpi.dpi_scale, 2.0);
        assert_eq!(high_dpi.quads.len(), logical.quads.len());
        for (scaled, base) in high_dpi.quads.iter().zip(&logical.quads) {
            for index in 0..4 {
                approx(scaled.rect[index], base.rect[index]);
            }
            assert_eq!(scaled.color, base.color);
            assert_eq!(scaled.glyph, base.glyph);
        }
        approx(high_dpi.width, logical.width);
        approx(high_dpi.height, logical.height);
        approx(high_dpi.line_height, logical.line_height);
        assert_eq!(high_dpi.lines, logical.lines);
        approx(high_dpi.width, 80.0);
        approx(high_dpi.height, 120.0);
        approx(high_dpi.line_height, 120.0);
    }

    #[test]
    fn dpi_one_agrees_with_layout_and_raster_metrics() {
        let font = kerned_font();
        let layout = layout_text(&font, "AV", 100.0, None).unwrap();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        approx(shaped.width, layout.width);
        approx(shaped.height, layout.height);
        approx(shaped.line_height, layout.line_height);
        assert_eq!(shaped.lines, layout.lines);
        let mut quads = shaped.quads.iter();
        for glyph in layout.glyphs.iter().filter(|glyph| glyph.ch != ' ') {
            let quad = quads.next().unwrap();
            let glyph_id = glyph.glyph.unwrap();
            let bitmap = font.rasterize_glyph(glyph_id, layout.font_size).unwrap();
            approx(quad.rect[0], glyph.x + bitmap.left as f32);
            approx(quad.rect[1], glyph.baseline_y - bitmap.top as f32);
            approx(quad.rect[2], bitmap.width as f32);
            approx(quad.rect[3], bitmap.height as f32);
        }
        assert!(quads.next().is_none());
    }

    #[test]
    fn wraps_text_at_max_width_in_logical_pixels() {
        let font = kerned_font();
        let mut wrapped_request = request("AV AV");
        wrapped_request.max_width = Some(120.0);
        let wrapped = shape_text(&font, &wrapped_request).unwrap();
        assert_eq!(wrapped.lines, 2);
        assert_eq!(wrapped.quads.len(), 4);
        assert!(wrapped.width <= 120.0);
        approx(wrapped.width, 80.0);
        approx(wrapped.height, wrapped.lines as f32 * wrapped.line_height);
        approx(wrapped.height, 240.0);
        approx(wrapped.quads[2].rect[1], 120.0);
        approx(wrapped.quads[2].rect[0], 0.0);
        approx(wrapped.quads[3].rect[0], 50.0);

        let mut high_dpi_request = request("AV AV");
        high_dpi_request.max_width = Some(120.0);
        high_dpi_request.dpi_scale = 2.0;
        let high_dpi = shape_text(&font, &high_dpi_request).unwrap();
        assert_eq!(high_dpi.lines, 2);
        assert_eq!(high_dpi.quads.len(), 4);
        assert!(high_dpi.width <= 120.0);
        approx(high_dpi.width, 80.0);
        approx(high_dpi.height, wrapped.height);
        approx(high_dpi.height, 240.0);
        for (scaled, base) in high_dpi.quads.iter().zip(&wrapped.quads) {
            for index in 0..4 {
                approx(scaled.rect[index], base.rect[index]);
            }
        }
    }

    #[test]
    fn copies_request_color_to_every_quad() {
        let font = kerned_font();
        let mut colored_request = request("AV\nAV");
        colored_request.color = [12, 34, 56, 78];
        let shaped = shape_text(&font, &colored_request).unwrap();
        assert_eq!(shaped.quads.len(), 4);
        assert!(shaped
            .quads
            .iter()
            .all(|quad| quad.color == [12, 34, 56, 78]));
    }

    #[test]
    fn empty_whitespace_and_missing_glyphs_emit_no_quads() {
        let font = kerned_font();
        let empty = shape_text(&font, &request("")).unwrap();
        assert!(empty.quads.is_empty());
        assert_eq!(empty.lines, 0);
        approx(empty.width, 0.0);
        approx(empty.height, 0.0);
        approx(empty.line_height, 120.0);
        assert_eq!(empty.atlas.font_size, 100.0);
        assert_eq!((empty.atlas.width, empty.atlas.height), (1, 1));
        assert!(empty.atlas.glyphs.is_empty());

        let spaces = shape_text(&font, &request("   ")).unwrap();
        assert!(spaces.quads.is_empty());
        assert_eq!(spaces.lines, 1);
        assert_eq!((spaces.atlas.width, spaces.atlas.height), (1, 1));
        approx(spaces.width, 75.0);
        assert_eq!(spaces.quads.len(), 0);

        let missing = shape_text(&font, &request("\u{0431}")).unwrap();
        assert!(missing.quads.is_empty());
        assert!(missing.atlas.glyphs.is_empty());
        approx(missing.width, 50.0);
        assert_eq!(missing.lines, 1);

        let mixed = shape_text(&font, &request("A\u{0431}V")).unwrap();
        assert_eq!(mixed.quads.len(), 2);
        assert_eq!(mixed.quads[0].glyph, Some(1));
        assert_eq!(mixed.quads[1].glyph, Some(2));
        approx(mixed.quads[0].rect[0], 0.0);
        approx(mixed.quads[1].rect[0], 110.0);
        assert_eq!(mixed.atlas.glyphs.len(), 2);
    }

    #[test]
    fn rejects_invalid_sizes_dpi_widths_and_atlas_bounds() {
        let font = kerned_font();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
            let mut req = request("A");
            req.font_size = bad;
            assert!(
                matches!(shape_text(&font, &req), Err(UiTextError::InvalidSize)),
                "font_size {bad} must be rejected"
            );
        }
        let mut too_big = request("A");
        too_big.font_size = 1_000.0;
        too_big.dpi_scale = 2.0;
        assert!(matches!(
            shape_text(&font, &too_big),
            Err(UiTextError::InvalidSize)
        ));
        let mut overflow = request("");
        overflow.font_size = f32::MAX;
        overflow.dpi_scale = 0.25;
        assert!(matches!(
            shape_text(&font, &overflow),
            Err(UiTextError::InvalidSize)
        ));

        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            0.2,
            8.1,
            -1.0,
        ] {
            let mut req = request("A");
            req.dpi_scale = bad;
            assert!(
                matches!(shape_text(&font, &req), Err(UiTextError::InvalidDpi)),
                "dpi_scale {bad} must be rejected"
            );
        }
        for good in [MIN_DPI_SCALE, MAX_DPI_SCALE] {
            let mut req = request("");
            req.font_size = 10.0;
            req.dpi_scale = good;
            assert!(shape_text(&font, &req).is_ok());
        }
        let mut max_pixel = request("");
        max_pixel.font_size = MAX_PIXEL_SIZE;
        max_pixel.dpi_scale = 1.0;
        assert!(shape_text(&font, &max_pixel).is_ok());

        for bad in [
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            Some(0.0),
            Some(-1.0),
        ] {
            let mut req = request("");
            req.max_width = bad;
            assert!(
                matches!(shape_text(&font, &req), Err(UiTextError::InvalidSize)),
                "max_width {bad:?} must be rejected"
            );
        }
        let mut max_width_overflow = request("");
        max_width_overflow.max_width = Some(f32::MAX);
        max_width_overflow.dpi_scale = 8.0;
        assert!(matches!(
            shape_text(&font, &max_width_overflow),
            Err(UiTextError::InvalidSize)
        ));

        for bad in [0, MAX_ATLAS_WIDTH + 1, u32::MAX] {
            let mut req = request("A");
            req.atlas_max_width = bad;
            assert!(
                matches!(shape_text(&font, &req), Err(UiTextError::InvalidSize)),
                "atlas_max_width {bad} must be rejected"
            );
        }
        let mut max_atlas = request("A");
        max_atlas.atlas_max_width = MAX_ATLAS_WIDTH;
        assert!(shape_text(&font, &max_atlas).is_ok());

        let mut tiny_atlas = request("A");
        tiny_atlas.atlas_max_width = 10;
        assert!(matches!(
            shape_text(&font, &tiny_atlas),
            Err(UiTextError::Font(FontError::InvalidSize))
        ));
    }

    #[test]
    fn rejects_text_over_character_limit() {
        let font = kerned_font();
        let at_limit = " ".repeat(MAX_TEXT_CHARS);
        assert!(shape_text(&font, &request(&at_limit)).is_ok());

        let over_limit = " ".repeat(MAX_TEXT_CHARS + 1);
        assert!(matches!(
            shape_text(&font, &request(&over_limit)),
            Err(UiTextError::TextTooLong)
        ));

        let multibyte = "\u{1f600}".repeat(MAX_TEXT_CHARS + 1);
        assert!(matches!(
            shape_text(&font, &request(&multibyte)),
            Err(UiTextError::TextTooLong)
        ));
    }

    #[test]
    fn quad_limit_and_geometry_guards_reject_bad_values() {
        assert!(ensure_quad_limit(0).is_ok());
        assert!(ensure_quad_limit(MAX_QUADS).is_ok());
        assert!(matches!(
            ensure_quad_limit(MAX_QUADS + 1),
            Err(UiTextError::TooManyQuads)
        ));

        assert!(validate_quad_geometry([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]).is_ok());
        assert!(matches!(
            validate_quad_geometry([f32::NAN, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_quad_geometry([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, f32::INFINITY, 1.0]),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_quad_geometry([0.0, 0.0, 1.0, 1.0], [0.0, -0.1, 1.0, 1.0]),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_quad_geometry([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.1, 1.0]),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_quad_geometry([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(validate_metrics(10.0, 20.0, 12.0).is_ok());
        assert!(matches!(
            validate_metrics(f32::NAN, 20.0, 12.0),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_metrics(10.0, -1.0, 12.0),
            Err(UiTextError::InvalidGeometry)
        ));
        assert!(matches!(
            validate_metrics(10.0, 20.0, 0.0),
            Err(UiTextError::InvalidGeometry)
        ));
    }

    #[test]
    fn shaping_is_deterministic_with_uv_bounds_and_layout_order() {
        let font = kerned_font();
        let req = request("AV AV\nAV");
        let shaper = BasicTextShaper::new();
        let dynamic: &dyn TextShaper = &shaper;
        let first = dynamic.shape(&font, &req).unwrap();
        let second = shape_text(&font, &req).unwrap();
        assert_shaped_eq(&first, &second);

        assert_eq!(first.lines, 2);
        assert_eq!(first.quads.len(), 6);
        for quad in &first.quads {
            for value in quad.rect {
                assert!(value.is_finite());
            }
            assert!(quad.rect[2] > 0.0 && quad.rect[3] > 0.0);
            for value in quad.uv {
                assert!(value.is_finite());
                assert!((0.0..=1.0).contains(&value));
            }
        }

        let layout = layout_text(&font, "AV AV\nAV", 100.0, None).unwrap();
        let expected: Vec<u16> = layout
            .glyphs
            .iter()
            .filter(|glyph| glyph.ch != ' ')
            .filter_map(|glyph| glyph.glyph)
            .collect();
        let actual: Vec<u16> = first.quads.iter().filter_map(|quad| quad.glyph).collect();
        assert_eq!(actual, expected);
        assert_eq!(actual, vec![1, 2, 1, 2, 1, 2]);
        approx(first.quads[0].rect[1], 0.0);
        approx(first.quads[2].rect[1], 0.0);
        approx(first.quads[4].rect[1], 120.0);
    }

    #[test]
    fn error_display_and_source_chain() {
        let font_error: UiTextError = FontError::InvalidSize.into();
        let _: &dyn std::error::Error = &font_error;
        assert!(font_error.to_string().contains("font"));
        assert!(std::error::Error::source(&font_error).is_some());

        let text_error: UiTextError = TextError::InvalidSize.into();
        assert!(text_error.to_string().contains("layout"));
        assert!(std::error::Error::source(&text_error).is_some());

        let standalone = [
            UiTextError::InvalidSize,
            UiTextError::InvalidDpi,
            UiTextError::TextTooLong,
            UiTextError::TooManyQuads,
            UiTextError::InvalidGeometry,
        ];
        for error in standalone {
            let _: &dyn std::error::Error = &error;
            assert!(!error.to_string().is_empty());
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
