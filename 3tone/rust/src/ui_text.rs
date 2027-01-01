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
//!   [`crate::ui::render_text_layout`]: the quad top is `baseline_y - top`.
//! - [`TextQuad::uv`] is `[u0, v0, u1, v1]` normalized within `atlas`.
//! - [`ShapedText`] metrics (`width`, `height`, `line_height`) are logical
//!   pixels; [`FontAtlas::font_size`] is the physical pixel size.
//!
//! # Draw-list integration contract
//! [`push_shaped_text`] converts a [`ShapedText`] into [`UiDrawList`] geometry:
//! - `origin` is in logical pixels (top-left of the shaped text block) and
//!   [`TextQuad::rect`] stays logical, so every emitted physical vertex is
//!   `(origin + rect) * pixels_per_point`. `pixels_per_point` must be finite
//!   and within `MIN_DPI_SCALE..=MAX_DPI_SCALE`; `origin` must be finite.
//! - Each `TextQuad` becomes one [`UiVertex`] TL/TR/BR/BL quad with the quad UV
//!   and straight color, local indices `[0, 1, 2, 0, 2, 3]`, `atlas_id`,
//!   [`UiShader::Text`], and flags `0`, pushed through [`UiDrawList::push_quad`]
//!   in `shaped.quads` order.
//! - The atlas is registered in [`UiDrawList::textures`] as
//!   `TextureFormat::Rgba8` with `width = atlas.width`,
//!   `height = atlas.height`, and `data = atlas.texture.rgba8`. If the same
//!   `atlas_id` is already registered with matching format/size/data the
//!   request is reused without duplication; any mismatch is
//!   [`UiTextError::AtlasConflict`]. An empty shaped text (`0` quads) adds no
//!   quad and no texture request and returns `0`.
//! - [`DEFAULT_TEXT_ATLAS_ID`] is the conventional text atlas id; id `0` is
//!   reserved for solid [`UiShader::Rect`] geometry in `ui_immediate`.
//! - All placement, geometry, atlas conflict, texture-budget, and draw-list
//!   budget checks run before any mutation. Any error (including mapped
//!   [`UiError`] limits) leaves the draw list unchanged, and batches preserve
//!   submission order exactly (same rules as [`UiDrawList::push_quad`]).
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
use crate::ui_core::{
    Color, TextureFormat, TextureRequest, UiDrawList, UiError, UiLimits, UiQuad, UiShader,
    UiVertex, Vec2,
};

/// Default text atlas id used by [`draw_text`].
///
/// Id `0` is reserved for solid [`UiShader::Rect`] geometry in `ui_immediate`,
/// so the conventional text atlas starts at `1`.
pub const DEFAULT_TEXT_ATLAS_ID: u32 = 1;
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
/// Maximum atlas page height accepted when validating shaped atlas dimensions.
pub const MAX_ATLAS_HEIGHT: u32 = 4_096;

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
    /// Computed quad geometry is non-finite, UV falls outside the atlas, or
    /// physical coordinates overflowed.
    InvalidGeometry,
    /// Draw-list `origin` contains a non-finite coordinate.
    InvalidOrigin,
    /// `atlas_id` is already registered in the draw list with a different
    /// format, dimensions, or pixel data.
    AtlasConflict {
        /// Conflicting atlas identifier.
        atlas_id: u32,
    },
    /// Underlying [`UiDrawList`] operation failed (limits, validation, overflow).
    Ui(UiError),
}

impl fmt::Display for UiTextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Font(error) => write!(f, "ошибка шрифта текста UI: {error}"),
            Self::Text(error) => write!(f, "ошибка раскладки текста UI: {error}"),
            Self::InvalidSize => {
                f.write_str("размер текста UI, ширина или ширина атласа вне допустимого диапазона")
            }
            Self::InvalidDpi => {
                write!(
                    f,
                    "масштаб DPI текста UI должен быть конечным и находиться в диапазоне {MIN_DPI_SCALE}..={MAX_DPI_SCALE}"
                )
            }
            Self::TextTooLong => {
                write!(f, "текст UI превышает лимит в {MAX_TEXT_CHARS} символов")
            }
            Self::TooManyQuads => write!(f, "текст UI превышает лимит в {MAX_QUADS} квадов"),
            Self::InvalidGeometry => {
                f.write_str("текст UI дал нечисловую геометрию или UV вне атласа")
            }
            Self::InvalidOrigin => f.write_str("начальная точка текста UI должна быть конечной"),
            Self::AtlasConflict { atlas_id } => write!(
                f,
                "идентификатор атласа текста UI {atlas_id} конфликтует с существующим запросом текстуры"
            ),
            Self::Ui(error) => write!(f, "ошибка списка отрисовки текста UI: {error}"),
        }
    }
}

impl std::error::Error for UiTextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Font(error) => Some(error),
            Self::Text(error) => Some(error),
            Self::Ui(error) => Some(error),
            Self::InvalidSize
            | Self::InvalidDpi
            | Self::TextTooLong
            | Self::TooManyQuads
            | Self::InvalidGeometry
            | Self::InvalidOrigin
            | Self::AtlasConflict { .. } => None,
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

impl From<UiError> for UiTextError {
    fn from(value: UiError) -> Self {
        Self::Ui(value)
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

fn validate_placement(origin: [f32; 2], pixels_per_point: f32) -> Result<(), UiTextError> {
    if !pixels_per_point.is_finite() || !(MIN_DPI_SCALE..=MAX_DPI_SCALE).contains(&pixels_per_point)
    {
        return Err(UiTextError::InvalidDpi);
    }
    if !origin.iter().all(|value| value.is_finite()) {
        return Err(UiTextError::InvalidOrigin);
    }
    Ok(())
}

fn build_draw_quad(
    atlas_id: u32,
    origin: [f32; 2],
    pixels_per_point: f32,
    quad: &TextQuad,
) -> Result<UiQuad, UiTextError> {
    validate_quad_geometry(quad.rect, quad.uv)?;
    let left = origin[0] + quad.rect[0];
    let top = origin[1] + quad.rect[1];
    let right = left + quad.rect[2];
    let bottom = top + quad.rect[3];
    let x0 = left * pixels_per_point;
    let y0 = top * pixels_per_point;
    let x1 = right * pixels_per_point;
    let y1 = bottom * pixels_per_point;
    if ![x0, y0, x1, y1].iter().all(|value| value.is_finite())
        || [x0, y0, x1, y1]
            .iter()
            .any(|value| value.abs() > u32::MAX as f32)
    {
        return Err(UiTextError::InvalidGeometry);
    }
    let color = Color::new(quad.color[0], quad.color[1], quad.color[2], quad.color[3]);
    let [u0, v0, u1, v1] = quad.uv;
    let vertices = [
        UiVertex::new(Vec2::new(x0, y0), Vec2::new(u0, v0), color, 0),
        UiVertex::new(Vec2::new(x1, y0), Vec2::new(u1, v0), color, 0),
        UiVertex::new(Vec2::new(x1, y1), Vec2::new(u1, v1), color, 0),
        UiVertex::new(Vec2::new(x0, y1), Vec2::new(u0, v1), color, 0),
    ];
    Ok(UiQuad::new(
        atlas_id,
        UiShader::Text,
        vertices,
        [0, 1, 2, 0, 2, 3],
    ))
}

fn validate_atlas_dimensions(width: u32, height: u32, data: &[u8]) -> Result<(), UiTextError> {
    if width == 0 || height == 0 || width > MAX_ATLAS_WIDTH || height > MAX_ATLAS_HEIGHT {
        return Err(UiTextError::InvalidGeometry);
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(UiTextError::InvalidGeometry)?;
    let expected = pixels.checked_mul(4).ok_or(UiTextError::InvalidGeometry)?;
    if data.len() != expected {
        return Err(UiTextError::InvalidGeometry);
    }
    Ok(())
}

fn prepare_atlas_request(
    list: &UiDrawList,
    shaped: &ShapedText,
    atlas_id: u32,
) -> Result<Option<TextureRequest>, UiTextError> {
    let width = shaped.atlas.width;
    let height = shaped.atlas.height;
    let data = &shaped.atlas.texture.rgba8;
    validate_atlas_dimensions(width, height, data)?;
    if let Some(existing) = list.textures.get(atlas_id) {
        if existing.format != TextureFormat::Rgba8
            || existing.width != width
            || existing.height != height
            || existing.data.as_slice() != data.as_slice()
        {
            return Err(UiTextError::AtlasConflict { atlas_id });
        }
        return Ok(None);
    }
    let request = TextureRequest::new(atlas_id, width, height, TextureFormat::Rgba8, data.clone())?;
    UiLimits::DEFAULT.check_textures(list.textures.len().saturating_add(1))?;
    Ok(Some(request))
}

fn preflight_quads(list: &UiDrawList, atlas_id: u32, quad_count: usize) -> Result<(), UiError> {
    let limits = UiLimits::DEFAULT;
    let vertices = quad_count
        .checked_mul(4)
        .ok_or(UiError::ArithmeticOverflow("text quad vertices"))?;
    let indices = quad_count
        .checked_mul(6)
        .ok_or(UiError::ArithmeticOverflow("text quad indices"))?;
    let total_vertices = list
        .total_vertices()
        .checked_add(vertices)
        .ok_or(UiError::ArithmeticOverflow("text total vertices"))?;
    limits.check_total_vertices(total_vertices)?;
    let total_indices = list
        .total_indices()
        .checked_add(indices)
        .ok_or(UiError::ArithmeticOverflow("text total indices"))?;
    limits.check_total_indices(total_indices)?;

    let scissor = list.current_clip();
    let mut base_vertices = 0_usize;
    let mut base_indices = 0_usize;
    let mut needs_new_batch = true;
    if let Some(last) = list.batches.last() {
        if last.atlas_id == atlas_id && last.shader == UiShader::Text && last.scissor == scissor {
            base_vertices = last.vertices.len();
            base_indices = last.indices.len();
            needs_new_batch = false;
        }
    }
    if needs_new_batch {
        limits.check_batches(list.batches.len().saturating_add(1))?;
    }
    let batch_vertices = base_vertices
        .checked_add(vertices)
        .ok_or(UiError::ArithmeticOverflow("text batch vertices"))?;
    let batch_indices = base_indices
        .checked_add(indices)
        .ok_or(UiError::ArithmeticOverflow("text batch indices"))?;
    limits.check_vertices_per_batch(batch_vertices)?;
    limits.check_indices_per_batch(batch_indices)?;
    u32::try_from(batch_vertices)
        .map_err(|_| UiError::ArithmeticOverflow("text batch vertex count"))?;
    Ok(())
}

/// Append a shaped text block to `list` as Text quads and register its atlas.
///
/// `origin` is the logical top-left of the shaped text block; `rect` values in
/// `shaped.quads` are logical pixels as well, so physical vertex positions are
/// `(origin + rect) * pixels_per_point`. `pixels_per_point` must be finite and
/// within `MIN_DPI_SCALE..=MAX_DPI_SCALE`; `origin` must be finite.
///
/// The atlas is registered once under `atlas_id` as `TextureFormat::Rgba8`
/// (`width`, `height`, and `data` copied from `shaped.atlas`). Reusing the same
/// id with matching format/size/data does not duplicate the request; any
/// mismatch returns [`UiTextError::AtlasConflict`]. Empty text returns `0`
/// without adding a texture request or batch.
///
/// All validation (placement, per-quad geometry, atlas conflict, texture and
/// draw-list budgets) happens before the first mutation, so any error leaves
/// `list` unchanged. Quads are pushed in `shaped.quads` order through
/// [`UiDrawList::push_quad`], preserving its batch and index ordering rules.
pub fn push_shaped_text(
    list: &mut UiDrawList,
    shaped: &ShapedText,
    atlas_id: u32,
    origin: [f32; 2],
    pixels_per_point: f32,
) -> Result<usize, UiTextError> {
    validate_placement(origin, pixels_per_point)?;
    if shaped.quads.is_empty() {
        return Ok(0);
    }
    ensure_quad_limit(shaped.quads.len())?;
    let mut quads = Vec::with_capacity(shaped.quads.len());
    for text_quad in &shaped.quads {
        quads.push(build_draw_quad(
            atlas_id,
            origin,
            pixels_per_point,
            text_quad,
        )?);
    }
    let request = prepare_atlas_request(list, shaped, atlas_id)?;
    preflight_quads(list, atlas_id, quads.len())?;
    if let Some(request) = request {
        list.textures_mut().push(request)?;
    }
    let count = quads.len();
    for quad in quads {
        list.push_quad(quad)?;
    }
    Ok(count)
}

/// Shape `request` with `shaper` and append the result to `list` via
/// [`push_shaped_text`].
///
/// Returns the produced [`ShapedText`] (metrics and quads). Placement is
/// validated before shaping, and a shaping or push error leaves `list`
/// unchanged.
pub fn shape_and_draw_text(
    font: &Font,
    request: &TextShapeRequest<'_>,
    shaper: &dyn TextShaper,
    list: &mut UiDrawList,
    atlas_id: u32,
    origin: [f32; 2],
    pixels_per_point: f32,
) -> Result<ShapedText, UiTextError> {
    validate_placement(origin, pixels_per_point)?;
    let shaped = shaper.shape(font, request)?;
    push_shaped_text(list, &shaped, atlas_id, origin, pixels_per_point)?;
    Ok(shaped)
}

/// Convenience wrapper shaping `request` with [`BasicTextShaper`] and drawing
/// it at [`DEFAULT_TEXT_ATLAS_ID`].
///
/// `origin` is in logical pixels. The request's `dpi_scale` drives both glyph
/// rasterization and the physical-pixel scaling (`pixels_per_point`), matching
/// the coordinate contract of [`shape_text`].
pub fn draw_text(
    font: &Font,
    request: &TextShapeRequest<'_>,
    list: &mut UiDrawList,
    origin: [f32; 2],
) -> Result<ShapedText, UiTextError> {
    shape_and_draw_text(
        font,
        request,
        &BasicTextShaper::new(),
        list,
        DEFAULT_TEXT_ATLAS_ID,
        origin,
        request.dpi_scale,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::TextureAsset;
    use crate::font::test_support;
    use crate::ui::layout_text;
    use crate::ui_core::{Rect, UiLimitKind};
    use crate::ui_render::{render_draw_list, UiSurface};
    use std::collections::BTreeMap;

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
        let font_text = font_error.to_string();
        assert!(font_text.contains("шрифта"));
        assert!(std::error::Error::source(&font_error).is_some());

        let text_error: UiTextError = TextError::InvalidSize.into();
        let text_text = text_error.to_string();
        assert!(text_text.contains("раскладки"));
        assert!(std::error::Error::source(&text_error).is_some());

        let ui_error: UiTextError = UiError::ArithmeticOverflow("test").into();
        let ui_text = ui_error.to_string();
        assert!(ui_text.contains("списка отрисовки"));
        assert!(std::error::Error::source(&ui_error).is_some());

        let standalone = [
            UiTextError::InvalidSize,
            UiTextError::InvalidDpi,
            UiTextError::TextTooLong,
            UiTextError::TooManyQuads,
            UiTextError::InvalidGeometry,
            UiTextError::InvalidOrigin,
            UiTextError::AtlasConflict { atlas_id: 7 },
        ];
        for error in standalone {
            let _: &dyn std::error::Error = &error;
            let message = error.to_string();
            assert!(!message.is_empty());
            assert!(
                message
                    .chars()
                    .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'),
                "message should contain Cyrillic: {message}"
            );
            assert!(std::error::Error::source(&error).is_none());
        }
        assert!(UiTextError::AtlasConflict { atlas_id: 7 }
            .to_string()
            .contains('7'));
    }

    fn assert_vertex_eq(
        actual: &UiVertex,
        expected_pos: [f32; 2],
        expected_uv: [f32; 2],
        color: Color,
    ) {
        approx(actual.pos.x, expected_pos[0]);
        approx(actual.pos.y, expected_pos[1]);
        approx(actual.uv.x, expected_uv[0]);
        approx(actual.uv.y, expected_uv[1]);
        assert_eq!(actual.color, color);
        assert_eq!(actual.flags, 0);
    }

    fn text_quads_in_batch(batch: &crate::ui_core::UiBatch) -> Vec<UiQuad> {
        let mut quads = Vec::new();
        for chunk in batch.vertices.chunks_exact(4) {
            let mut vertices = [UiVertex::default(); 4];
            vertices.copy_from_slice(chunk);
            quads.push(UiQuad::new(
                batch.atlas_id,
                batch.shader,
                vertices,
                [0, 1, 2, 0, 2, 3],
            ));
        }
        quads
    }

    #[test]
    fn push_shaped_text_emits_vertices_uv_colors_and_atlas() {
        assert_eq!(DEFAULT_TEXT_ATLAS_ID, 1);
        let font = kerned_font();
        let mut colored = request("AV");
        colored.color = [12, 34, 56, 200];
        let shaped = shape_text(&font, &colored).unwrap();
        assert_eq!(shaped.quads.len(), 2);

        let origin = [10.0, 20.0];
        let mut list = UiDrawList::new();
        let pushed =
            push_shaped_text(&mut list, &shaped, DEFAULT_TEXT_ATLAS_ID, origin, 1.0).unwrap();
        assert_eq!(pushed, 2);
        assert_eq!(list.batches.len(), 1);
        let batch = &list.batches[0];
        assert_eq!(batch.atlas_id, DEFAULT_TEXT_ATLAS_ID);
        assert_eq!(batch.shader, UiShader::Text);
        assert_eq!(batch.vertices.len(), 8);
        assert_eq!(batch.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        assert!(list.validate().is_ok());

        for (quad_index, text_quad) in shaped.quads.iter().enumerate() {
            let rect = text_quad.rect;
            let x0 = origin[0] + rect[0];
            let y0 = origin[1] + rect[1];
            let x1 = x0 + rect[2];
            let y1 = y0 + rect[3];
            let [u0, v0, u1, v1] = text_quad.uv;
            let color = Color::new(
                text_quad.color[0],
                text_quad.color[1],
                text_quad.color[2],
                text_quad.color[3],
            );
            let base = quad_index * 4;
            let vertices = &batch.vertices[base..base + 4];
            assert_vertex_eq(&vertices[0], [x0, y0], [u0, v0], color);
            assert_vertex_eq(&vertices[1], [x1, y0], [u1, v0], color);
            assert_vertex_eq(&vertices[2], [x1, y1], [u1, v1], color);
            assert_vertex_eq(&vertices[3], [x0, y1], [u0, v1], color);
        }

        assert_eq!(list.textures.len(), 1);
        let request = list.textures.get(DEFAULT_TEXT_ATLAS_ID).unwrap();
        assert_eq!(request.atlas_id, DEFAULT_TEXT_ATLAS_ID);
        assert_eq!(request.format, TextureFormat::Rgba8);
        assert_eq!(request.width, shaped.atlas.width);
        assert_eq!(request.height, shaped.atlas.height);
        assert_eq!(request.data, shaped.atlas.texture.rgba8);
    }

    #[test]
    fn push_shaped_text_scales_physical_vertices_by_pixels_per_point() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        let origin = [10.0, 20.0];
        let mut unit = UiDrawList::new();
        assert_eq!(
            push_shaped_text(&mut unit, &shaped, 1, origin, 1.0).unwrap(),
            2
        );
        let mut double = UiDrawList::new();
        assert_eq!(
            push_shaped_text(&mut double, &shaped, 1, origin, 2.0).unwrap(),
            2
        );
        assert_eq!(double.batches.len(), 1);
        let unit_vertices = &unit.batches[0].vertices;
        let double_vertices = &double.batches[0].vertices;
        assert_eq!(unit_vertices.len(), double_vertices.len());
        for (base, scaled) in unit_vertices.iter().zip(double_vertices) {
            approx(scaled.pos.x, base.pos.x * 2.0);
            approx(scaled.pos.y, base.pos.y * 2.0);
            assert_eq!(scaled.uv, base.uv);
            assert_eq!(scaled.color, base.color);
            assert_eq!(scaled.flags, 0);
        }
        assert_eq!(
            double.textures.get(1).map(|request| &request.data),
            Some(&shaped.atlas.texture.rgba8)
        );
        assert!(double.validate().is_ok());
    }

    #[test]
    fn push_shaped_text_reuses_matching_atlas_and_rejects_conflicts() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        let mut list = UiDrawList::new();
        assert_eq!(
            push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], 1.0).unwrap(),
            2
        );
        assert_eq!(
            push_shaped_text(&mut list, &shaped, 1, [4.0, 6.0], 1.0).unwrap(),
            2
        );
        assert_eq!(list.textures.len(), 1);
        assert_eq!(list.batches.len(), 1);
        assert_eq!(list.batches[0].vertices.len(), 16);
        assert_eq!(list.batches[0].indices.len(), 24);

        let snapshot = list.clone();
        let other = shape_text(&font, &request("A")).unwrap();
        let error = push_shaped_text(&mut list, &other, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::AtlasConflict { atlas_id: 1 }));
        assert_eq!(list, snapshot);

        let mut altered = shaped.clone();
        altered.atlas.texture.rgba8[0] ^= 0xFF;
        let error = push_shaped_text(&mut list, &altered, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::AtlasConflict { atlas_id: 1 }));
        assert_eq!(list, snapshot);

        let mut metadata_only = UiDrawList::new();
        metadata_only
            .textures_mut()
            .request(
                1,
                shaped.atlas.width,
                shaped.atlas.height,
                TextureFormat::Alpha8,
            )
            .unwrap();
        let metadata_snapshot = metadata_only.clone();
        let error = push_shaped_text(&mut metadata_only, &shaped, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::AtlasConflict { atlas_id: 1 }));
        assert_eq!(metadata_only, metadata_snapshot);
    }

    #[test]
    fn push_shaped_text_skips_empty_text_and_validates_placement() {
        let font = kerned_font();
        let empty = shape_text(&font, &request("")).unwrap();
        let mut list = UiDrawList::new();
        assert_eq!(
            push_shaped_text(&mut list, &empty, 1, [0.0, 0.0], 1.0).unwrap(),
            0
        );
        assert_eq!(list, UiDrawList::new());
        assert!(list.textures.is_empty());
        assert!(list.batches.is_empty());

        let spaces = shape_text(&font, &request("   ")).unwrap();
        assert_eq!(
            push_shaped_text(&mut list, &spaces, 1, [0.0, 0.0], 1.0).unwrap(),
            0
        );
        assert_eq!(list, UiDrawList::new());
        assert!(matches!(
            push_shaped_text(&mut list, &empty, 1, [0.0, 0.0], 0.0),
            Err(UiTextError::InvalidDpi)
        ));
        assert!(matches!(
            push_shaped_text(&mut list, &empty, 1, [f32::NAN, 0.0], 1.0),
            Err(UiTextError::InvalidOrigin)
        ));
        assert_eq!(list, UiDrawList::new());
    }

    #[test]
    fn push_shaped_text_preserves_batch_order_across_atlases_and_shaders() {
        let font = kerned_font();
        let white = shape_text(&font, &request("AV")).unwrap();
        let mut red_request = request("AV");
        red_request.color = [255, 0, 0, 255];
        let red = shape_text(&font, &red_request).unwrap();
        let mut list = UiDrawList::new();
        push_shaped_text(&mut list, &white, 1, [0.0, 0.0], 1.0).unwrap();
        push_shaped_text(&mut list, &red, 2, [0.0, 0.0], 1.0).unwrap();
        push_shaped_text(&mut list, &white, 1, [0.0, 0.0], 1.0).unwrap();
        assert_eq!(list.batches.len(), 3);
        assert_eq!(
            list.batches
                .iter()
                .map(|batch| batch.atlas_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 1]
        );
        assert!(list
            .batches
            .iter()
            .all(|batch| batch.shader == UiShader::Text));
        assert!(list.batches[0]
            .vertices
            .iter()
            .all(|vertex| vertex.color == Color::WHITE));
        assert!(list.batches[1]
            .vertices
            .iter()
            .all(|vertex| vertex.color == Color::RED));
        assert!(list.batches[2]
            .vertices
            .iter()
            .all(|vertex| vertex.color == Color::WHITE));
        for batch in &list.batches {
            assert_eq!(batch.vertices.len(), 8);
            assert_eq!(batch.indices.len(), 12);
        }
        assert_eq!(list.textures.len(), 2);
        assert!(list.textures.get(1).is_some());
        assert!(list.textures.get(2).is_some());
        assert!(list.validate().is_ok());

        let mut mixed = UiDrawList::new();
        let rect_a = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(8.0, 8.0)).unwrap();
        let rect_b = Rect::new(Vec2::new(20.0, 0.0), Vec2::new(28.0, 8.0)).unwrap();
        mixed.rect(rect_a, Color::WHITE, 0, UiShader::Rect).unwrap();
        push_shaped_text(&mut mixed, &white, 1, [2.0, 2.0], 1.0).unwrap();
        mixed.rect(rect_b, Color::BLUE, 0, UiShader::Rect).unwrap();
        assert_eq!(mixed.batches.len(), 3);
        assert_eq!(
            mixed
                .batches
                .iter()
                .map(|batch| batch.shader)
                .collect::<Vec<_>>(),
            vec![UiShader::Rect, UiShader::Text, UiShader::Rect]
        );
        assert_eq!(
            mixed
                .batches
                .iter()
                .map(|batch| batch.atlas_id)
                .collect::<Vec<_>>(),
            vec![0, 1, 0]
        );
        assert_eq!(mixed.batches[0].vertices.len(), 4);
        assert_eq!(mixed.batches[1].vertices.len(), 8);
        assert_eq!(mixed.batches[2].vertices.len(), 4);
        assert!(mixed.validate().is_ok());

        let parsed = text_quads_in_batch(&mixed.batches[1]);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].shader, UiShader::Text);
    }

    #[test]
    fn push_shaped_text_rejects_bad_placement_geometry_and_limits_atomically() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        let empty = UiDrawList::new();

        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -1.0,
            0.2,
            8.1,
        ] {
            let mut list = UiDrawList::new();
            let error = push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], bad).unwrap_err();
            assert!(
                matches!(error, UiTextError::InvalidDpi),
                "ppp {bad} must be rejected"
            );
            assert_eq!(list, empty);
        }
        for good in [MIN_DPI_SCALE, MAX_DPI_SCALE] {
            let mut list = UiDrawList::new();
            assert!(push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], good).is_ok());
        }
        for bad_origin in [
            [f32::NAN, 0.0],
            [0.0, f32::NAN],
            [f32::INFINITY, 0.0],
            [0.0, f32::NEG_INFINITY],
        ] {
            let mut list = UiDrawList::new();
            let error = push_shaped_text(&mut list, &shaped, 1, bad_origin, 1.0).unwrap_err();
            assert!(matches!(error, UiTextError::InvalidOrigin));
            assert_eq!(list, empty);
        }

        let mut huge_rect = shaped.clone();
        huge_rect.quads[0].rect = [f32::MAX, 0.0, f32::MAX, 10.0];
        let mut list = UiDrawList::new();
        let error = push_shaped_text(&mut list, &huge_rect, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::InvalidGeometry));
        assert_eq!(list, empty);

        let mut bad_uv = shaped.clone();
        bad_uv.quads[0].uv[2] = 1.5;
        let error = push_shaped_text(&mut list, &bad_uv, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::InvalidGeometry));
        assert_eq!(list, empty);

        let error = push_shaped_text(&mut list, &shaped, 1, [f32::MAX, f32::MAX], 2.0).unwrap_err();
        assert!(matches!(error, UiTextError::InvalidGeometry));
        assert_eq!(list, empty);

        let mut many = shaped.clone();
        many.quads = vec![shaped.quads[0]; 16_385];
        let error = push_shaped_text(&mut list, &many, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(
            error,
            UiTextError::Ui(UiError::LimitExceeded {
                kind: UiLimitKind::VerticesPerBatch,
                ..
            })
        ));
        assert_eq!(list, empty);

        let mut too_many = shaped.clone();
        too_many.quads = vec![shaped.quads[0]; MAX_QUADS + 1];
        let error = push_shaped_text(&mut list, &too_many, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(error, UiTextError::TooManyQuads));
        assert_eq!(list, empty);

        let mut batches_full = UiDrawList::new();
        let rect = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(2.0, 2.0)).unwrap();
        for index in 0..UiLimits::DEFAULT.max_batches {
            batches_full
                .rect(rect, Color::WHITE, index as u32, UiShader::Rect)
                .unwrap();
        }
        let batches_snapshot = batches_full.clone();
        let error = push_shaped_text(&mut batches_full, &shaped, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(
            error,
            UiTextError::Ui(UiError::LimitExceeded {
                kind: UiLimitKind::Batches,
                ..
            })
        ));
        assert_eq!(batches_full, batches_snapshot);

        let mut textures_full = UiDrawList::new();
        for index in 0..UiLimits::DEFAULT.max_textures {
            textures_full
                .textures_mut()
                .request(100 + index as u32, 1, 1, TextureFormat::Alpha8)
                .unwrap();
        }
        let textures_snapshot = textures_full.clone();
        let error = push_shaped_text(&mut textures_full, &shaped, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(
            error,
            UiTextError::Ui(UiError::LimitExceeded {
                kind: UiLimitKind::Textures,
                ..
            })
        ));
        assert_eq!(textures_full, textures_snapshot);
    }

    #[test]
    fn shape_and_draw_text_and_draw_text_wrappers_register_and_draw() {
        let font = kerned_font();
        let shape_request = request("AV");
        let shaper = BasicTextShaper::new();
        let mut list = UiDrawList::new();
        let shaped = shape_and_draw_text(
            &font,
            &shape_request,
            &shaper,
            &mut list,
            3,
            [4.0, 5.0],
            2.0,
        )
        .unwrap();
        assert_eq!(shaped.quads.len(), 2);
        assert_eq!(list.batches.len(), 1);
        assert_eq!(list.batches[0].atlas_id, 3);
        assert_eq!(list.batches[0].shader, UiShader::Text);
        assert_eq!(list.batches[0].vertices.len(), 8);
        assert_eq!(
            list.textures.get(3).map(|entry| &entry.data),
            Some(&shaped.atlas.texture.rgba8)
        );
        assert!(list.validate().is_ok());

        let mut bad_list = UiDrawList::new();
        let mut bad_ppp_request = request("AV");
        assert!(matches!(
            shape_and_draw_text(
                &font,
                &bad_ppp_request,
                &shaper,
                &mut bad_list,
                3,
                [0.0, 0.0],
                0.0
            ),
            Err(UiTextError::InvalidDpi)
        ));
        assert_eq!(bad_list, UiDrawList::new());
        bad_ppp_request.font_size = 0.0;
        assert!(matches!(
            shape_and_draw_text(
                &font,
                &bad_ppp_request,
                &shaper,
                &mut bad_list,
                3,
                [0.0, 0.0],
                1.0
            ),
            Err(UiTextError::InvalidSize)
        ));
        assert_eq!(bad_list, UiDrawList::new());

        let mut dpi_request = request("AV");
        dpi_request.dpi_scale = 2.0;
        let mut drawn = UiDrawList::new();
        let shaped = draw_text(&font, &dpi_request, &mut drawn, [1.0, 2.0]).unwrap();
        assert_eq!(shaped.atlas.font_size, 200.0);
        assert_eq!(drawn.batches.len(), 1);
        assert_eq!(drawn.batches[0].atlas_id, DEFAULT_TEXT_ATLAS_ID);
        assert_eq!(drawn.batches[0].vertices.len(), 8);
        let quad = shaped.quads[0];
        let expected_x = (1.0 + quad.rect[0]) * 2.0;
        let expected_y = (2.0 + quad.rect[1]) * 2.0;
        approx(drawn.batches[0].vertices[0].pos.x, expected_x);
        approx(drawn.batches[0].vertices[0].pos.y, expected_y);
        assert_eq!(
            drawn
                .textures
                .get(DEFAULT_TEXT_ATLAS_ID)
                .map(|entry| &entry.data),
            Some(&shaped.atlas.texture.rgba8)
        );
        assert!(drawn.validate().is_ok());
    }

    fn load_cyrillic_ui_font() -> Option<Font> {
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
            if ['А', 'я', 'Ё', 'ё', 'Ж', 'Щ']
                .into_iter()
                .all(|ch| font.glyph_index(ch).is_some())
            {
                return Some(font);
            }
        }
        None
    }

    #[test]
    fn shapes_layouts_and_draws_cyrillic_text_with_system_font_when_available() {
        let Some(font) = load_cyrillic_ui_font() else {
            return;
        };
        let text = "Привет, мир! Ёжик в тумане 123";
        let non_space = text.chars().filter(|ch| !ch.is_whitespace()).count();
        assert_eq!(non_space, 25);
        let mut cyr_request = request(text);
        cyr_request.font_size = 24.0;
        cyr_request.atlas_max_width = 512_u32;
        let shaped = shape_text(&font, &cyr_request).unwrap();
        assert_eq!(shaped.quads.len(), non_space);
        assert!(shaped.width > 0.0 && shaped.height > 0.0);
        assert_eq!(shaped.lines, 1);
        assert!(shaped.line_height > 0.0);
        for quad in &shaped.quads {
            assert!(quad.rect.iter().all(|value| value.is_finite()));
            assert!(quad.rect[2] > 0.0 && quad.rect[3] > 0.0);
            assert!(quad.uv.iter().all(|value| (0.0..=1.0).contains(value)));
            assert!(quad.glyph.is_some_and(|glyph| glyph != 0));
        }
        // Determinism and the object-safe trait facade agree.
        let via_trait = BasicTextShaper::new().shape(&font, &cyr_request).unwrap();
        assert_shaped_eq(&shaped, &via_trait);
        assert_shaped_eq(&shaped, &shape_text(&font, &cyr_request).unwrap());

        // Layout keeps every character (spaces included) with nonzero width.
        let layout = layout_text(&font, text, 24.0, None).unwrap();
        assert_eq!(layout.glyphs.len(), text.chars().count());
        assert!(layout.width > 0.0);
        assert!(layout.glyphs.iter().all(|glyph| glyph.glyph.is_some()));
        approx(layout.width, shaped.width);
        approx(layout.height, shaped.height);

        // Wrapping at spaces produces multiple Russian lines without drops.
        let mut wrapped_request = cyr_request;
        wrapped_request.max_width = Some(shaped.width * 0.6);
        let wrapped = shape_text(&font, &wrapped_request).unwrap();
        assert!(wrapped.lines >= 2, "expected wrapped Russian lines");
        assert_eq!(wrapped.quads.len(), non_space);
        assert!(wrapped.height > shaped.height);
        assert!(wrapped.width <= shaped.width);

        // Drawing registers the atlas and valid text quads (nonempty geometry).
        let mut list = UiDrawList::new();
        let drawn = draw_text(&font, &cyr_request, &mut list, [10.0, 12.0]).unwrap();
        assert_eq!(drawn.quads.len(), non_space);
        assert_eq!(list.batches.len(), 1);
        assert_eq!(list.batches[0].vertices.len(), non_space * 4);
        assert_eq!(list.textures.len(), 1);
        assert!(list.validate().is_ok());

        // Kerning lookups for Cyrillic pairs stay finite and deterministic.
        let a = font.glyph_index('А').unwrap();
        let ya = font.glyph_index('Я').unwrap();
        let first = font.kerning_scaled(a, ya, 24.0);
        let second = font.kerning_scaled(a, ya, 24.0);
        assert!(first.is_finite());
        assert_eq!(first.to_bits(), second.to_bits());
    }

    #[test]
    fn cyrillic_text_on_latin_only_font_advances_without_panicking() {
        let font = plain_font();
        let shaped = shape_text(&font, &request("Привет, мир!")).unwrap();
        assert!(shaped.quads.is_empty());
        // Only the mapped space glyph may enter the atlas; Cyrillic glyphs are absent.
        assert!(shaped.atlas.glyphs.keys().all(|ch| *ch == ' '));
        for ch in ['П', 'р', 'и', 'в', 'е', 'т', 'м', 'и'] {
            assert!(!shaped.atlas.glyphs.contains_key(&ch));
        }
        assert_eq!(shaped.lines, 1);
        assert!(shaped.width > 0.0);
        let layout = layout_text(&font, "Привет, мир!", 100.0, None).unwrap();
        assert_eq!(layout.glyphs.len(), 12);
        assert!(layout
            .glyphs
            .iter()
            .filter(|glyph| glyph.ch != ' ')
            .all(|glyph| glyph.glyph.is_none()));
        assert_eq!(
            layout.glyphs.iter().filter(|glyph| glyph.ch == ' ').count(),
            1
        );
        let mut list = UiDrawList::new();
        let drawn = draw_text(&font, &request("Привет, мир!"), &mut list, [0.0, 0.0]).unwrap();
        assert!(drawn.quads.is_empty());
        assert!(list.is_empty());
        assert!(list.validate().is_ok());
    }

    #[test]
    fn rendered_shaped_text_is_visible_deterministic_and_preserves_background() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        let origin = [2.0, 2.0];
        let mut list = UiDrawList::new();
        assert_eq!(
            push_shaped_text(&mut list, &shaped, DEFAULT_TEXT_ATLAS_ID, origin, 1.0).unwrap(),
            2
        );
        let mut atlases = BTreeMap::new();
        for request in list.textures.iter() {
            assert_eq!(request.format, TextureFormat::Rgba8);
            let asset =
                TextureAsset::new(request.width, request.height, request.data.clone()).unwrap();
            atlases.insert(request.atlas_id, asset);
        }
        assert_eq!(atlases.len(), 1);

        let clear = [10, 20, 30, 255];
        let mut first = UiSurface::new(128, 128).unwrap();
        first.clear(clear);
        render_draw_list(&mut first, &list, &atlases).unwrap();
        let mut second = UiSurface::new(128, 128).unwrap();
        second.clear(clear);
        render_draw_list(&mut second, &list, &atlases).unwrap();
        assert_eq!(first.rgba8(), second.rgba8());

        let mut changed = 0_usize;
        let mut bright = 0_usize;
        for y in 0..128_u32 {
            for x in 0..128_u32 {
                let pixel = first.pixel(x, y).unwrap();
                let inside = (2..102).contains(&x) && (2..102).contains(&y);
                if inside {
                    if pixel != clear {
                        changed += 1;
                    }
                    if pixel[0] > 200 && pixel[1] > 200 && pixel[2] > 200 {
                        bright += 1;
                    }
                } else {
                    assert_eq!(pixel, clear, "background pixel ({x},{y}) changed");
                }
            }
        }
        assert!(changed > 0, "text must change pixels inside its bounds");
        assert!(bright > 0, "white text must produce bright pixels");
    }

    #[test]
    fn rejects_invalid_origin_and_dpi_and_limits() {
        let font = plain_font();
        let req = request("A");
        let shaped = shape_text(&font, &req).unwrap();
        let mut list = UiDrawList::new();
        let err = push_shaped_text(&mut list, &shaped, 1, [f32::NAN, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidOrigin));
        let err = push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], f32::INFINITY).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidDpi));

        let bad = TextShapeRequest {
            font_size: f32::NAN,
            ..req
        };
        let err = shape_text(&font, &bad).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidSize));
    }

    #[test]
    fn push_shaped_text_rejects_invalid_atlas_dimensions_and_is_atomic() {
        let font = kerned_font();
        let shaped = shape_text(&font, &request("AV")).unwrap();
        let mut list = UiDrawList::new();

        let mut bad_height = shaped.clone();
        bad_height.atlas.height = MAX_ATLAS_HEIGHT + 1;
        // Height limit is checked before data-length validation.
        let err = push_shaped_text(&mut list, &bad_height, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());

        let mut bad_width = shaped.clone();
        bad_width.atlas.width = 0;
        let err = push_shaped_text(&mut list, &bad_width, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());

        let mut bad_data = shaped.clone();
        bad_data.atlas.texture.rgba8.pop();
        let err = push_shaped_text(&mut list, &bad_data, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());

        let mut bad_rect = shaped.clone();
        bad_rect.quads[0].rect[2] = -1.0;
        let err = push_shaped_text(&mut list, &bad_rect, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());

        let mut bad_uv = shaped.clone();
        bad_uv.quads[0].uv[1] = f32::NAN;
        let err = push_shaped_text(&mut list, &bad_uv, 1, [0.0, 0.0], 1.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());

        let mut non_finite = shaped.clone();
        non_finite.quads[0].rect = [1.0e30, 1.0e30, 1.0e30, 1.0e30];
        let err = push_shaped_text(&mut list, &non_finite, 1, [1.0e30, 1.0e30], 8.0).unwrap_err();
        assert!(matches!(err, UiTextError::InvalidGeometry));
        assert_eq!(list, UiDrawList::new());
    }

    #[test]
    fn shape_and_push_benchmark_smoke_deterministic() {
        let font = plain_font();
        let req = TextShapeRequest {
            text: "AV AV AV AV AV AV AV AV",
            font_size: 16.0,
            max_width: Some(200.0),
            dpi_scale: 1.0,
            color: [255, 255, 255, 255],
            atlas_max_width: 256,
        };
        let mut fold: u64 = 0xcbf2_9ce4_8422_2325;
        let mut total_quads: usize = 0;
        for _ in 0..64 {
            let shaped = shape_text(&font, &req).unwrap();
            total_quads = total_quads.saturating_add(shaped.quads.len());
            fold ^= (shaped.quads.len() as u64).wrapping_mul(0x1000_0001);
            fold = fold.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            fold ^= u64::from(shaped.width.to_bits());
            fold ^= u64::from(shaped.height.to_bits()).rotate_left(17);
            fold ^= u64::from(shaped.line_height.to_bits()).rotate_left(33);
            for quad in &shaped.quads {
                for value in quad.rect {
                    fold ^= u64::from(value.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    fold = fold.rotate_left(5);
                }
                for value in quad.uv {
                    fold ^= u64::from(value.to_bits()).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    fold = fold.rotate_left(7);
                }
                for channel in quad.color {
                    fold ^= u64::from(channel);
                    fold = fold.wrapping_mul(131);
                }
                fold ^= u64::from(quad.glyph.unwrap_or(u16::MAX));
            }
            let mut list = UiDrawList::new();
            let pushed = push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], 1.0).unwrap();
            assert_eq!(pushed, shaped.quads.len());
            assert!(list.validate().is_ok());
            fold ^= (list.batches.len() as u64).wrapping_mul(17);
            fold ^= (list.total_vertices() as u64).wrapping_mul(31);
            fold ^= (list.total_indices() as u64).wrapping_mul(13);
        }
        // Deterministic fingerprint for this request/font/contract.
        assert_eq!(total_quads, 64 * 16);
        let expected = fold;
        // Re-run to confirm stability.
        let mut fold2: u64 = 0xcbf2_9ce4_8422_2325;
        let mut total_quads2: usize = 0;
        for _ in 0..64 {
            let shaped = shape_text(&font, &req).unwrap();
            total_quads2 = total_quads2.saturating_add(shaped.quads.len());
            fold2 ^= (shaped.quads.len() as u64).wrapping_mul(0x1000_0001);
            fold2 = fold2
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            fold2 ^= u64::from(shaped.width.to_bits());
            fold2 ^= u64::from(shaped.height.to_bits()).rotate_left(17);
            fold2 ^= u64::from(shaped.line_height.to_bits()).rotate_left(33);
            for quad in &shaped.quads {
                for value in quad.rect {
                    fold2 ^= u64::from(value.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    fold2 = fold2.rotate_left(5);
                }
                for value in quad.uv {
                    fold2 ^= u64::from(value.to_bits()).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    fold2 = fold2.rotate_left(7);
                }
                for channel in quad.color {
                    fold2 ^= u64::from(channel);
                    fold2 = fold2.wrapping_mul(131);
                }
                fold2 ^= u64::from(quad.glyph.unwrap_or(u16::MAX));
            }
            let mut list = UiDrawList::new();
            let pushed = push_shaped_text(&mut list, &shaped, 1, [0.0, 0.0], 1.0).unwrap();
            assert_eq!(pushed, shaped.quads.len());
            fold2 ^= (list.batches.len() as u64).wrapping_mul(17);
            fold2 ^= (list.total_vertices() as u64).wrapping_mul(31);
            fold2 ^= (list.total_indices() as u64).wrapping_mul(13);
        }
        assert_eq!(total_quads2, total_quads);
        assert_eq!(fold2, expected);
    }
}
