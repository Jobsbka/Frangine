//! Backend-independent UI layout and interaction primitives.

use std::fmt;

use crate::assets::TextureAsset;
use crate::font::{Font, FontError};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
/// Axis-aligned rectangle in logical pixels.
pub struct Rect {
    /// Left coordinate in pixels.
    pub x: f32,
    /// Top coordinate in pixels.
    pub y: f32,
    /// Width in pixels.
    pub width: f32,
    /// Height in pixels.
    pub height: f32,
}
impl Rect {
    #[must_use]
    /// Whether a point lies inside the rectangle (inclusive edges; empty for negative size).
    pub fn contains(self, point: [f32; 2]) -> bool {
        self.width >= 0.0
            && self.height >= 0.0
            && point[0] >= self.x
            && point[0] <= self.x + self.width
            && point[1] >= self.y
            && point[1] <= self.y + self.height
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Errors produced by UI widgets.
pub enum UiError {
    /// Rectangle or point geometry is non-finite or invalid.
    InvalidGeometry,
    /// Numeric value or range is non-finite or invalid.
    InvalidRange,
}
impl fmt::Display for UiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UI error: {self:?}")
    }
}
impl std::error::Error for UiError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Button interaction event for one update.
pub enum ButtonEvent {
    /// No interaction this frame.
    None,
    /// Button was pressed inside bounds.
    Pressed,
    /// Button was released.
    Released,
    /// Press and release completed inside bounds.
    Clicked,
}

#[derive(Clone, Debug)]
/// Clickable rectangular button widget.
pub struct Button {
    bounds: Rect,
    was_down: bool,
}
impl Button {
    /// Create a button with validated bounds.
    pub fn new(bounds: Rect) -> Result<Self, UiError> {
        validate_rect(bounds)?;
        Ok(Self {
            bounds,
            was_down: false,
        })
    }
    #[must_use]
    /// Return the button bounds.
    pub fn bounds(&self) -> Rect {
        self.bounds
    }
    /// Replace the bounds after validation.
    pub fn set_bounds(&mut self, bounds: Rect) -> Result<(), UiError> {
        validate_rect(bounds)?;
        self.bounds = bounds;
        Ok(())
    }
    /// Update button state from cursor position and pointer button state.
    pub fn update(&mut self, cursor: [f32; 2], down: bool) -> ButtonEvent {
        let inside = self.bounds.contains(cursor);
        let event = match (self.was_down, down) {
            (false, true) if inside => ButtonEvent::Pressed,
            (true, false) if inside => ButtonEvent::Clicked,
            (true, false) => ButtonEvent::Released,
            _ => ButtonEvent::None,
        };
        self.was_down = down && (self.was_down || inside);
        event
    }
}

#[derive(Clone, Debug)]
/// Draggable horizontal slider widget.
pub struct Slider {
    bounds: Rect,
    minimum: f32,
    maximum: f32,
    value: f32,
    dragging: bool,
}
impl Slider {
    /// Create a slider with validated bounds, range, and initial clamped value.
    pub fn new(bounds: Rect, minimum: f32, maximum: f32, value: f32) -> Result<Self, UiError> {
        validate_rect(bounds)?;
        if !minimum.is_finite() || !maximum.is_finite() || !value.is_finite() || maximum <= minimum
        {
            return Err(UiError::InvalidRange);
        }
        Ok(Self {
            bounds,
            minimum,
            maximum,
            value: value.clamp(minimum, maximum),
            dragging: false,
        })
    }
    #[must_use]
    /// Return the current slider value.
    pub fn value(&self) -> f32 {
        self.value
    }
    /// Set the value after clamping to the slider range.
    pub fn set_value(&mut self, value: f32) -> Result<(), UiError> {
        if !value.is_finite() {
            return Err(UiError::InvalidRange);
        }
        self.value = value.clamp(self.minimum, self.maximum);
        Ok(())
    }
    /// Returns `Some(new_value)` only when the value changes.
    pub fn update(&mut self, cursor: [f32; 2], down: bool) -> Result<Option<f32>, UiError> {
        if !cursor[0].is_finite() || !cursor[1].is_finite() {
            return Err(UiError::InvalidGeometry);
        }
        if down && self.bounds.contains(cursor) {
            self.dragging = true;
        }
        if !down {
            self.dragging = false;
        }
        if !self.dragging {
            return Ok(None);
        }
        let ratio = ((cursor[0] - self.bounds.x) / self.bounds.width).clamp(0.0, 1.0);
        let next = self.minimum + ratio * (self.maximum - self.minimum);
        if next == self.value {
            return Ok(None);
        }
        self.value = next;
        Ok(Some(next))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Main axis for linear layout.
pub enum LayoutDirection {
    /// Place children left to right.
    Horizontal,
    /// Place children top to bottom.
    Vertical,
}

/// Place fixed-size children with consistent spacing; returns positions in input order.
pub fn layout_linear(
    origin: [f32; 2],
    sizes: &[[f32; 2]],
    spacing: f32,
    direction: LayoutDirection,
) -> Result<Vec<[f32; 2]>, UiError> {
    if !origin.iter().all(|v| v.is_finite())
        || !spacing.is_finite()
        || spacing < 0.0
        || sizes.iter().flatten().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(UiError::InvalidGeometry);
    }
    let mut positions = Vec::with_capacity(sizes.len());
    let mut cursor = origin;
    for size in sizes {
        positions.push(cursor);
        match direction {
            LayoutDirection::Horizontal => {
                let next = cursor[0] + size[0] + spacing;
                if !next.is_finite() {
                    return Err(UiError::InvalidGeometry);
                }
                cursor[0] = next;
            }
            LayoutDirection::Vertical => {
                let next = cursor[1] + size[1] + spacing;
                if !next.is_finite() {
                    return Err(UiError::InvalidGeometry);
                }
                cursor[1] = next;
            }
        }
    }
    Ok(positions)
}

#[derive(Debug)]
/// Errors produced by UI text shaping.
pub enum TextError {
    /// Underlying font error.
    Font(FontError),
    /// Font size or max width is not finite/positive.
    InvalidSize,
}
impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Font(error) => write!(f, "UI text font error: {error}"),
            Self::InvalidSize => f.write_str("UI text size or width must be finite and positive"),
        }
    }
}
impl std::error::Error for TextError {}
impl From<FontError> for TextError {
    fn from(value: FontError) -> Self {
        Self::Font(value)
    }
}

#[derive(Clone, Debug, PartialEq)]
/// One positioned glyph in a shaped text layout.
pub struct TextGlyph {
    /// Source character.
    pub ch: char,
    /// Resolved glyph index, or `None` when missing.
    pub glyph: Option<u16>,
    /// Horizontal pen position in logical pixels.
    pub x: f32,
    /// Baseline position relative to the top of the text layout.
    pub baseline_y: f32,
    /// Zero-based line index.
    pub line: usize,
    /// Horizontal advance in logical pixels.
    pub advance: f32,
}

#[derive(Clone, Debug, PartialEq)]
/// Shaped text layout metrics and glyphs.
pub struct TextLayout {
    /// Positioned glyphs in draw order.
    pub glyphs: Vec<TextGlyph>,
    /// Total text width in logical pixels.
    pub width: f32,
    /// Total text height in logical pixels.
    pub height: f32,
    /// Line height in logical pixels.
    pub line_height: f32,
    /// Number of lines.
    pub lines: usize,
    /// Font size in logical pixels.
    pub font_size: f32,
}

fn pair_kerning(
    font: &Font,
    font_size: f32,
    left: Option<u16>,
    right: Option<u16>,
    ch: char,
) -> f32 {
    if ch == ' ' {
        return 0.0;
    }
    match (left, right) {
        (Some(left), Some(right)) => font.kerning_scaled(left, right, font_size),
        _ => 0.0,
    }
}

fn reflow_wrapped_tail(
    font: &Font,
    font_size: f32,
    line_height: f32,
    glyphs: &mut Vec<TextGlyph>,
    tail: Vec<TextGlyph>,
    line: usize,
) -> (f32, Option<u16>) {
    let mut new_x = 0.0_f32;
    let mut tail_previous: Option<u16> = None;
    for mut tail_glyph in tail {
        let tail_kern = pair_kerning(
            font,
            font_size,
            tail_previous,
            tail_glyph.glyph,
            tail_glyph.ch,
        );
        new_x += tail_kern;
        tail_glyph.line = line;
        tail_glyph.baseline_y = line as f32 * line_height + font_size;
        tail_glyph.x = new_x;
        new_x += tail_glyph.advance;
        tail_previous = if tail_glyph.ch == ' ' || tail_glyph.glyph.is_none() {
            None
        } else {
            tail_glyph.glyph
        };
        glyphs.push(tail_glyph);
    }
    (new_x, tail_previous)
}

/// Lay out text using a parsed [`Font`] with optional width-based word wrapping.
///
/// Explicit `\n` starts a new line. Wrapping happens at spaces; a single word wider
/// than `max_width` overflows rather than being split mid-word.
pub fn layout_text(
    font: &Font,
    text: &str,
    font_size: f32,
    max_width: Option<f32>,
) -> Result<TextLayout, TextError> {
    if !font_size.is_finite() || font_size <= 0.0 || font_size > 1024.0 {
        return Err(TextError::InvalidSize);
    }
    if max_width.is_some_and(|width| !width.is_finite() || width <= 0.0) {
        return Err(TextError::InvalidSize);
    }
    let scale = font_size / f32::from(font.units_per_em());
    let line_height = font_size * 1.2;
    let space_advance = f32::from(font.advance_width(font.glyph_index(' ').unwrap_or(0))) * scale;
    let mut glyphs: Vec<TextGlyph> = Vec::new();
    let mut line = 0_usize;
    let mut x = 0.0_f32;
    let mut last_space: Option<(usize, usize)> = None;
    let mut previous_glyph: Option<u16> = None;
    for ch in text.chars() {
        if ch == '\r' {
            continue;
        }
        if ch == '\n' {
            line += 1;
            x = 0.0;
            last_space = None;
            previous_glyph = None;
            continue;
        }
        let glyph = font.glyph_index(ch);
        let advance = if ch == ' ' {
            space_advance.max(font_size * 0.25)
        } else {
            glyph.map_or(font_size * 0.5, |id| {
                f32::from(font.advance_width(id)) * scale
            })
        };
        let mut kern = pair_kerning(font, font_size, previous_glyph, glyph, ch);
        if let Some(limit) = max_width {
            if x > 0.0 && x + kern + advance > limit {
                if let Some((space_glyph_index, tail_start)) = last_space {
                    let tail = glyphs.split_off(tail_start);
                    glyphs.truncate(space_glyph_index);
                    line += 1;
                    let (new_x, tail_previous) =
                        reflow_wrapped_tail(font, font_size, line_height, &mut glyphs, tail, line);
                    x = new_x;
                    previous_glyph = tail_previous;
                    last_space = None;
                    kern = pair_kerning(font, font_size, previous_glyph, glyph, ch);
                }
            }
        }
        let baseline_y = line as f32 * line_height + font_size;
        let index = glyphs.len();
        glyphs.push(TextGlyph {
            ch,
            glyph,
            x: x + kern,
            baseline_y,
            line,
            advance,
        });
        x += kern + advance;
        previous_glyph = if ch == ' ' || glyph.is_none() {
            None
        } else {
            glyph
        };
        if ch == ' ' {
            last_space = Some((index, glyphs.len()));
        }
    }
    let lines = glyphs
        .iter()
        .map(|glyph| glyph.line)
        .max()
        .map_or(0, |line| line + 1);
    let width = glyphs
        .iter()
        .map(|glyph| glyph.x + glyph.advance)
        .fold(0.0_f32, f32::max);
    let height = lines as f32 * line_height;
    Ok(TextLayout {
        glyphs,
        width,
        height,
        line_height,
        lines,
        font_size,
    })
}

/// Rasterize a laid-out text block into a transparent RGBA8 texture with straight
/// alpha in the requested color.
pub fn render_text_layout(
    font: &Font,
    layout: &TextLayout,
    color: [u8; 4],
) -> Result<TextureAsset, TextError> {
    let width = layout.width.ceil().max(1.0) as u32;
    let height = layout.height.ceil().max(1.0) as u32;
    if width > 16_384 || height > 16_384 {
        return Err(TextError::InvalidSize);
    }
    let mut rgba = vec![0_u8; width as usize * height as usize * 4];
    for glyph in &layout.glyphs {
        let Some(glyph_id) = glyph.glyph else {
            continue;
        };
        let bitmap = font.rasterize_glyph(glyph_id, layout.font_size)?;
        let dest_x = (glyph.x + bitmap.left as f32).round() as i32;
        let dest_y = (glyph.baseline_y - bitmap.top as f32).round() as i32;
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
                if alpha >= rgba[offset + 3] {
                    rgba[offset] = color[0];
                    rgba[offset + 1] = color[1];
                    rgba[offset + 2] = color[2];
                    rgba[offset + 3] = alpha;
                }
            }
        }
    }
    TextureAsset::new(width, height, rgba).map_err(|_| TextError::InvalidSize)
}

fn validate_rect(rect: Rect) -> Result<(), UiError> {
    if ![rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
        || rect.width <= 0.0
        || rect.height <= 0.0
    {
        Err(UiError::InvalidGeometry)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::test_support;

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1.0e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn button_emits_press_click_and_release_outside() {
        let mut button = Button::new(Rect {
            x: 0.0,
            y: 0.0,
            width: 40.0,
            height: 20.0,
        })
        .unwrap();
        assert_eq!(button.update([10.0, 10.0], true), ButtonEvent::Pressed);
        assert_eq!(button.update([10.0, 10.0], false), ButtonEvent::Clicked);
        assert_eq!(button.update([10.0, 10.0], true), ButtonEvent::Pressed);
        assert_eq!(button.update([100.0, 100.0], false), ButtonEvent::Released);
    }
    #[test]
    fn text_layout_wraps_and_renders_with_bundled_font() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include/fonts/arial.ttf");
        if !path.exists() {
            return;
        }
        let font = Font::from_file(path).unwrap();
        let single = layout_text(&font, "Hello world", 32.0, None).unwrap();
        assert_eq!(single.lines, 1);
        assert_eq!(single.glyphs.len(), 11);
        assert!(single.width > 0.0);
        assert_eq!(single.height, 32.0 * 1.2);

        let wrapped =
            layout_text(&font, "Hello world again", 32.0, Some(single.width * 0.6)).unwrap();
        assert!(wrapped.lines > 1);
        assert!(wrapped.glyphs.iter().any(|glyph| glyph.line > 0));

        let multiline = layout_text(&font, "one\ntwo", 16.0, None).unwrap();
        assert_eq!(multiline.lines, 2);

        let texture = render_text_layout(&font, &single, [10, 20, 30, 255]).unwrap();
        assert!(texture.width > 0 && texture.height > 0);
        assert!(texture.rgba8.chunks_exact(4).any(|pixel| pixel[3] > 0));
        assert!(matches!(
            layout_text(&font, "x", 0.0, None),
            Err(TextError::InvalidSize)
        ));
        assert!(matches!(
            layout_text(&font, "x", 16.0, Some(f32::NAN)),
            Err(TextError::InvalidSize)
        ));
    }

    #[test]
    fn slider_clamps_and_linear_layout_respects_spacing() {
        let mut slider = Slider::new(
            Rect {
                x: 10.0,
                y: 0.0,
                width: 100.0,
                height: 10.0,
            },
            -1.0,
            1.0,
            0.0,
        )
        .unwrap();
        assert_eq!(slider.update([110.0, 5.0], true).unwrap(), Some(1.0));
        assert_eq!(
            layout_linear(
                [0.0, 2.0],
                &[[10.0, 5.0], [4.0, 5.0]],
                3.0,
                LayoutDirection::Horizontal
            )
            .unwrap(),
            vec![[0.0, 2.0], [13.0, 2.0]]
        );
    }

    #[test]
    fn layout_text_applies_kerning_and_resets_across_space_and_newline() {
        let kern = test_support::build_kern_format0(&[(1, 2, -100), (2, 2, 50)]);
        let font = Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap();
        let layout = layout_text(&font, "AV", 100.0, None).unwrap();
        assert_eq!(layout.glyphs.len(), 2);
        approx(layout.glyphs[0].x, 0.0);
        approx(layout.glyphs[0].advance, 60.0);
        approx(layout.glyphs[1].x, 50.0);
        approx(layout.glyphs[1].advance, 30.0);
        approx(layout.width, 80.0);
        assert!(
            layout.width < layout.glyphs[0].advance + layout.glyphs[1].advance,
            "width must include negative kerning"
        );
        let again = layout_text(&font, "AV", 100.0, None).unwrap();
        assert_eq!(layout, again);

        let positive = layout_text(&font, "VV", 100.0, None).unwrap();
        approx(positive.glyphs[1].x, 35.0);
        approx(positive.width, 65.0);

        let spaced = layout_text(&font, "A V", 100.0, None).unwrap();
        assert_eq!(spaced.glyphs.len(), 3);
        approx(spaced.glyphs[1].x, 60.0);
        approx(spaced.glyphs[1].advance, 25.0);
        approx(spaced.glyphs[2].x, 85.0);
        approx(spaced.width, 115.0);

        let multiline = layout_text(&font, "AV\nAV", 100.0, None).unwrap();
        assert_eq!(multiline.lines, 2);
        assert_eq!(multiline.glyphs.len(), 4);
        approx(multiline.glyphs[2].x, 0.0);
        assert_eq!(multiline.glyphs[2].line, 1);
        approx(multiline.glyphs[2].baseline_y, 220.0);
        approx(multiline.glyphs[3].x, 50.0);
        approx(multiline.width, 80.0);
    }

    #[test]
    fn layout_text_wraps_words_with_kerning() {
        let kern = test_support::build_kern_format0(&[(1, 2, -100), (2, 2, 50)]);
        let font = Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap();

        let wrapped = layout_text(&font, "AV AV", 100.0, Some(120.0)).unwrap();
        assert_eq!(wrapped.lines, 2);
        assert_eq!(wrapped.glyphs.len(), 4);
        approx(wrapped.glyphs[2].x, 0.0);
        approx(wrapped.glyphs[3].x, 50.0);
        approx(wrapped.width, 80.0);
        assert!(wrapped.width <= 120.0);

        let tail = layout_text(&font, "A AVV", 100.0, Some(170.0)).unwrap();
        assert_eq!(tail.lines, 2);
        assert_eq!(tail.glyphs.len(), 4);
        assert_eq!(tail.glyphs[0].line, 0);
        approx(tail.glyphs[1].x, 0.0);
        assert_eq!(tail.glyphs[1].line, 1);
        approx(tail.glyphs[1].baseline_y, 220.0);
        approx(tail.glyphs[2].x, 50.0);
        approx(tail.glyphs[3].x, 85.0);
        approx(tail.width, 115.0);
        assert!(tail.width <= 170.0);

        let repeated = layout_text(&font, "A AVV", 100.0, Some(170.0)).unwrap();
        assert_eq!(tail, repeated);
    }

    #[test]
    fn layout_linear_rejects_cursor_overflow() {
        let err = layout_linear(
            [f32::MAX, 0.0],
            &[[f32::MAX, 1.0]],
            1.0,
            LayoutDirection::Horizontal,
        )
        .unwrap_err();
        assert_eq!(err, UiError::InvalidGeometry);
    }
}
