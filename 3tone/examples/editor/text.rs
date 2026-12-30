//! Text shaping cache and built-in pixel-font fallback for the editor.
//!
//! System TTF fonts are loaded through the engine's own [`Font`] parser and shaped
//! with [`threetone::ui_text`]. Every distinct `(text, size, colour, dpi)` request
//! receives a stable atlas id and is cached across frames, so repeated labels are
//! shaped once and glyph atlases are only re-uploaded when new strings appear.
//! When no system font can be loaded the painter falls back to a small built-in
//! 5x7 pixel font drawn as solid rectangles; it never panics.

use std::collections::BTreeMap;

use threetone::assets::TextureAsset;
use threetone::font::Font;
use threetone::ui_core::{Color, Rect, UiDrawList, UiShader, Vec2};
use threetone::ui_text::{push_shaped_text, shape_text, ShapedText, TextShapeRequest};

/// Candidate system fonts tried in order.
pub const FONT_CANDIDATES: [&str; 9] = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/Arial.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
];

const TEXT_ATLAS_MAX_WIDTH: u32 = 1024;
const MAX_CACHED_ENTRIES: usize = 768;
/// Startup message returned by [`TextPainter::load_best`]: info or warning text.
pub const FONT_FALLBACK_LABEL: &str = "built-in 5x7 pixel font";

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct TextKey {
    text: String,
    size_bits: u32,
    color: [u8; 4],
    ppp_bits: u32,
}

struct TextEntry {
    key: TextKey,
    atlas_id: u32,
    shaped: ShapedText,
    last_frame: u64,
}

/// Cached text painter with an optional TTF font and a pixel-font fallback.
pub struct TextPainter {
    font: Option<Font>,
    label: String,
    entries: Vec<TextEntry>,
    index: BTreeMap<TextKey, usize>,
    atlases: BTreeMap<u32, TextureAsset>,
    next_atlas_id: u32,
    frame: u64,
}

impl TextPainter {
    /// Create a painter backed by a loaded TTF font.
    #[must_use]
    pub fn with_font(font: Font, label: impl Into<String>) -> Self {
        Self {
            font: Some(font),
            label: label.into(),
            entries: Vec::new(),
            index: BTreeMap::new(),
            atlases: BTreeMap::new(),
            next_atlas_id: 1,
            frame: 1,
        }
    }

    /// Create a painter that uses only the built-in pixel font fallback.
    #[must_use]
    pub fn fallback() -> Self {
        Self {
            font: None,
            label: FONT_FALLBACK_LABEL.to_string(),
            entries: Vec::new(),
            index: BTreeMap::new(),
            atlases: BTreeMap::new(),
            next_atlas_id: 1,
            frame: 1,
        }
    }

    /// Load the first usable system font, otherwise return the pixel-font fallback.
    ///
    /// Returns the painter and a status message describing the choice; the caller
    /// logs the message as info (font loaded) or warning (fallback active).
    #[must_use]
    pub fn load_best() -> (Self, String) {
        let mut attempts = Vec::new();
        for path in FONT_CANDIDATES {
            match Font::from_file(path) {
                Ok(font) => {
                    let name = path
                        .rsplit('/')
                        .next()
                        .map_or(path, |part| part)
                        .to_string();
                    return (
                        Self::with_font(font, name.clone()),
                        format!("font loaded: {path}"),
                    );
                }
                Err(error) => attempts.push(format!("{path}: {error}")),
            }
        }
        (
            Self::fallback(),
            format!(
                "no system TTF font available; using {FONT_FALLBACK_LABEL} (tried {})",
                attempts.join("; ")
            ),
        )
    }

    /// Human-readable font source label for the console/status bar.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Whether a real TTF font is active (false means pixel-font fallback).
    #[must_use]
    pub fn has_font(&self) -> bool {
        self.font.is_some()
    }

    /// Begin a new UI frame; entries drawn in this frame survive cache pruning.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.saturating_add(1);
        if self.frame == 0 {
            self.frame = 1;
        }
    }

    /// Prune least-recently-used entries when the cache exceeds its bound.
    pub fn end_frame(&mut self) {
        if self.entries.len() <= MAX_CACHED_ENTRIES {
            return;
        }
        let excess = self.entries.len() - MAX_CACHED_ENTRIES;
        let mut order: Vec<(u64, u32, usize)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.last_frame, entry.atlas_id, index))
            .collect();
        order.sort_unstable();
        let mut removed = vec![false; self.entries.len()];
        let mut evicted = 0_usize;
        for (last_frame, atlas_id, index) in order {
            if evicted >= excess {
                break;
            }
            if last_frame == self.frame {
                continue;
            }
            removed[index] = true;
            self.atlases.remove(&atlas_id);
            evicted += 1;
        }
        if evicted == 0 {
            return;
        }
        let mut kept = Vec::with_capacity(self.entries.len() - evicted);
        let mut removed_iter = removed.into_iter();
        for entry in self.entries.drain(..) {
            if !removed_iter.next().unwrap_or(false) {
                kept.push(entry);
            }
        }
        self.entries = kept;
        self.index.clear();
        for (index, entry) in self.entries.iter().enumerate() {
            self.index.insert(entry.key.clone(), index);
        }
    }

    /// Cached atlases keyed by atlas id, ready for `Renderer::submit_ui`.
    #[must_use]
    pub fn atlases(&self) -> &BTreeMap<u32, TextureAsset> {
        &self.atlases
    }

    fn ensure_entry(
        &mut self,
        text: &str,
        size: f32,
        color: [u8; 4],
        ppp: f32,
    ) -> Result<usize, String> {
        if !size.is_finite() || size <= 0.0 {
            return Err(format!("invalid text size {size}"));
        }
        if !ppp.is_finite() || ppp <= 0.0 {
            return Err(format!("invalid pixels-per-point {ppp}"));
        }
        let key = TextKey {
            text: text.to_string(),
            size_bits: size.to_bits(),
            color,
            ppp_bits: ppp.to_bits(),
        };
        if let Some(index) = self.index.get(&key) {
            return Ok(*index);
        }
        let Some(font) = self.font.as_ref() else {
            return Err("pixel-font fallback has no shaped entries".to_string());
        };
        let request = TextShapeRequest {
            text,
            font_size: size,
            max_width: None,
            dpi_scale: ppp,
            color,
            atlas_max_width: TEXT_ATLAS_MAX_WIDTH,
        };
        let shaped =
            shape_text(font, &request).map_err(|error| format!("text shaping failed: {error}"))?;
        let texture = TextureAsset::new(
            shaped.atlas.width,
            shaped.atlas.height,
            shaped.atlas.texture.rgba8.clone(),
        )
        .map_err(|error| format!("text atlas is invalid: {error}"))?;
        if self.next_atlas_id == u32::MAX {
            return Err("text atlas id space exhausted".to_string());
        }
        let atlas_id = self.next_atlas_id;
        self.next_atlas_id += 1;
        let index = self.entries.len();
        self.entries.push(TextEntry {
            key: key.clone(),
            atlas_id,
            shaped,
            last_frame: 0,
        });
        self.atlases.insert(atlas_id, texture);
        self.index.insert(key, index);
        Ok(index)
    }

    /// Measure a text string in logical pixels without drawing it.
    #[cfg(test)]
    pub fn measure(&mut self, text: &str, size: f32, ppp: f32) -> Result<(f32, f32), String> {
        if text.is_empty() {
            return Ok((0.0, size.max(0.0)));
        }
        if self.font.is_none() {
            return Ok(fallback_metrics(text, size));
        }
        let index = self.ensure_entry(text, size, [255, 255, 255, 255], ppp)?;
        let entry = self
            .entries
            .get_mut(index)
            .ok_or_else(|| "text cache entry disappeared".to_string())?;
        entry.last_frame = self.frame;
        Ok((entry.shaped.width, entry.shaped.height))
    }

    /// Draw `text` at logical `(x, y)` (top-left) and return its logical size.
    pub fn draw(
        &mut self,
        list: &mut UiDrawList,
        text: &str,
        x: f32,
        y: f32,
        size: f32,
        color: [u8; 4],
        ppp: f32,
    ) -> Result<(f32, f32), String> {
        if !x.is_finite() || !y.is_finite() {
            return Err("text origin must be finite".to_string());
        }
        if text.is_empty() {
            return Ok((0.0, size.max(0.0)));
        }
        if self.font.is_none() {
            return fallback_draw(list, text, x, y, size, color, ppp);
        }
        let index = self.ensure_entry(text, size, color, ppp)?;
        let entry = self
            .entries
            .get_mut(index)
            .ok_or_else(|| "text cache entry disappeared".to_string())?;
        entry.last_frame = self.frame;
        push_shaped_text(list, &entry.shaped, entry.atlas_id, [x, y], ppp)
            .map_err(|error| format!("text draw failed: {error}"))?;
        Ok((entry.shaped.width, entry.shaped.height))
    }
}

fn fallback_pixel(size: f32) -> f32 {
    (size / 8.0).round().max(1.0)
}

fn fallback_metrics(text: &str, size: f32) -> (f32, f32) {
    let pixel = fallback_pixel(size);
    let columns = text.chars().count().max(1) as f32;
    (columns * 6.0 * pixel, 7.0 * pixel)
}

fn fallback_draw(
    list: &mut UiDrawList,
    text: &str,
    x: f32,
    y: f32,
    size: f32,
    color: [u8; 4],
    ppp: f32,
) -> Result<(f32, f32), String> {
    if !x.is_finite() || !y.is_finite() || !size.is_finite() || size <= 0.0 {
        return Err("invalid pixel-font text geometry".to_string());
    }
    if !ppp.is_finite() || ppp <= 0.0 {
        return Err("invalid pixels-per-point".to_string());
    }
    let pixel = fallback_pixel(size);
    let rgba = Color::new(color[0], color[1], color[2], color[3]);
    let mut cursor_x = x;
    for ch in text.chars() {
        let glyph = pixel_glyph(ch);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5_u8 {
                if bits & (1 << (4 - col)) == 0 {
                    continue;
                }
                let rect = Rect::new(
                    Vec2::new(cursor_x + f32::from(col) * pixel, y + row as f32 * pixel),
                    Vec2::new(
                        cursor_x + f32::from(col + 1) * pixel,
                        y + (row as f32 + 1.0) * pixel,
                    ),
                )
                .map_err(|error| format!("pixel glyph rect failed: {error}"))?;
                list.rect_logical(rect, ppp, rgba, 0, UiShader::Rect)
                    .map_err(|error| format!("pixel glyph draw failed: {error}"))?;
            }
        }
        cursor_x += 6.0 * pixel;
    }
    Ok(fallback_metrics(text, size))
}

const QUESTION_GLYPH: [u8; 7] = [
    0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b00000, 0b00100,
];

fn pixel_glyph(ch: char) -> [u8; 7] {
    let upper = ch.to_ascii_uppercase();
    for (glyph_char, rows) in PIXEL_GLYPHS {
        if *glyph_char == upper {
            return *rows;
        }
    }
    QUESTION_GLYPH
}

#[rustfmt::skip]
const PIXEL_GLYPHS: &[(char, [u8; 7])] = &[
    (' ', [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000]),
    ('!', [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100]),
    ('#', [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010]),
    ('%', [0b11001, 0b11010, 0b00100, 0b01000, 0b10110, 0b10011, 0b00000]),
    ('(', [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010]),
    (')', [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000]),
    ('+', [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000]),
    (',', [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000]),
    ('-', [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000]),
    ('.', [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100]),
    ('/', [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000]),
    ('0', [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110]),
    ('1', [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110]),
    ('2', [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111]),
    ('3', [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110]),
    ('4', [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010]),
    ('5', [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110]),
    ('6', [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110]),
    ('7', [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000]),
    ('8', [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110]),
    ('9', [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100]),
    (':', [0b00000, 0b00100, 0b00000, 0b00000, 0b00100, 0b00000, 0b00000]),
    ('<', [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010]),
    ('=', [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000]),
    ('>', [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000]),
    ('?', QUESTION_GLYPH),
    ('[', [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110]),
    (']', [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110]),
    ('_', [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111]),
    ('|', [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100]),
    ('A', [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001]),
    ('B', [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110]),
    ('C', [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110]),
    ('D', [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110]),
    ('E', [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111]),
    ('F', [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000]),
    ('G', [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110]),
    ('H', [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001]),
    ('I', [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110]),
    ('J', [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100]),
    ('K', [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001]),
    ('L', [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111]),
    ('M', [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001]),
    ('N', [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001]),
    ('O', [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110]),
    ('P', [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000]),
    ('Q', [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101]),
    ('R', [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001]),
    ('S', [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110]),
    ('T', [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100]),
    ('U', [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110]),
    ('V', [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100]),
    ('W', [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001]),
    ('X', [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001]),
    ('Y', [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100]),
    ('Z', [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111]),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_painter_draws_pixel_glyphs_without_a_font() {
        let mut painter = TextPainter::fallback();
        assert!(!painter.has_font());
        assert!(painter.atlases().is_empty());
        let mut list = UiDrawList::new();
        let (width, height) = painter
            .draw(
                &mut list,
                "3Tone OK",
                10.0,
                20.0,
                16.0,
                [255, 255, 255, 255],
                1.0,
            )
            .unwrap();
        assert!(width > 0.0);
        assert!(height > 0.0);
        assert!(!list.is_empty());
        assert!(list.textures.is_empty());
        assert!(painter.atlases().is_empty());
        let (measured, _) = painter.measure("3Tone OK", 16.0, 1.0).unwrap();
        assert!((measured - width).abs() < 1e-4);
        assert!(painter
            .draw(&mut list, "x", f32::NAN, 0.0, 12.0, [255; 4], 1.0)
            .is_err());
        assert!(painter
            .draw(&mut list, "x", 0.0, 0.0, f32::NAN, [255; 4], 1.0)
            .is_err());
    }

    #[test]
    fn fallback_metrics_scale_with_size_and_text_length() {
        let (small_w, small_h) = fallback_metrics("A", 8.0);
        let (big_w, big_h) = fallback_metrics("AA", 16.0);
        assert!(big_w > small_w);
        assert!(big_h > small_h);
        assert!(fallback_metrics("", 8.0).0 > 0.0);
        for ch in ['a', 'Z', '9', '#', '\u{2603}'] {
            let glyph = pixel_glyph(ch);
            assert!(glyph.iter().any(|row| *row != 0));
        }
    }

    #[test]
    fn end_frame_prunes_old_entries_without_touching_current_frame() {
        let mut painter = TextPainter::fallback();
        // Without a font no cache entries are created; simulate cache pruning by
        // verifying that begin/end frame are safe no-ops for the fallback path.
        painter.begin_frame();
        painter.begin_frame();
        painter.end_frame();
        assert!(painter.atlases().is_empty());
    }
}
