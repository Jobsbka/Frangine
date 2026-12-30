//! On-screen UI helpers: cached shaped text slots plus low-level screen-space
//! primitives (panels, lines, circles) drawn through the engine's `submit_ui`.

use std::collections::BTreeMap;

use threetone::assets::TextureAsset;
use threetone::font::Font;
use threetone::render::Renderer;
use threetone::ui_core::{Color, Rect, UiDrawList, UiQuad, UiShader, UiVertex, Vec2};
use threetone::ui_text::{push_shaped_text, shape_text, ShapedText, TextShapeRequest};

use crate::gfx::V3;

pub const WINDOW_WIDTH: u32 = 1920;
pub const WINDOW_HEIGHT: u32 = 1080;
pub const VIEWPORT_ASPECT: f32 = WINDOW_WIDTH as f32 / WINDOW_HEIGHT as f32;
pub const UI_DPI_SCALE: f32 = 1.0;
pub const TEXT_ATLAS_MAX_WIDTH: u32 = 2048;

// HUD text slots (stable atlas ids).
pub const SLOT_TITLE: usize = 0;
pub const SLOT_NET: usize = 1;
pub const SLOT_CAMERA: usize = 2;
pub const SLOT_STATS: usize = 3;
pub const SLOT_GA_HEADER: usize = 4;
pub const SLOT_STATUS: usize = 5;
pub const SLOT_HINT: usize = 7;
pub const SLOT_CONTROLS: usize = 8;
pub const SLOT_LABEL_LEVER: usize = 11;
pub const SLOT_LABEL_GATE: usize = 12;
pub const SLOT_LABEL_PORTAL: usize = 13;
pub const SLOT_LABEL_BELL: usize = 14;
pub const SLOT_LABEL_FLAP: usize = 15;
pub const SLOT_LABEL_BALCONY: usize = 16;
pub const SLOT_LABEL_RUNE_0: usize = 17;
pub const SLOT_LABEL_RUNE_1: usize = 18;
pub const SLOT_LABEL_RUNE_2: usize = 19;
pub const SLOT_LABEL_CRYSTALS: usize = 20;
pub const SLOT_LABEL_BOUNDARY: usize = 21;
/// Base slot for the right GA panel lines (24..=33): 9 gameplay/GA lines, the
/// renderer diagnostics line (32) and the model-source line (33).
pub const SLOT_RIGHT_BASE: usize = 24;
pub const SLOT_COUNT: usize = 34;

pub const COLOR_TITLE: [u8; 4] = [255, 226, 128, 255];
pub const COLOR_TEXT: [u8; 4] = [232, 242, 255, 255];
pub const COLOR_HINT: [u8; 4] = [190, 222, 246, 245];
pub const COLOR_DIM: [u8; 4] = [160, 184, 204, 235];
pub const COLOR_GOLD: [u8; 4] = [255, 214, 138, 255];
pub const COLOR_TEAL: [u8; 4] = [140, 255, 235, 255];
pub const COLOR_PINK: [u8; 4] = [255, 178, 204, 255];
pub const PANEL_BG: [u8; 4] = [8, 13, 22, 205];
pub const PANEL_BORDER: [u8; 4] = [96, 126, 150, 130];

const FONT_CANDIDATES: [&str; 9] = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/Arial.ttf",
    "DejaVuSans.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
];

fn font_supports_cyrillic(font: &Font) -> bool {
    ['А', 'я', 'Ё', 'ё']
        .into_iter()
        .all(|ch| font.glyph_index(ch).is_some())
}

fn load_system_font() -> Result<Font, String> {
    let mut attempts = Vec::with_capacity(FONT_CANDIDATES.len());
    for path in FONT_CANDIDATES {
        match Font::from_file(path) {
            Ok(font) => {
                if font_supports_cyrillic(&font) {
                    return Ok(font);
                }
                attempts.push(format!("{path}: нет кириллических глифов"));
            }
            Err(error) => attempts.push(format!("{path}: {error}")),
        }
    }
    Err(format!(
        "не найден системный шрифт с кириллицей; проверены: {}",
        attempts.join("; ")
    ))
}

pub fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::new(r, g, b, a)
}

pub fn color_f32(c: [f32; 3], alpha: f32) -> Color {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    rgba(to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), to_u8(alpha))
}

/// Filled panel with a thin border.
pub fn panel(
    list: &mut UiDrawList,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    fill: [u8; 4],
    border: Option<[u8; 4]>,
) -> Result<(), String> {
    let rect = Rect::from_pos_size(Vec2::new(x, y), Vec2::new(w, h))
        .map_err(|error| format!("панель HUD: {error}"))?;
    list.rect(
        rect,
        rgba(fill[0], fill[1], fill[2], fill[3]),
        0,
        UiShader::Rect,
    )
    .map_err(|error| format!("панель HUD: {error}"))?;
    if let Some(b) = border {
        list.rect_outline(rect, 1.0, rgba(b[0], b[1], b[2], b[3]), 0, UiShader::Rect)
            .map_err(|error| format!("рамка HUD: {error}"))?;
    }
    Ok(())
}

fn push_quad_color(
    list: &mut UiDrawList,
    corners: [(f32, f32); 4],
    color: Color,
) -> Result<(), String> {
    if corners.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
        return Ok(());
    }
    let v = [
        UiVertex::new(Vec2::new(corners[0].0, corners[0].1), Vec2::ZERO, color, 0),
        UiVertex::new(Vec2::new(corners[1].0, corners[1].1), Vec2::ZERO, color, 0),
        UiVertex::new(Vec2::new(corners[2].0, corners[2].1), Vec2::ZERO, color, 0),
        UiVertex::new(Vec2::new(corners[3].0, corners[3].1), Vec2::ZERO, color, 0),
    ];
    list.push_quad(UiQuad::new(0, UiShader::Rect, v, [0, 1, 2, 0, 2, 3]))
        .map_err(|error| format!("линия UI: {error}"))
}

/// Screen-space thick line as a quad (clipped coordinates expected).
pub fn screen_line(
    list: &mut UiDrawList,
    a: (f32, f32),
    b: (f32, f32),
    thickness: f32,
    color: Color,
) -> Result<(), String> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() || len < 0.25 {
        return Ok(());
    }
    let half = thickness.max(0.5) * 0.5;
    let nx = -dy / len * half;
    let ny = dx / len * half;
    push_quad_color(
        list,
        [
            (a.0 - nx, a.1 - ny),
            (a.0 + nx, a.1 + ny),
            (b.0 + nx, b.1 + ny),
            (b.0 - nx, b.1 - ny),
        ],
        color,
    )
}

/// Screen-space circle outline.
pub fn screen_ring(
    list: &mut UiDrawList,
    center: (f32, f32),
    radius: f32,
    thickness: f32,
    color: Color,
    segments: usize,
) -> Result<(), String> {
    if !center.0.is_finite()
        || !center.1.is_finite()
        || !radius.is_finite()
        || radius <= 0.5
        || segments < 3
    {
        return Ok(());
    }
    let mut prev = (center.0 + radius, center.1);
    for i in 1..=segments {
        let ang = std::f32::consts::TAU * i as f32 / segments as f32;
        let next = (center.0 + ang.cos() * radius, center.1 + ang.sin() * radius);
        screen_line(list, prev, next, thickness, color)?;
        prev = next;
    }
    Ok(())
}

/// Screen-space crosshair marker.
pub fn screen_cross(
    list: &mut UiDrawList,
    center: (f32, f32),
    size: f32,
    thickness: f32,
    color: Color,
) -> Result<(), String> {
    screen_line(
        list,
        (center.0 - size, center.1),
        (center.0 + size, center.1),
        thickness,
        color,
    )?;
    screen_line(
        list,
        (center.0, center.1 - size),
        (center.0, center.1 + size),
        thickness,
        color,
    )
}

/// Project and clip a world-space segment into screen space, then draw it.
pub fn world_line(
    list: &mut UiDrawList,
    view: &threetone::render::Mat4,
    projection: &threetone::render::Mat4,
    a: V3,
    b: V3,
    width: f32,
    height: f32,
    thickness: f32,
    color: Color,
) -> Result<bool, String> {
    let Some(pa) = crate::gfx::project_to_screen(view, projection, a, width, height) else {
        return Ok(false);
    };
    let Some(pb) = crate::gfx::project_to_screen(view, projection, b, width, height) else {
        return Ok(false);
    };
    let Some((ca, cb)) = crate::gfx::clip_segment((pa.0, pa.1), (pb.0, pb.1), width, height) else {
        return Ok(false);
    };
    screen_line(list, ca, cb, thickness, color)?;
    Ok(true)
}

struct TextSlotState {
    atlas_id: u32,
    text: String,
    font_size: f32,
    color: [u8; 4],
    shaped: Option<ShapedText>,
}

/// Cached text shaper + UI submitter. If the system font or GL UI is unavailable,
/// 3D and console status keep working; overlay geometry still draws without text.
pub struct TextSystem {
    font: Option<Font>,
    slots: Vec<TextSlotState>,
    atlases: BTreeMap<u32, TextureAsset>,
    disabled: bool,
}

impl TextSystem {
    #[must_use]
    pub fn new() -> Self {
        let font = match load_system_font() {
            Ok(font) => Some(font),
            Err(error) => {
                eprintln!(
                    "lan_demo: экранный текст отключён — {error}; статус выводится в консоль"
                );
                None
            }
        };
        let mut slots = Vec::with_capacity(SLOT_COUNT);
        for index in 0..SLOT_COUNT {
            slots.push(TextSlotState {
                atlas_id: index as u32 + 1,
                text: String::new(),
                font_size: 0.0,
                color: [0; 4],
                shaped: None,
            });
        }
        Self {
            font,
            slots,
            atlases: BTreeMap::new(),
            disabled: false,
        }
    }

    fn ensure(
        &mut self,
        slot: usize,
        text: &str,
        font_size: f32,
        color: [u8; 4],
    ) -> Result<(), String> {
        let Some(font) = self.font.as_ref() else {
            return Ok(());
        };
        let Some(state) = self.slots.get(slot) else {
            return Err("индекс строки HUD вне диапазона".into());
        };
        let unchanged = state.shaped.is_some()
            && state.text == text
            && state.font_size.to_bits() == font_size.to_bits()
            && state.color == color;
        if unchanged {
            return Ok(());
        }
        let atlas_id = state.atlas_id;
        let request = TextShapeRequest {
            text,
            font_size,
            max_width: None,
            dpi_scale: UI_DPI_SCALE,
            color,
            atlas_max_width: TEXT_ATLAS_MAX_WIDTH,
        };
        let shaped = shape_text(font, &request)
            .map_err(|error| format!("формирование строки HUD: {error}"))?;
        let texture = TextureAsset::new(
            shaped.atlas.width,
            shaped.atlas.height,
            shaped.atlas.texture.rgba8.clone(),
        )
        .map_err(|error| format!("атлас строки HUD: {error}"))?;
        let Some(state) = self.slots.get_mut(slot) else {
            return Err("индекс строки HUD вне диапазона".into());
        };
        state.text.clear();
        state.text.push_str(text);
        state.font_size = font_size;
        state.color = color;
        state.shaped = Some(shaped);
        self.atlases.insert(atlas_id, texture);
        Ok(())
    }

    /// Draw one text line at top-left logical pixel `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &mut self,
        list: &mut UiDrawList,
        slot: usize,
        text: &str,
        font_size: f32,
        color: [u8; 4],
        pos: (f32, f32),
    ) -> Result<(), String> {
        if self.font.is_none() || self.disabled || text.is_empty() {
            return Ok(());
        }
        self.ensure(slot, text, font_size, color)?;
        let Some(state) = self.slots.get(slot) else {
            return Ok(());
        };
        let Some(shaped) = state.shaped.as_ref() else {
            return Ok(());
        };
        push_shaped_text(list, shaped, state.atlas_id, [pos.0, pos.1], UI_DPI_SCALE)
            .map(|_| ())
            .map_err(|error| format!("отрисовка строки HUD: {error}"))
    }

    /// Submit the complete UI draw list (panels, overlay, text) once per frame.
    /// A backend failure disables further UI submits instead of failing the frame.
    pub fn submit(&mut self, renderer: &mut dyn Renderer, list: &UiDrawList) {
        if self.disabled {
            return;
        }
        if let Err(error) = renderer.submit_ui(list, &self.atlases, [WINDOW_WIDTH, WINDOW_HEIGHT]) {
            eprintln!("lan_demo: экранный UI недоступен ({error}); HUD отключён");
            self.disabled = true;
        }
    }
}

impl Default for TextSystem {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_system_has_all_slots_even_without_font() {
        let system = TextSystem::new();
        assert_eq!(system.slots.len(), SLOT_COUNT);
        assert!(system.slots.iter().all(|s| s.atlas_id >= 1));
    }

    #[test]
    fn screen_primitives_reject_non_finite_and_draw_valid_lines() {
        let mut list = UiDrawList::new();
        screen_line(
            &mut list,
            (0.0, 0.0),
            (f32::NAN, 10.0),
            2.0,
            rgba(255, 0, 0, 255),
        )
        .expect("nan ignored");
        assert!(list.batches.is_empty());
        let drawn = world_line(
            &mut list,
            &threetone::render::identity(),
            &threetone::render::identity(),
            [0.0, 0.0, -1.0],
            [0.5, 0.2, -1.0],
            800.0,
            600.0,
            2.0,
            rgba(255, 255, 255, 255),
        )
        .expect("valid line");
        assert!(drawn);
        assert!(!list.batches.is_empty());
    }

    #[test]
    fn panel_and_ring_emit_batches() {
        let mut list = UiDrawList::new();
        panel(
            &mut list,
            10.0,
            10.0,
            100.0,
            50.0,
            PANEL_BG,
            Some(PANEL_BORDER),
        )
        .expect("panel");
        screen_ring(
            &mut list,
            (100.0, 100.0),
            30.0,
            2.0,
            rgba(0, 255, 200, 255),
            16,
        )
        .expect("ring");
        screen_cross(&mut list, (50.0, 50.0), 5.0, 1.5, rgba(255, 255, 255, 200)).expect("cross");
        assert!(!list.batches.is_empty());
        assert!(list.total_vertices() > 50);
    }
}
